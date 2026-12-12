"""Duplex chat transports: OpenRouter SDK, or httpx SSE for any OpenAI-compatible server.

Everything one provider needs lives here: the two wire formats, the refusals no later turn
could pass, and OpenRouter's ``:nitro`` routing, model check and usage report.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Final, cast

import httpx

from fish_audio_suite_kit import (
    MS_PER_S,
    bearer,
    retry_after_s,
    strip_base,
    utf8_text,
)
from fish_audio_suite_voice.cli.wording import short_model
from fish_audio_suite_voice.llm.messages import ChatMessage
from fish_audio_suite_voice.llm.tune import LlmTune
from fish_audio_suite_voice.logutil.debug import debug, debug_enabled, trace, warn
from fish_audio_suite_voice.session.events import notice

__all__ = [
    "ChatCall",
    "ChatChunk",
    "ChatEmptyReplyError",
    "ChatHttpError",
    "ChatUnusableError",
    "chat_completions_url",
    "chat_events",
    "check_openrouter_model",
    "describe_http_error",
    "http_client",
    "openrouter_client",
    "openrouter_http",
    "provider_brief",
    "routed_model",
    "unusable",
    "unusable_reason",
    "usage_brief",
]

# Idle seconds an LLM connection stays open. httpx's default of 5 s is shorter than the gap
# between two turns, so each turn would pay a new TLS handshake.
_KEEPALIVE_S: Final = 120.0
# HTTP/2 where the server offers it (https only). Over HTTP/1.1 a cancelled reply, such as
# an early reply the user talked over, closes its connection, and the next request pays a
# new TLS handshake. Over HTTP/2 the cancel resets one stream and the connection stays.
_HTTP2: Final = True

_ABORT_CHARS: Final = 800
_EVENT_TRACE_CHARS: Final = 600
# One warning line stays short enough to read. The whole body is in the debug log.
_ERROR_LINE_CHARS: Final = 220
_SSE_DATA: Final = "data:"
_MODEL_LOOKUP_S: Final = 15
_MODEL_LOOKUP_MS: Final = _MODEL_LOOKUP_S * MS_PER_S
_LOOKUP_BODY_CHARS: Final = 200


@dataclass(frozen=True, slots=True)
class ChatChunk:
    """One streamed chat event, read the same way from the SDK and from SSE.

    Notes
    -----
    Only the first choice is read. ``text`` is None when that choice's delta has
    no content, and empty when the content holds nothing speakable, such as
    only reasoning parts. ``error`` is None unless the event reports a stream
    error. A field the event does not carry is empty.
    """

    text: str | None = None
    refusal: str = ""
    message: str = ""
    message_refusal: str = ""
    finish: str | None = None
    usage: dict[str, Any] | None = None
    model: str = ""
    provider: str = ""
    provider_summary: str = ""
    service_tier: str = ""
    error: str | None = None


class ChatHttpError(Exception):
    """The chat server refused the request. ``warn`` has already reported it.

    Parameters
    ----------
    status : int or None
        HTTP status, or None when the SDK gave something else.
    retry_after_s : float or None
        The wait a 429 asked for, from its header or its body.
    quota_exhausted : bool
        True for a 429 that says the quota is spent, where waiting does not help.
    """

    def __init__(
        self, status: int | None, retry_after_s: float | None, quota_exhausted: bool
    ) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status
        self.retry_after_s = retry_after_s
        self.quota_exhausted = quota_exhausted


class ChatEmptyReplyError(Exception):
    """The model finished its reply without writing any text.

    Raised only for a reply that ended normally: not for a failed, refused or cancelled one.
    The message is the line to show in the transcript, and says why when the reply hit the
    token cap.
    """


class ChatUnusableError(Exception):
    """The chat model cannot answer any turn until a setting changes.

    The message says what to fix. It has already been reported with ``warn``.
    """


def unusable(reason: str) -> ChatUnusableError:
    """Report ``reason`` once and return the error that ends the session.

    Parameters
    ----------
    reason : str
        What to change, such as ``the account is out of credits``.

    Returns
    -------
    ChatUnusableError
        For the caller to raise.
    """
    warn(f"[llm] stopping: {reason}")
    return ChatUnusableError(reason)


# A refusal that every later turn would get too. Each says what to change.
_UNUSABLE_STATUS: Final = {
    401: "the key was refused: check FISH_LLM_API_KEY",
    402: "the account is out of credits",
    404: "no provider serves model {model}: choose another FISH_LLM_MODEL",
}


def unusable_reason(status: int | None, model: str) -> str | None:
    """Say what to change when a refusal with ``status`` would refuse every later turn too.

    Parameters
    ----------
    status : int or None
        HTTP status of the refusal.
    model : str
        The model that was asked, named in the 404 reason.

    Returns
    -------
    str or None
        The reason for a 401, 402 or 404. None for any other status, which a later turn
        may pass.
    """
    reason = _UNUSABLE_STATUS.get(status or 0)
    return None if reason is None else reason.format(model=model)


def _route_suffix(model: str) -> str:
    return model.rsplit("/", maxsplit=1)[-1]


def _want_nitro(model: str, tune: LlmTune) -> bool:
    if not tune.uses_openrouter_sdk or not tune.nitro:
        return False
    return ":" not in _route_suffix(model)


def routed_model(tune: LlmTune) -> str:
    """Return the model id sent with each request: OpenRouter's ``:nitro`` route when asked.

    Parameters
    ----------
    tune : LlmTune
        Supplies the model, the backend and whether ``nitro`` is on.

    Returns
    -------
    str
        ``model:nitro`` on the OpenRouter backend with ``nitro`` on, unless the model already
        names a variant (``:free``). The model as configured otherwise.
    """
    if _want_nitro(tune.model, tune):
        return f"{tune.model}:nitro"
    return tune.model


def _model_author_slug(model: str) -> tuple[str, str] | None:
    if "/" not in model:
        return None
    author, slug = model.split("/", maxsplit=1)
    if not author or not slug:
        return None
    return author, slug


async def check_openrouter_model(client: Any, tune: LlmTune) -> None:
    """Check that the configured model exists and that a provider serves it.

    Parameters
    ----------
    client : Any
        An open OpenRouter SDK client.
    tune : LlmTune
        Supplies the model id and whether ``:nitro`` is added.

    Raises
    ------
    ChatUnusableError
        OpenRouter does not know the model, or no provider serves it, so every
        turn would fail. A lookup that fails for any other reason only warns.
    """
    route = routed_model(tune)
    parts = _model_author_slug(route)
    if parts is None:
        return
    author, slug = parts
    # The two lookups are independent, and each is a round trip to OpenRouter that the
    # session waits for before it starts: asked together, start-up waits for one.
    providers = asyncio.ensure_future(_check_providers(client, tune.model))
    try:
        await _describe_model(client, route, author, slug)
    except BaseException:
        providers.cancel()
        await asyncio.gather(providers, return_exceptions=True)
        raise
    await providers


async def _describe_model(client: Any, route: str, author: str, slug: str) -> None:
    """Log the model OpenRouter serves for ``route``. Raise when it does not know it."""
    from openrouter.errors import OpenRouterError

    try:
        res = await client.models.get_async(author=author, slug=slug, timeout_ms=_MODEL_LOOKUP_MS)
    except OpenRouterError as e:
        if e.status_code == 404:
            raise unusable(f"unknown model {route}: choose another FISH_LLM_MODEL") from e
        warn(f"[llm] models.get HTTP {e.status_code}: {e.body[:_LOOKUP_BODY_CHARS]}")
        return
    except Exception as e:  # noqa: BLE001 - best-effort lookup must never stop the session
        warn(f"[llm] models.get {e}")
        return
    data = _field(res, "data")
    if data is None:
        data = res
    mid = _field(data, "id")
    name = _field(data, "name")
    ctx = _field(data, "context_length")
    routed = f", routed from {route}" if isinstance(mid, str) and mid and mid != route else ""
    # The ready line already names the model. A remap is announced below.
    trace("llm.model {} ({} token context){}", name or short_model(mid or route), ctx, routed)
    if isinstance(mid, str) and mid and mid != route:
        notice(f"  [llm model {route} → {mid}]")


async def _check_providers(client: Any, model: str) -> None:
    # A retired model keeps its page, so models.get still answers. Only the
    # endpoints list shows that nothing serves it. :nitro is a way of routing,
    # not a model, so the model is asked about as it was configured.
    parts = _model_author_slug(model)
    if parts is None:
        return
    author, slug = parts
    try:
        res = await client.endpoints.list_async(
            author=author, slug=slug, timeout_ms=_MODEL_LOOKUP_MS
        )
    except Exception as e:  # noqa: BLE001 - best-effort lookup must never stop the session
        debug("llm.endpoints lookup failed: {}", e)
        return
    endpoints = _field(_field(res, "data"), "endpoints")
    if isinstance(endpoints, list) and not endpoints:
        raise unusable(_UNUSABLE_STATUS[404].format(model=model))


_SELECTED_PROVIDER: Final = re.compile(r"selected=([^,]+)")


def provider_brief(provider: object) -> str:
    """Return the provider that served the reply, from OpenRouter's routing text.

    Parameters
    ----------
    provider : object
        The provider name, or OpenRouter's routing summary (``selected=OpenAI, ...``).

    Returns
    -------
    str
        The selected provider, or the text as given when it names no selection.
    """
    text = str(provider or "")
    found = _SELECTED_PROVIDER.search(text)
    return found.group(1).strip() if found else text


def usage_brief(usage: object) -> str:
    """Render token counts, and OpenRouter's cost when it sends one, for the debug log.

    Parameters
    ----------
    usage : object
        The ``usage`` dict from the last stream event.

    Returns
    -------
    str
        ``in=… cached=… out=… cost=$…`` with the fields the dict has, or ``usage=?``.
    """
    if not isinstance(usage, dict):
        return "usage=?"
    fields = cast(dict[str, Any], usage)
    parts = [f"in={fields.get('prompt_tokens')}"]
    details = fields.get("prompt_tokens_details")
    if isinstance(details, dict):
        cached = cast(dict[str, Any], details).get("cached_tokens")
        if isinstance(cached, int):
            parts.append(f"cached={cached}")
    parts.append(f"out={fields.get('completion_tokens')}")
    cost = fields.get("cost")
    if isinstance(cost, (int, float)):
        parts.append(f"cost=${cost:.5f}")
    return " ".join(parts)


@dataclass(slots=True)
class ChatCall:
    """One duplex chat request, shared by the OpenRouter SDK and httpx SSE paths.

    Notes
    -----
    ``route_model`` may already include ``:nitro``. ``tune.uses_openrouter_sdk`` picks the
    SDK path. ``http`` is the session's pooled client for the OpenAI-compatible
    path.
    """

    messages: list[ChatMessage]
    tune: LlmTune
    route_model: str
    client: Any | None
    http: httpx.AsyncClient | None
    session_id: str | None
    trace_id: str | None


def http_client(tune: LlmTune) -> httpx.AsyncClient:
    """Build the pooled client for the OpenAI-compatible backend.

    Parameters
    ----------
    tune : LlmTune
        Supplies the request timeout.

    Returns
    -------
    httpx.AsyncClient
        Reused for every reply in a session. The caller closes it.
    """
    return httpx.AsyncClient(
        timeout=tune.timeout_s,
        limits=httpx.Limits(keepalive_expiry=_KEEPALIVE_S),
        http2=_HTTP2,
    )


@asynccontextmanager
async def openrouter_client(
    tune: LlmTune, http: httpx.AsyncClient | None = None
) -> AsyncGenerator[Any, None]:
    """Open an OpenRouter client for the duplex loop.

    Parameters
    ----------
    tune : LlmTune
        Supplies the key, server URL, and attribution fields. An empty
        referer, title, or category is not sent.
    http : httpx.AsyncClient or None, optional
        The pooled client the SDK sends with, from ``openrouter_http``. The caller closes
        it. None opens one for this context alone.

    Yields
    ------
    Any
        The SDK client. Closed when the context exits.

    Notes
    -----
    ``openrouter`` is imported inside this function so ``import fish_audio_suite_voice``
    works without the ``cli`` extra.
    """
    from openrouter import OpenRouter

    # The SDK's own client keeps idle connections for 5 s, so pass one that
    # lives across turns. The SDK does not close a client it was given. It
    # adds "Bearer " to the key itself, so ``bearer`` is used only to blank a
    # key with a newline, which would raise before the request is sent.
    async with contextlib.AsyncExitStack() as stack:
        if http is None:
            http = await stack.enter_async_context(openrouter_http())
        owned = await stack.enter_async_context(
            OpenRouter(
                api_key=bearer(tune.api_key).removeprefix("Bearer "),
                http_referer=tune.referer or None,
                x_open_router_title=tune.title or None,
                x_open_router_categories=tune.categories or None,
                server_url=strip_base(tune.base),
                async_client=http,
            )
        )
        yield owned


def openrouter_http() -> httpx.AsyncClient:
    """Build the pooled client the OpenRouter SDK sends with.

    Returns
    -------
    httpx.AsyncClient
        Keeps idle connections across turns. The caller closes it.
    """
    return httpx.AsyncClient(
        follow_redirects=True,
        limits=httpx.Limits(keepalive_expiry=_KEEPALIVE_S),
        http2=_HTTP2,
    )


@asynccontextmanager
async def _or_client_ctx(tune: LlmTune, client: Any | None) -> AsyncGenerator[Any, None]:
    if client is not None:
        yield client
        return
    async with openrouter_client(tune) as owned:
        yield owned


def _json_ready(value: Any) -> Any:
    # A lone surrogate cannot be encoded as UTF-8. httpx then raises and the
    # duplex turn speaks nothing, including when the character is only in the
    # system prompt.
    if isinstance(value, str):
        return utf8_text(value)
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, dict):
        return {
            utf8_text(key) if isinstance(key, str) else key: _json_ready(item)
            for key, item in value.items()
        }
    return value


def _chat_body(call: ChatCall, token_field: str) -> dict[str, Any]:
    tune = call.tune
    return _json_ready(
        {
            "messages": call.messages,
            "model": call.route_model,
            "stream": True,
            "temperature": tune.temperature,
            token_field: tune.max_tokens,
        }
    )


def _send_kwargs(call: ChatCall) -> dict[str, Any]:
    tune = call.tune
    send_kw = _chat_body(call, "max_completion_tokens")
    send_kw["timeout_ms"] = int(tune.timeout_s * MS_PER_S)
    if tune.provider_sort:
        send_kw["provider"] = {"sort": tune.provider_sort}
    if tune.service_tier:
        send_kw["service_tier"] = tune.service_tier
    if tune.reasoning_effort:
        # OpenRouter's unified reasoning control; the openai path sends the
        # flat reasoning_effort field instead.
        send_kw["reasoning"] = {"effort": tune.reasoning_effort}
    if call.session_id:
        send_kw["session_id"] = call.session_id
    if call.trace_id:
        send_kw["trace"] = {"trace_id": call.trace_id, "trace_name": tune.title or "fish-voice"}
    if debug_enabled():
        _note_usage(send_kw)
        send_kw["x_open_router_metadata"] = "enabled"
    return _json_ready(send_kw)


async def _iter_openrouter_events(call: ChatCall) -> AsyncIterator[ChatChunk]:
    from openrouter.errors import OpenRouterError

    try:
        async with _or_client_ctx(call.tune, call.client) as or_client:
            res = await or_client.chat.send_async(**_send_kwargs(call))
            async with res as event_stream:
                async for event in event_stream:
                    yield _chunk_of(event)
    except OpenRouterError as e:
        raise _abort_http(e.status_code, call.route_model, _abort_text(e.body), e.headers) from e


def _note_usage(payload: dict[str, Any]) -> None:
    payload["stream_options"] = {"include_usage": True}


def _abort_text(body: object) -> str:
    if isinstance(body, (bytes, bytearray)):
        return bytes(body).decode("utf-8", "replace")
    return str(body)


def _json_object(text: str) -> dict[str, Any] | None:
    try:
        parsed: object = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return cast(dict[str, Any], parsed) if isinstance(parsed, dict) else None


def _error_detail(body: str) -> tuple[str, str]:
    """Pull the provider name and the most specific message out of an error body."""
    outer = _json_object(body)
    error = outer.get("error") if outer else None
    if isinstance(error, str):
        return "", error
    if not isinstance(error, dict):
        return "", body
    info = cast(dict[str, Any], error)
    meta = info.get("metadata")
    meta_dict = cast(dict[str, Any], meta) if isinstance(meta, dict) else {}
    provider = meta_dict.get("provider_name")
    message = info.get("message")
    detail = message if isinstance(message, str) else ""
    # OpenRouter wraps the real answer from the provider as a JSON string in
    # metadata.raw, and says only "Provider returned error" itself.
    raw = meta_dict.get("raw")
    if isinstance(raw, str):
        inner = _json_object(raw)
        specific = None
        if inner:
            specific = inner.get("error") or inner.get("message")
            if isinstance(specific, dict):
                specific = cast(dict[str, Any], specific).get("message")
        detail = specific if isinstance(specific, str) and specific else (raw or detail)
    return (provider if isinstance(provider, str) else ""), detail


def describe_http_error(status: object, model: str, body: str) -> str:
    """Say what a failed chat request returned in one readable line.

    Parameters
    ----------
    status : object
        HTTP status of the reply.
    model : str
        The model that was asked.
    body : str
        Raw response body. OpenRouter puts the provider's own message in a JSON
        string inside it, which is unwrapped.

    Returns
    -------
    str
        ``HTTP 429 from Parasail, model=org/m: temporarily rate-limited upstream``.
        Falls back to the start of the body when it is not a known error shape.
        The full body goes to the debug log, not here.
    """
    provider, detail = _error_detail(body)
    detail = " ".join(detail.split())[:_ERROR_LINE_CHARS] or "no detail in the reply"
    who = f" from {provider}" if provider else ""
    return f"HTTP {status}{who}, model={model}: {detail}"


def _abort_http(
    status: object,
    model: str,
    body: str,
    headers: httpx.Headers | None = None,
) -> ChatHttpError:
    warn(f"[llm] {describe_http_error(status, model, body)}")
    debug("llm.error body={}", body[:_ABORT_CHARS])
    code = status if isinstance(status, int) else None
    if code != 429:
        return ChatHttpError(code, None, quota_exhausted=False)
    return ChatHttpError(
        code, _retry_after_seconds(headers, body), quota_exhausted=_says_quota_spent(body)
    )


def _says_quota_spent(body: str) -> bool:
    # A spent quota (Experiential's insufficient_quota, a daily free limit) is also a 429,
    # but waiting a second does not refill it. Providers word it differently, and every
    # wording seen so far says "quota", so the body is matched on that word.
    return "quota" in body.lower()


def _retry_after_seconds(headers: httpx.Headers | None, body: str) -> float | None:
    found = retry_after_s(headers)
    if found is not None:
        return found
    return _seconds_in_json(body)


def _seconds_in_json(body: str) -> float | None:
    try:
        parsed: object = json.loads(body)
    except (json.JSONDecodeError, RecursionError):
        return None
    return _find_retry_seconds(parsed)


def _json_seconds(raw: object) -> float | None:
    # The kit owns what counts as a usable wait. A JSON number is read the same
    # way a Retry-After header is, so a negative, nan or huge value is dropped.
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        return None
    return retry_after_s({"Retry-After": str(raw)})


# Retry hints sit near the top of an error body. A cap keeps a deeply nested
# body from recursing to the interpreter limit.
_RETRY_HINT_DEPTH: Final = 8


def _find_retry_seconds(value: object, depth: int = 0) -> float | None:
    if depth > _RETRY_HINT_DEPTH:
        return None
    if isinstance(value, dict):
        for key in ("retry_after_seconds", "Retry-After", "retry-after"):
            if key in value:
                found = _json_seconds(value[key])
                if found is not None:
                    return found
        for item in value.values():
            found = _find_retry_seconds(item, depth + 1)
            if found is not None:
                return found
    elif isinstance(value, list):
        for item in value:
            found = _find_retry_seconds(item, depth + 1)
            if found is not None:
                return found
    return None


def _sse_object(data: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(data)
    except (json.JSONDecodeError, RecursionError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _data_line(line: str) -> str | None:
    # A leading BOM is not part of the field name. Left on, it hides the
    # first event, and a one-event reply never starts.
    if line.startswith("\ufeff"):
        line = line.removeprefix("\ufeff")
    if not line or line.startswith(":") or not line.startswith(_SSE_DATA):
        return None
    return line.removeprefix(_SSE_DATA).strip()


def _feed_sse(buf: str, line: str) -> tuple[str, dict[str, Any] | None, bool]:
    # One JSON object may be split across data lines. Parsing each line alone
    # drops the token. A line that is already JSON is returned at once.
    if line == "":
        parsed = _sse_object(buf) if buf else None
        return "", parsed, False
    data = _data_line(line)
    if data is None:
        return buf, None, False
    if data == "[DONE]":
        return "", None, True
    alone = _sse_object(data)
    if alone is not None:
        return "", alone, False
    piece = f"{buf}\n{data}" if buf else data
    parsed = _sse_object(piece)
    if parsed is not None:
        return "", parsed, False
    return piece, None, False


def _gateway_note(headers: httpx.Headers) -> str:
    """Describe the request id and route a gateway reports, for the debug log."""
    fields = (
        ("request", "x-request-id"),
        ("via", "x-gateway-provider"),
        ("zdr", "x-gateway-zdr"),
    )
    found = [f"{label}={headers[name]}" for label, name in fields if name in headers]
    return f" {' '.join(found)}" if found else ""


def chat_completions_url(base: str) -> str:
    """Return the OpenAI-compatible chat completions URL for ``base``."""
    return f"{strip_base(base)}/chat/completions"


@asynccontextmanager
async def _pooled(call: ChatCall) -> AsyncGenerator[httpx.AsyncClient, None]:
    if call.http is not None:
        yield call.http
        return
    async with http_client(call.tune) as owned:
        yield owned


async def _iter_httpx_sse_events(call: ChatCall) -> AsyncIterator[ChatChunk]:
    url = chat_completions_url(call.tune.base)
    # No Referer or X-Title: those attribute an app to OpenRouter and should
    # not leak to an arbitrary chat-completions server.
    headers = {
        "Authorization": bearer(call.tune.api_key),
        "Content-Type": "application/json",
    }
    payload = _chat_body(call, "max_tokens")
    if call.tune.reasoning_effort:
        # The flat OpenAI field. The OpenRouter SDK path sends its reasoning
        # object instead, and a provider rejects fields it does not know.
        payload["reasoning_effort"] = call.tune.reasoning_effort
    if debug_enabled():
        _note_usage(payload)
    async with (
        _pooled(call) as http,
        http.stream("POST", url, headers=headers, json=payload) as resp,
    ):
        if resp.status_code >= 400:
            body = _abort_text(await resp.aread())
            raise _abort_http(resp.status_code, call.route_model, body, resp.headers)
        debug("llm.response status={}{}", resp.status_code, _gateway_note(resp.headers))
        buf = ""
        async for line in resp.aiter_lines():
            buf, parsed, stop = _feed_sse(buf, line)
            if parsed is not None:
                trace("llm.event {}", json.dumps(parsed, ensure_ascii=False)[:_EVENT_TRACE_CHARS])
                yield _chunk_of(parsed)
            if stop:
                trace("llm.event [DONE]")
                return
        trace("llm.event stream closed without [DONE]")


def _field(event: object, name: str) -> Any:
    # The SDK gives objects and SSE gives dicts, with the same field names.
    value = getattr(event, name, None)
    if value is None and isinstance(event, dict):
        return event.get(name)
    return value


def _text_field(event: object, name: str) -> str:
    value = _field(event, name)
    return value if isinstance(value, str) else ""


_TEXT_PARTS: Final = frozenset({"text", "output_text"})


def _part_text(part: object) -> str:
    if isinstance(part, str):
        return part
    kind = _field(part, "type")
    # Reasoning and image parts are not speech.
    if isinstance(kind, str) and kind not in _TEXT_PARTS:
        return ""
    return _text_field(part, "text")


def _content_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(_part_text(part) for part in content)
    # One part object is the same payload as a one-item list. Dropping it
    # speaks nothing for that token.
    if content is None:
        return ""
    return _part_text(content)


def _finish_text(value: object) -> str | None:
    if isinstance(value, str) and value:
        return value
    if value is not None and not isinstance(value, str):
        return str(value)
    return None


def _usage_dict(usage: object) -> dict[str, Any] | None:
    dump = getattr(usage, "model_dump", None)
    if callable(dump):
        dumped = dump(mode="json")
        if isinstance(dumped, dict):
            return cast(dict[str, Any], dumped)
    if isinstance(usage, dict):
        return cast(dict[str, Any], usage)
    return None


def _chunk_of(event: object) -> ChatChunk:
    error = _field(event, "error")
    choices = _field(event, "choices")
    choice = choices[0] if isinstance(choices, list) and choices else None
    delta = _field(choice, "delta")
    content = _field(delta, "content")
    message = _field(choice, "message")
    return ChatChunk(
        text=None if content is None else _content_text(content),
        # A refusal is the reply. Content is null, so reading only content
        # speaks nothing and the next turn has no record of what was said.
        refusal=_text_field(delta, "refusal"),
        message=_content_text(_field(message, "content")),
        message_refusal=_text_field(message, "refusal"),
        finish=_finish_text(_field(choice, "finish_reason")),
        usage=_usage_dict(_field(event, "usage")),
        model=_text_field(event, "model"),
        provider=_text_field(event, "provider"),
        provider_summary=_text_field(_field(event, "openrouter_metadata"), "summary"),
        service_tier=_text_field(event, "service_tier"),
        error=str(error) if error else None,
    )


def chat_events(call: ChatCall) -> AsyncIterator[ChatChunk]:
    """Pick the OpenRouter or httpx event stream for one chat call.

    Parameters
    ----------
    call : ChatCall
        Request. ``tune.uses_openrouter_sdk`` selects the SDK.

    Returns
    -------
    AsyncIterator
        One ``ChatChunk`` per event. A refused request raises ``ChatHttpError``.
    """
    if call.tune.uses_openrouter_sdk:
        return _iter_openrouter_events(call)
    return _iter_httpx_sse_events(call)
