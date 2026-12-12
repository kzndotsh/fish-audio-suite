"""Duplex LLM token stream behind a swappable ``ChatBackend``.

Two backends ship: an OpenAI-compatible httpx client for any chat-completions
server, and the OpenRouter SDK as an opt-in adapter. ``LlmTune.backend`` picks
one. Both share the event consumer, the 429 retry, and the cut-off continuation.
Everything that belongs to one provider, the wire formats and OpenRouter's routing,
model check and usage report, lives in ``llm.transports``.

A refusal that every later turn would get too (401, 402, 404, or a model that no
provider serves) raises ``ChatUnusableError``, which ends the session.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import re
import time
from collections.abc import AsyncGenerator, AsyncIterator, Coroutine
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Final, Protocol

import httpx

from fish_audio_suite_kit import (
    bearer,
    cue_pattern,
    ends_sentence,
    strip_base,
    utf8_text,
)
from fish_audio_suite_voice.cli.wording import short_model
from fish_audio_suite_voice.llm.messages import ChatMessage
from fish_audio_suite_voice.llm.transports import (
    ChatCall,
    ChatChunk,
    ChatEmptyReplyError,
    ChatHttpError,
    chat_events,
    check_openrouter_model,
    http_client,
    openrouter_client,
    openrouter_http,
    provider_brief,
    routed_model,
    unusable,
    unusable_reason,
    usage_brief,
)
from fish_audio_suite_voice.llm.tune import LlmTune
from fish_audio_suite_voice.logutil.debug import debug, warn
from fish_audio_suite_voice.session.cancel import (
    all_cancel_noise,
    is_cancel_noise,
    is_own_cancel,
    never,
    reap,
)
from fish_audio_suite_voice.session.events import notice
from fish_audio_suite_voice.session.pause import sleep_unless

__all__ = [
    "ChatBackend",
    "llm_token_stream",
    "open_chat_backend",
]

# A longer Retry-After than this ends the reply instead of stalling the turn.
_LLM_429_CAP_S: Final = 15.0
# A rate-limit 429 with no Retry-After is retried once after this pause. A shared
# provider pool (one host behind an OpenRouter model) often clears in a second.
_LLM_429_DEFAULT_S: Final = 1.0
# A cue after a finished sentence is not a cut-off. "Hello. [break]" is done.
_TRAIL_CUE_RE: Final = re.compile(rf"(?:\s*{cue_pattern(80, min_chars=0, flat=True)})+\s*$")
# A follow-up with no sentence end in its first 240 characters is a runaway,
# not the missing words. One of at most 80 with no sentence end is kept whole.
_CONT_SCAN: Final = 240
_CONT_BARE: Final = 80
# The LLM connection is kept warm while the session idles: a HEAD to the models URL every
# this many seconds without a request. Servers and balancers drop an idle connection after
# about a minute, and the next reply would pay DNS, TCP and TLS again (100-500 ms).
_WARM_EVERY_S: Final = 45.0
# How long a reply waits for a warm-up still in flight before cancelling it. The warm-up
# is usually opening the very connection the reply will use, so waiting a moment is free.
_WARM_JOIN_S: Final = 1.0


def _delta_content(chunk: ChatChunk, *, already: bool) -> str:
    # An empty delta is the end of a streamed reply. After tokens have been
    # spoken, the full message on it is a second copy, so only a refusal counts.
    # Before any token, a null or blank delta leaves the reply on the message.
    if chunk.text:
        return chunk.text
    if already:
        return chunk.refusal
    return chunk.refusal or chunk.message or chunk.message_refusal


@dataclass(slots=True)
class _ChatStats:
    yielded: int = 0
    last_finish: str | None = None
    last_usage: dict[str, Any] | None = None
    last_model: str = ""
    last_provider: str = ""
    last_tier: str = ""
    aborted: bool = False
    refused: ChatHttpError | None = None
    # time.perf_counter: the first and the last piece of text.
    first_at: float | None = None
    last_at: float | None = None


class _HeldStats:
    def __init__(self) -> None:
        self.stats = _ChatStats()
        self.stopped = ""


def _note_chat_event(chunk: ChatChunk, stats: _ChatStats) -> str:
    if chunk.error is not None:
        warn(f"[llm] stream error: {chunk.error}")
        stats.aborted = True
        return ""
    if chunk.usage is not None:
        stats.last_usage = chunk.usage
    stats.last_model = chunk.model or stats.last_model
    stats.last_provider = chunk.provider or stats.last_provider or chunk.provider_summary
    if chunk.finish is not None:
        stats.last_finish = chunk.finish
    stats.last_tier = chunk.service_tier or stats.last_tier
    piece = _delta_content(chunk, already=stats.yielded > 0)
    if piece:
        stats.yielded += 1
        stats.last_at = time.perf_counter()
        if stats.first_at is None:
            stats.first_at = stats.last_at
    return utf8_text(piece)


async def _next_chat_event(events: AsyncIterator[ChatChunk]) -> ChatChunk:
    return await anext(events)


async def _consume_chat_events(
    events: AsyncIterator[ChatChunk],
    cancel: asyncio.Event | None,
    stats: _ChatStats,
) -> AsyncGenerator[str, None]:
    # async for only notices cancel after the next token. Ctrl+C during a
    # stalled reply would wait until the provider sends something.
    incoming = aiter(events)
    pending: asyncio.Task[ChatChunk] = asyncio.create_task(_next_chat_event(incoming))
    try:
        while True:
            if not await _event_or_cancel(pending, cancel):
                return
            try:
                event = pending.result()
            except StopAsyncIteration:
                return
            pending = asyncio.create_task(_next_chat_event(incoming))
            piece = _note_chat_event(event, stats)
            if stats.aborted:
                return
            if piece:
                yield piece
    finally:
        if not pending.done():
            pending.cancel()
            await reap(pending)
        elif not pending.cancelled():
            # A read that failed after the consumer stopped is not news. Taking
            # its exception keeps asyncio from logging it as never retrieved.
            pending.exception()


async def _event_or_cancel(pending: asyncio.Task[ChatChunk], cancel: asyncio.Event | None) -> bool:
    """Return whether ``pending`` finished. False means cancel won."""
    if cancel is None:
        await asyncio.wait({pending})
        return True
    if cancel.is_set():
        return False
    stopped = asyncio.create_task(cancel.wait())
    try:
        done, _pending = await asyncio.wait(
            {pending, stopped},
            return_when=asyncio.FIRST_COMPLETED,
        )
    finally:
        if not stopped.done():
            stopped.cancel()
            await reap(stopped)
    return pending in done


def _finish_llm(stats: _ChatStats, route_model: str) -> None:
    if stats.aborted:
        return
    debug(
        "llm.stream_end finish={} {} chunks={} provider={} model={}{}",
        stats.last_finish,
        usage_brief(stats.last_usage),
        stats.yielded,
        provider_brief(stats.last_provider),
        short_model(stats.last_model or route_model),
        f" tier={stats.last_tier}" if stats.last_tier else "",
    )
    if stats.yielded == 0:
        warn(f"[llm] empty reply (model={route_model} finish={stats.last_finish!r})")


def _empty_reply(stats: _ChatStats, cancel: asyncio.Event | None) -> ChatEmptyReplyError | None:
    """Return the error for a reply that ended normally with no text, else None."""
    if stats.aborted or stats.refused is not None or stats.last_finish is None:
        return None
    if cancel is not None and cancel.is_set():
        return None
    if stats.last_finish != "length":
        return ChatEmptyReplyError("[llm said nothing]")
    if _reasoning_tokens(stats.last_usage):
        return ChatEmptyReplyError(
            "[llm said nothing: it spent FISH_LLM_MAX_TOKENS thinking. "
            "Set FISH_LLM_REASONING_EFFORT=none, or low]"
        )
    return ChatEmptyReplyError(
        "[llm said nothing: it hit FISH_LLM_MAX_TOKENS before writing. "
        "A thinking model may have spent them thinking: see FISH_LLM_REASONING_EFFORT]"
    )


def _reasoning_tokens(usage: dict[str, Any] | None) -> int | None:
    details = (usage or {}).get("completion_tokens_details") or {}
    reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
    return reasoning if isinstance(reasoning, int) else None


def _stream_time(stats: _ChatStats, started: float) -> str:
    """Say how long the reply took to come: to its first text, then to its end."""
    total = f"total {(time.perf_counter() - started) * 1000:.0f}ms"
    if stats.first_at is None or stats.last_at is None:
        return f"{total}, no text"
    writing_s = stats.last_at - stats.first_at
    return (
        f"{total}, first text {(stats.first_at - started) * 1000:.0f}ms,"
        f" writing {writing_s * 1000:.0f}ms{_rate(stats.last_usage, writing_s)}"
    )


def _rate(usage: dict[str, Any] | None, writing_s: float) -> str:
    """Return the tokens per second of the text, leaving out reasoning written before it."""
    out = (usage or {}).get("completion_tokens")
    if not isinstance(out, int):
        return ""
    if (reasoning := _reasoning_tokens(usage)) is not None:
        out -= reasoning
    if out <= 1 or writing_s <= 0:
        return ""
    return f", {out / writing_s:.0f} tokens/s"


def _group_text(exc: BaseException) -> str:
    # str(ExceptionGroup) is "llm (1 sub-exception)". The provider message
    # is on the nested error, so without this the log would not say why.
    if isinstance(exc, BaseExceptionGroup):
        inner = "; ".join(_group_text(item) for item in exc.exceptions)
        return inner or str(exc)
    return str(exc)


class ChatBackend(Protocol):
    """A chat-completions provider the duplex loop can stream from.

    Notes
    -----
    ``stream`` yields text deltas for one reply and ends on cancel, an error
    that was already logged, or the end of the reply. A refusal no later turn
    could pass raises ``ChatUnusableError`` instead. ``aclose`` releases the
    connection pool or SDK client.
    """

    def stream(
        self,
        messages: list[ChatMessage],
        *,
        cancel: asyncio.Event | None = None,
        trace_id: str | None = None,
    ) -> AsyncIterator[str]:
        """Stream assistant text for ``messages``.

        Parameters
        ----------
        messages : list of dict
            OpenAI-style chat messages, including the system prompt.
        cancel : asyncio.Event or None, optional
            Stops the stream. Cancel is not a fatal duplex error.
        trace_id : str or None, optional
            Logged with the request.

        Returns
        -------
        AsyncIterator
            Text deltas. Empty deltas are omitted. Raises ``ChatEmptyReplyError`` when it
            is read to the end of a reply that finished with no text.
        """
        ...

    async def aclose(self) -> None:
        """Release the client held for this session."""
        ...


class _Backend:
    """Shared plumbing: one tune, one session id, one pooled client."""

    def __init__(
        self,
        tune: LlmTune,
        *,
        session_id: str | None = None,
        client: Any | None = None,
        http: httpx.AsyncClient | None = None,
    ) -> None:
        self.tune = tune
        self.session_id = session_id
        self._client = client
        self._http = http
        self._warm_http: httpx.AsyncClient | None = None
        self._warmer: asyncio.Task[None] | None = None
        self._last_used = time.monotonic()
        self._streaming = 0
        self._warming: asyncio.Task[None] | None = None
        self._model_check: asyncio.Task[None] | None = None

    def check_model(self, check: Coroutine[Any, Any, None]) -> None:
        """Run the model check in the background. The first reply waits for it if it must.

        Parameters
        ----------
        check : Coroutine
            Raises ``ChatUnusableError`` when the model cannot be used. Every reply then
            raises it, so the session ends at its first reply instead of at start-up.
        """
        started = time.perf_counter()

        def done(task: asyncio.Task[None]) -> None:
            if task.cancelled():
                return
            # Read here so a failure the session never reaches is not reported as lost.
            failed = task.exception()
            debug(
                "llm.model_check {} in {:.0f}ms",
                "failed" if failed is not None else "done",
                (time.perf_counter() - started) * 1000,
            )

        self._model_check = asyncio.create_task(check, name="llm-model-check")
        self._model_check.add_done_callback(done)

    async def _model_checked(self, cancel: asyncio.Event | None) -> bool:
        """Wait for the model check, raising what it raised.

        Returns
        -------
        bool
            False when ``cancel`` was set first: the reply ends, and the check goes on
            for the next one.
        """
        check = self._model_check
        if check is None:
            return True
        if not check.done():
            debug("llm.model_check still running: the reply waits for it")
        stopped = asyncio.ensure_future(cancel.wait()) if cancel is not None else None
        try:
            # Never the check itself is cancelled here: the next reply needs its answer.
            await asyncio.wait(
                {check} | ({stopped} if stopped else set()), return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            if stopped is not None and not stopped.done():
                stopped.cancel()
        if not check.done():
            debug("llm.model_check wait ended: the reply was cancelled")
            return False
        check.result()  # raises ChatUnusableError for a model that cannot be used
        return True

    def keep_warm(self, http: httpx.AsyncClient) -> None:
        """Open the connection ``http`` sends on now, and keep it open while the session idles.

        Parameters
        ----------
        http : httpx.AsyncClient
            The pooled client replies go out on. Stopped by ``aclose``.
        """
        self._warm_http = http
        self._warmer = asyncio.create_task(self._keep_warm(), name="llm-keep-warm")

    async def _keep_warm(self) -> None:
        await self._warm_now()
        while True:
            # Due one interval after the last traffic, not one after the last check.
            due_s = self._last_used + _WARM_EVERY_S - time.monotonic()
            if due_s > 0:
                await asyncio.sleep(due_s)
            elif self._streaming:
                # A reply still streaming keeps the connection in use however long it
                # runs, and its end counts as traffic.
                await asyncio.sleep(_WARM_EVERY_S)
            else:
                await self._warm_now()

    async def _warm_now(self) -> None:
        if self._streaming:
            # Never alongside a reply, the first one included: they would share a
            # connection, and the reply's end counts as traffic anyway.
            return
        # Its own task, so a reply that starts meanwhile can cancel it (``_in_use``).
        task = asyncio.ensure_future(self._warm())
        self._warming = task
        try:
            await asyncio.wait({task})
        finally:
            if not task.done():
                task.cancel()
            self._warming = None

    async def _warm(self) -> None:
        http = self._warm_http
        if http is None:
            return
        # Any status will do: the open connection is what is wanted, not the answer.
        url = f"{strip_base(self.tune.base)}/models"
        started = time.perf_counter()
        try:
            # The reply's own timeout, never a shorter one: over HTTP/2 the HEAD shares the
            # connection with a reply that may start meanwhile, and a read timeout on any
            # stream fails the whole connection, the reply with it.
            response = await http.head(
                url,
                headers={"Authorization": bearer(self.tune.api_key)},
                timeout=self.tune.timeout_s,
            )
        except httpx.HTTPError as exc:
            debug("llm.warm failed {}", type(exc).__name__)
            return
        finally:
            # A failed warm-up waits a whole interval too, rather than trying again at once.
            self._last_used = time.monotonic()
        ms = (time.perf_counter() - started) * 1000
        debug("llm.warm status={} {} {:.0f}ms", response.status_code, response.http_version, ms)

    def stream(
        self,
        messages: list[ChatMessage],
        *,
        cancel: asyncio.Event | None = None,
        trace_id: str | None = None,
    ) -> AsyncIterator[str]:
        """Stream assistant text. See ``ChatBackend.stream``."""
        self._last_used = time.monotonic()
        return self._in_use(
            cancel,
            llm_token_stream(
                messages,
                tune=self.tune,
                cancel=cancel,
                client=self._client,
                http=self._http,
                session_id=self.session_id,
                trace_id=trace_id,
            ),
        )

    async def _join_warm_up(self) -> None:
        """Let a warm-up in flight finish, or cancel it, before the reply sends.

        Over HTTP/2 a read timeout on any stream fails the whole connection, so a warm-up
        still waiting when the reply starts could end the reply. A cancelled read is not
        such a failure: httpcore resets that one stream and keeps the connection.
        """
        pending = self._warming
        if pending is None or pending.done():
            return
        await asyncio.wait({pending}, timeout=_WARM_JOIN_S)
        if not pending.done():
            debug("llm.warm cancelled: a reply started")
            pending.cancel()
            await asyncio.wait({pending})

    async def _in_use(
        self, cancel: asyncio.Event | None, tokens: AsyncIterator[str]
    ) -> AsyncIterator[str]:
        """Yield ``tokens``, counting the reply as traffic from its first read to its end."""
        self._streaming += 1
        try:
            if not await self._model_checked(cancel):
                return
            await self._join_warm_up()
            async for token in tokens:
                yield token
        finally:
            try:
                # A reader that stops early must still end the request it started.
                if (close := getattr(tokens, "aclose", None)) is not None:
                    await close()
            finally:
                self._streaming -= 1
                self._last_used = time.monotonic()

    async def aclose(self) -> None:
        """Stop keeping the connection warm, and close the pooled client if this opened one."""
        check, self._model_check = self._model_check, None
        if check is not None and not check.done():
            check.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await check
        warmer, self._warmer = self._warmer, None
        if warmer is not None:
            warmer.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await warmer
        http, self._http = self._http, None
        if http is not None:
            with contextlib.suppress(Exception):
                await http.aclose()


@asynccontextmanager
async def open_chat_backend(
    tune: LlmTune,
    *,
    session_id: str | None = None,
) -> AsyncGenerator[ChatBackend, None]:
    """Open the backend that ``tune.backend`` names for one duplex session.

    Parameters
    ----------
    tune : LlmTune
        Backend, base URL, key, model, and request settings.
    session_id : str or None, optional
        Sent with every OpenRouter request so its logs group by session.

    Yields
    ------
    ChatBackend
        Ready to stream. Closed when the context exits.

    Notes
    -----
    The OpenRouter backend checks the model once, in the background, so the session does
    not wait for it. When OpenRouter does not know the model or no provider serves it,
    every reply raises ``ChatUnusableError``; a lookup that itself fails only warns.
    """
    if tune.uses_openrouter_sdk:
        async with openrouter_http() as http, openrouter_client(tune, http) as sdk:
            backend = _Backend(tune, session_id=session_id, client=sdk)
            # Closed on every path from here: the check below is a task that must not
            # outlive the OpenRouter client it uses.
            try:
                # Two round trips to OpenRouter (0.5 to 1.5 s): the session starts
                # meanwhile, and only a reply asked for before they end waits for them.
                backend.check_model(check_openrouter_model(sdk, tune))
                # The SDK loads its chat module on first use, about 150 ms, so the first
                # reply would pay for it.
                _ = sdk.chat
                backend.keep_warm(http)
                yield backend
            finally:
                await backend.aclose()
        return
    pooled = http_client(tune)
    backend = _Backend(tune, session_id=session_id, http=pooled)
    backend.keep_warm(pooled)
    try:
        yield backend
    finally:
        await backend.aclose()


async def llm_token_stream(
    messages: list[ChatMessage],
    *,
    tune: LlmTune,
    cancel: asyncio.Event | None = None,
    client: Any | None = None,
    http: httpx.AsyncClient | None = None,
    session_id: str | None = None,
    trace_id: str | None = None,
) -> AsyncIterator[str]:
    """Stream assistant text from OpenRouter or a generic chat-completions URL.

    Parameters
    ----------
    messages : list of dict
        OpenAI-style chat messages, including the system prompt.
    tune : LlmTune
        Backend, base URL, key, model and request settings.
    cancel : asyncio.Event or None, optional
        Stops the stream. Cancel is not a fatal duplex error.
    client : Any or None, optional
        An already-open OpenRouter client. Created when omitted.
    http : httpx.AsyncClient or None, optional
        A pooled client for the OpenAI-compatible backend. A one-shot client
        is used when omitted.
    session_id : str or None, optional
        One duplex session id sent on every OpenRouter call.
    trace_id : str or None, optional
        Logged with the request. Not an OpenTelemetry span.

    Yields
    ------
    str
        Text deltas. Empty deltas are omitted.

    Notes
    -----
    A 429 that arrives before the first text delta waits for ``Retry-After`` and
    tries once more when that wait is at most 15 seconds. With no
    ``Retry-After`` it waits one second and tries once more, unless the quota is
    exhausted. Once any text has been yielded there is no retry. A longer wait,
    a spent quota, or cancel ends the iterator. A 401, 402 or 404 raises
    ``ChatUnusableError``, because every later turn would fail the same way.
    Any other stream error is logged and ends the iterator. With
    ``tune.continuation`` on, a ``stop`` before a sentence end sends one more
    request with that text as the assistant line, and only a suffix that
    continues the sentence is yielded. A ``reasoning`` field on a stream event
    is not spoken.
    """
    routed = routed_model(tune)
    batch: list[ChatMessage] = messages
    spoken: list[str] = []
    generations = (1, 2) if tune.continuation else (1,)
    for generation in generations:
        if generation == 2:
            notice("  [llm cut off, continuing]")
        held = _HeldStats()
        extra: list[str] = []
        async for piece in _stream_generation(
            batch,
            tune=tune,
            route_model=routed,
            cancel=cancel,
            client=client,
            http=http,
            session_id=session_id,
            trace_id=trace_id,
            held=held,
        ):
            if generation == 1:
                spoken.append(piece)
                yield piece
            else:
                extra.append(piece)
        if held.stopped != "done" or generation == 2:
            suffix = _continuation_suffix("".join(spoken), "".join(extra))
            if suffix:
                yield suffix
            return
        text = "".join(spoken)
        if not text.strip() and (empty := _empty_reply(held.stats, cancel)) is not None:
            raise empty
        if not _cut_off(text, held.stats, cancel):
            return
        batch = [*messages, {"role": "assistant", "content": text}]


def _cut_off(text: str, stats: _ChatStats, cancel: asyncio.Event | None) -> bool:
    # finish=length used the cap. Another call would spend the cap again.
    if stats.aborted or stats.last_finish != "stop":
        return False
    if cancel is not None and cancel.is_set():
        return False
    body = _TRAIL_CUE_RE.sub("", text.strip()).strip()
    if not body:
        return False
    return not ends_sentence(body)


def _continuation_suffix(partial: str, more: str) -> str:
    # A prefill reply sometimes repeats the line it was given. A capital after
    # "You can" is a new document, not the missing words.
    more = more.removeprefix(partial)
    lead = more.lstrip()
    if not lead or lead[0].isupper():
        return ""
    if partial and not partial[-1].isspace() and not more[0].isspace() and more[0].isalnum():
        more = " " + more
    return _first_sentence(more)


def _first_sentence(text: str) -> str:
    window = text[:_CONT_SCAN]
    for index in range(1, len(window) + 1):
        if ends_sentence(window[:index]):
            return window[:index]
    if len(text) <= _CONT_BARE:
        return text
    return ""


async def _stream_generation(
    messages: list[ChatMessage],
    *,
    tune: LlmTune,
    route_model: str,
    cancel: asyncio.Event | None,
    client: Any | None,
    http: httpx.AsyncClient | None,
    session_id: str | None,
    trace_id: str | None,
    held: _HeldStats,
) -> AsyncIterator[str]:
    debug(
        "llm.request model={} msgs={} nitro={}",
        short_model(route_model),
        len(messages),
        tune.nitro,
    )
    # One clock for the whole request: a 429 and its wait count, and a stream that is
    # cancelled or fails still says how long it ran.
    started = time.perf_counter()
    try:
        for attempt in (1, 2):
            stats = _ChatStats()
            held.stats = stats
            try:
                events = chat_events(
                    ChatCall(
                        messages=messages,
                        tune=tune,
                        route_model=route_model,
                        client=client,
                        http=http,
                        session_id=session_id,
                        trace_id=trace_id,
                    )
                )
                async for piece in _consume_chat_events(events, cancel, stats):
                    yield piece
            except ChatHttpError as refused:
                stats.aborted = True
                stats.refused = refused
                reason = unusable_reason(refused.status, route_model)
                if reason is not None:
                    raise unusable(reason) from refused
            except asyncio.CancelledError:
                held.stopped = "cancel"
                # Only our own cancel flag may end the stream quietly. An outer
                # cancellation (asyncio.timeout, a task group) has to propagate.
                if not is_own_cancel(cancel):
                    raise
                return
            except GeneratorExit:
                held.stopped = "cancel"
                return
            except BaseExceptionGroup as exc:
                if all_cancel_noise(exc, cancelled=cancel is not None and cancel.is_set()):
                    held.stopped = "cancel"
                    return
                warn(f"[llm] {_group_text(exc)}")
                stats.aborted = True
            except Exception as e:  # noqa: BLE001 - stream boundary: reported by warn, then retry or finish
                if is_cancel_noise(e, cancelled=cancel is not None and cancel.is_set()):
                    held.stopped = "cancel"
                    return
                warn(f"[llm] {e}")
                stats.aborted = True
            if attempt == 1 and await _maybe_retry_429(stats, cancel):
                continue
            _finish_llm(stats, route_model)
            held.stopped = "done"
            return
    finally:
        debug(
            "llm.stream_time {} ({})", _stream_time(held.stats, started), held.stopped or "failed"
        )


def _retry_wait(stats: _ChatStats, cancel: asyncio.Event | None) -> float | None:
    refused = stats.refused
    if refused is None or refused.status != 429 or stats.yielded or refused.quota_exhausted:
        return None
    wait = refused.retry_after_s
    if wait is None:
        wait = _LLM_429_DEFAULT_S
    if not math.isfinite(wait) or wait < 0 or wait > _LLM_429_CAP_S:
        return None
    if cancel is not None and cancel.is_set():
        return None
    return wait


def _wait_label(seconds: float) -> str:
    if seconds == int(seconds):
        return str(int(seconds))
    return f"{seconds:.1f}"


async def _maybe_retry_429(stats: _ChatStats, cancel: asyncio.Event | None) -> bool:
    wait = _retry_wait(stats, cancel)
    if wait is None:
        return False
    notice(f"  [llm 429, retrying in {_wait_label(wait)}s]")
    return not await sleep_unless(wait, cancel.is_set if cancel is not None else never)
