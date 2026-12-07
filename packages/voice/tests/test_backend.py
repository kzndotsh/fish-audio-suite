from __future__ import annotations

import asyncio
import json
import socket
import tempfile
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from h2_server import H2Server

from fish_audio_suite_voice.asr.transcribe import asr_client
from fish_audio_suite_voice.llm.client import ChatBackend, open_chat_backend
from fish_audio_suite_voice.llm.transports import (
    chat_completions_url,
    http_client,
    openrouter_http,
)
from fish_audio_suite_voice.llm.tune import LlmTune

SSE = (
    'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
    'data: {"choices":[{"delta":{"content":" there"},"finish_reason":"stop"}]}\n\n'
    "data: [DONE]\n\n"
)


def _http_tune(**kw: Any) -> LlmTune:
    fields: dict[str, Any] = {
        "base": "https://llm.example.test/v1",
        "api_key": "sk-test",
        "model": "some/model",
    }
    fields.update(kw)
    return LlmTune(**fields)


def _install_transport(
    monkeypatch: pytest.MonkeyPatch, handler: Any, made: list[httpx.AsyncClient]
) -> None:
    real = httpx.AsyncClient

    def factory(**kwargs: Any) -> httpx.AsyncClient:
        client = real(transport=httpx.MockTransport(handler), **kwargs)
        made.append(client)
        return client

    monkeypatch.setattr("fish_audio_suite_voice.llm.transports.httpx.AsyncClient", factory)


def test_openai_backend_streams_and_sends_no_attribution_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            seen.append(request)
        return httpx.Response(200, text=SSE, headers={"content-type": "text/event-stream"})

    made: list[httpx.AsyncClient] = []
    _install_transport(monkeypatch, handler, made)

    async def run() -> list[str]:
        async with open_chat_backend(_http_tune(temperature=0.3)) as backend:
            backend_: ChatBackend = backend
            return [tok async for tok in backend_.stream([{"role": "user", "content": "hi"}])]

    assert "".join(asyncio.run(run())) == "Hello there"
    request = seen[0]
    assert str(request.url) == chat_completions_url("https://llm.example.test/v1")
    assert request.headers["authorization"] == "Bearer sk-test"
    assert "http-referer" not in request.headers
    assert "x-title" not in request.headers
    body = json.loads(request.content)
    assert body["temperature"] == 0.3
    assert body["max_tokens"] == 1200
    assert body["model"] == "some/model"


def test_openai_backend_reuses_one_pooled_client_and_closes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=SSE)

    made: list[httpx.AsyncClient] = []
    _install_transport(monkeypatch, handler, made)

    async def run() -> None:
        async with open_chat_backend(_http_tune()) as backend:
            for _ in range(3):
                async for _tok in backend.stream([{"role": "user", "content": "hi"}]):
                    pass
            assert len(made) == 1
            assert not made[0].is_closed

    asyncio.run(run())
    assert len(made) == 1
    assert made[0].is_closed


def test_openai_backend_does_not_ask_for_nitro_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            bodies.append(json.loads(request.content))
        return httpx.Response(200, text=SSE)

    _install_transport(monkeypatch, handler, [])

    async def run() -> None:
        async with open_chat_backend(_http_tune(nitro=True)) as backend:
            async for _tok in backend.stream([{"role": "user", "content": "hi"}]):
                pass

    asyncio.run(run())
    assert bodies[0]["model"] == "some/model"
    assert "provider" not in bodies[0]


def test_openrouter_backend_checks_the_model_once_and_passes_the_session_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    sent: list[dict[str, Any]] = []

    class _Event:
        def __init__(self, text: str) -> None:
            self.choices = [
                type(
                    "C", (), {"delta": type("D", (), {"content": text})(), "finish_reason": None}
                )()
            ]

    class _Stream:
        async def __aenter__(self) -> _Stream:
            return self

        async def __aexit__(self, *_exc: object) -> None:
            return None

        async def __aiter__(self):
            yield _Event("Hi")

    class _Chat:
        async def send_async(self, **kwargs: Any) -> _Stream:
            sent.append(kwargs)
            return _Stream()

    class _Models:
        async def get_async(self, **kwargs: Any) -> object:
            calls.append(f"{kwargs['author']}/{kwargs['slug']}")
            return type("R", (), {"data": type("M", (), {"id": "org/model"})()})()

    class _Client:
        chat = _Chat()
        models = _Models()

        def __init__(self, **_kwargs: object) -> None:
            return None

        async def __aenter__(self) -> _Client:
            return self

        async def __aexit__(self, *_exc: object) -> None:
            return None

    monkeypatch.setattr("openrouter.OpenRouter", _Client)
    # The backend keeps its connection warm; that request must not leave the test.
    _install_transport(monkeypatch, lambda _request: httpx.Response(200), [])
    tune = LlmTune(api_key="sk", model="org/model")

    async def run() -> str:
        async with open_chat_backend(tune, session_id="sess-1") as backend:
            first = "".join([t async for t in backend.stream([{"role": "user", "content": "a"}])])
            await asyncio.sleep(0)
            async for _ in backend.stream([{"role": "user", "content": "b"}]):
                pass
            return first

    assert asyncio.run(run()) == "Hi"
    assert calls == ["org/model"]
    assert sent[0]["session_id"] == "sess-1"
    assert sent[1]["session_id"] == "sess-1"


def test_session_clients_keep_idle_connections_between_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # httpx closes an idle connection after 5 s by default, shorter than the gap
    # between two turns, so each turn would pay a new TLS handshake.
    built: list[httpx.Limits] = []
    real = httpx.AsyncClient

    def recording(**kwargs: Any) -> httpx.AsyncClient:
        built.append(kwargs["limits"])
        return real(**kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", recording)

    async def check() -> None:
        async with asr_client(), http_client(LlmTune()):
            pass

    asyncio.run(check())
    assert len(built) == 2
    assert all(
        limits.keepalive_expiry is not None and limits.keepalive_expiry > 60 for limits in built
    )


def test_the_llm_clients_speak_http2(monkeypatch: pytest.MonkeyPatch) -> None:
    # Over HTTP/1.1 a cancelled early reply closes its connection, and the next request
    # pays a new TLS handshake. Over HTTP/2 only that stream is reset.
    built: list[dict[str, Any]] = []
    real = httpx.AsyncClient

    def recording(**kwargs: Any) -> httpx.AsyncClient:
        built.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", recording)

    async def check() -> None:
        async with http_client(LlmTune()), openrouter_http():
            pass

    asyncio.run(check())
    assert [kwargs.get("http2") for kwargs in built] == [True, True]


def test_the_backend_opens_its_connection_before_the_first_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200)

    _install_transport(monkeypatch, handler, [])

    async def run() -> None:
        async with open_chat_backend(_http_tune()):
            await asyncio.sleep(0.05)

    asyncio.run(run())
    assert [(r.method, str(r.url)) for r in seen] == [
        ("HEAD", "https://llm.example.test/v1/models")
    ]
    assert seen[0].headers["authorization"] == "Bearer sk-test"


def test_an_idle_backend_keeps_its_connection_warm_and_a_busy_one_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    heads: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            heads.append(0)
        return httpx.Response(200, text=SSE)

    _install_transport(monkeypatch, handler, [])
    monkeypatch.setattr("fish_audio_suite_voice.llm.client._WARM_EVERY_S", 0.02)

    async def idle() -> int:
        async with open_chat_backend(_http_tune()):
            await asyncio.sleep(0.15)
        return len(heads)

    assert asyncio.run(idle()) >= 3
    heads.clear()
    # Requests 0.01 s apart against a 0.1 s warm-up: a runner that stalls for a few
    # milliseconds stays far inside the interval. 30 of them run past three intervals, so
    # a warm-up on a fixed timer sends at least four HEADs.
    monkeypatch.setattr("fish_audio_suite_voice.llm.client._WARM_EVERY_S", 0.1)

    async def busy() -> int:
        async with open_chat_backend(_http_tune()) as backend:
            await asyncio.sleep(0.005)
            for _ in range(30):
                async for _tok in backend.stream([{"role": "user", "content": "hi"}]):
                    pass
                await asyncio.sleep(0.01)
        return len(heads)

    # The opening warm-up, and at most one more if the runner stalls for a whole
    # interval between two replies: each reply keeps the connection in use.
    assert asyncio.run(busy()) <= 2


def test_a_warm_up_that_fails_is_only_logged(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            raise httpx.ConnectError("down", request=request)
        return httpx.Response(200, text=SSE)

    _install_transport(monkeypatch, handler, [])

    async def run() -> str:
        async with open_chat_backend(_http_tune()) as backend:
            await asyncio.sleep(0.01)
            return "".join([t async for t in backend.stream([{"role": "user", "content": "hi"}])])

    assert asyncio.run(run()) == "Hello there"


def test_a_reply_that_streams_past_the_warm_up_interval_sends_no_warm_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    heads: list[float] = []

    async def slow_sse() -> AsyncIterator[bytes]:
        for line in SSE.splitlines(keepends=True):
            await asyncio.sleep(0.03)
            yield line.encode()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            heads.append(0)
            return httpx.Response(200)
        return httpx.Response(200, content=slow_sse())

    _install_transport(monkeypatch, handler, [])
    monkeypatch.setattr("fish_audio_suite_voice.llm.client._WARM_EVERY_S", 0.02)

    async def run() -> str:
        async with open_chat_backend(_http_tune()) as backend:
            await asyncio.sleep(0.005)
            return "".join([t async for t in backend.stream([{"role": "user", "content": "hi"}])])

    assert asyncio.run(run()) == "Hello there"
    # Only the opening warm-up: the reply took about 0.2 s, ten intervals, and was traffic.
    assert len(heads) == 1


def test_the_warm_up_is_due_one_interval_after_the_last_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    heads: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            heads.append(time.monotonic())
            return httpx.Response(200)
        return httpx.Response(200, text=SSE)

    _install_transport(monkeypatch, handler, [])
    monkeypatch.setattr("fish_audio_suite_voice.llm.client._WARM_EVERY_S", 0.1)

    async def run() -> float:
        async with open_chat_backend(_http_tune()) as backend:
            await asyncio.sleep(0.03)
            async for _tok in backend.stream([{"role": "user", "content": "hi"}]):
                pass
            replied = time.monotonic()
            await asyncio.sleep(0.2)
        return replied

    replied = asyncio.run(run())
    # The opening warm-up, then one 0.1 s after the reply, not 0.2 s after the opening one.
    assert len(heads) >= 2
    assert 0.08 <= heads[1] - replied <= 0.15


def test_the_warm_up_waits_as_long_as_a_reply_would(monkeypatch: pytest.MonkeyPatch) -> None:
    # Over HTTP/2 the HEAD shares a connection with a reply, and a read timeout on any
    # stream fails the connection: a shorter one would end the reply early.
    timeouts: list[dict[str, float]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            timeouts.append(request.extensions["timeout"])
        return httpx.Response(200)

    _install_transport(monkeypatch, handler, [])

    async def run() -> None:
        async with open_chat_backend(_http_tune(timeout_s=77.0)):
            await asyncio.sleep(0.02)

    asyncio.run(run())
    assert timeouts[0]["read"] == 77.0


def test_a_reply_waits_for_a_warm_up_in_flight_then_sends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            await asyncio.sleep(0.05)
            order.append("head done")
            return httpx.Response(200)
        order.append("reply sent")
        return httpx.Response(200, text=SSE)

    _install_transport(monkeypatch, handler, [])

    async def run() -> str:
        async with open_chat_backend(_http_tune()) as backend:
            await asyncio.sleep(0.01)  # the warm-up is in flight
            return "".join([t async for t in backend.stream([{"role": "user", "content": "hi"}])])

    assert asyncio.run(run()) == "Hello there"
    assert order == ["head done", "reply sent"]


def test_a_reply_cancels_a_warm_up_that_hangs_and_goes_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Over HTTP/2 a warm-up that later timed out would fail the reply's connection. A
    # cancelled one does not, so the reply cancels it rather than share the wait.
    cancelled: list[bool] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.append(True)
                raise
            return httpx.Response(200)
        return httpx.Response(200, text=SSE)

    _install_transport(monkeypatch, handler, [])
    monkeypatch.setattr("fish_audio_suite_voice.llm.client._WARM_JOIN_S", 0.05)

    async def run() -> tuple[str, float]:
        async with open_chat_backend(_http_tune()) as backend:
            await asyncio.sleep(0.01)
            started = time.monotonic()
            text = "".join([t async for t in backend.stream([{"role": "user", "content": "hi"}])])
            return text, time.monotonic() - started

    text, took = asyncio.run(run())
    assert text == "Hello there"
    assert cancelled == [True]
    assert took < 1.0


def test_a_first_reply_sent_at_once_gets_no_warm_up_beside_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    heads_during_reply: list[bool] = []
    replying = False

    async def slow_sse() -> AsyncIterator[bytes]:
        for line in SSE.splitlines(keepends=True):
            await asyncio.sleep(0.02)
            yield line.encode()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            heads_during_reply.append(replying)
            return httpx.Response(200)
        return httpx.Response(200, content=slow_sse())

    _install_transport(monkeypatch, handler, [])

    async def run() -> str:
        nonlocal replying
        async with open_chat_backend(_http_tune()) as backend:
            # No await before the reply: the warm-up task has not run yet.
            replying = True
            text = "".join([t async for t in backend.stream([{"role": "user", "content": "hi"}])])
            replying = False
            return text

    assert asyncio.run(run()) == "Hello there"
    assert True not in heads_during_reply


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="the fake server needs a Unix socket")
def test_over_http2_a_cancelled_warm_up_leaves_the_reply_its_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A real HTTP/2 connection, not a mock transport: the warm-up HEAD stalls, a reply
    # starts on the same connection, cancels the HEAD, and must still arrive whole.
    server = H2Server(body=[line.encode() for line in SSE.splitlines(keepends=True)])
    path = str(Path(tempfile.mkdtemp(prefix="h2")) / "llm")
    real = httpx.AsyncClient

    def h2c(**kwargs: Any) -> httpx.AsyncClient:
        # Cleartext HTTP/2 (prior knowledge) over the Unix socket.
        transport = httpx.AsyncHTTPTransport(
            uds=path, http1=False, http2=True, limits=kwargs["limits"]
        )
        return real(transport=transport, **kwargs)

    monkeypatch.setattr("fish_audio_suite_voice.llm.transports.httpx.AsyncClient", h2c)
    monkeypatch.setattr("fish_audio_suite_voice.llm.client._WARM_JOIN_S", 0.1)

    async def run() -> tuple[str, str]:
        await server.start(path)
        try:
            # A short timeout: a HEAD left waiting would time out before the second reply,
            # and over HTTP/2 that read timeout fails the connection both replies use.
            tune = _http_tune(base="http://llm.test/v1", timeout_s=0.3)
            async with open_chat_backend(tune) as backend:
                for _ in range(100):
                    if server.heads:
                        break
                    await asyncio.sleep(0.01)
                first = "".join(
                    [t async for t in backend.stream([{"role": "user", "content": "a"}])]
                )
                await asyncio.sleep(0.35)
                second = "".join(
                    [t async for t in backend.stream([{"role": "user", "content": "b"}])]
                )
                return first, second
        finally:
            await server.stop()

    assert asyncio.run(run()) == ("Hello there", "Hello there")
    assert server.heads == 1  # never answered: the first reply cancelled it
    assert server.replies == 2
    assert server.connections == 1  # both replies on the connection the HEAD shared


# The model check runs in the background: the session starts at once, and only a reply
# asked for before the check ends waits for it.


def _quick_backend(monkeypatch: pytest.MonkeyPatch) -> Any:
    from fish_audio_suite_voice.llm import client

    async def one_token(*_a: object, **_k: object) -> AsyncIterator[str]:
        yield "ok"

    monkeypatch.setattr(client, "llm_token_stream", one_token)
    return client._Backend(LlmTune(api_key="sk", model="org/model"))


async def _read(backend: Any) -> list[str]:
    return [token async for token in backend.stream([{"role": "user", "content": "hi"}])]


def test_a_reply_waits_for_the_model_check_still_running(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = _quick_backend(monkeypatch)

    async def run() -> None:
        checked = asyncio.Event()

        async def check() -> None:
            await checked.wait()

        backend.check_model(check())
        reading = asyncio.create_task(_read(backend))
        await asyncio.sleep(0.05)
        assert not reading.done()  # held until the check ends
        checked.set()
        assert await reading == ["ok"]
        assert await _read(backend) == ["ok"]  # a check done once is not waited for again
        await backend.aclose()

    asyncio.run(asyncio.wait_for(run(), 5))


def test_an_unusable_model_found_in_the_background_fails_every_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fish_audio_suite_voice.llm.transports import ChatUnusableError

    backend = _quick_backend(monkeypatch)

    async def run() -> None:
        async def check() -> None:
            raise ChatUnusableError("unknown model org/model")

        backend.check_model(check())
        for _ in range(2):
            with pytest.raises(ChatUnusableError, match="unknown model"):
                await _read(backend)
        await backend.aclose()

    asyncio.run(asyncio.wait_for(run(), 5))


def test_a_session_that_ends_first_cancels_the_check(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = _quick_backend(monkeypatch)
    ran: list[str] = []

    async def run() -> None:
        async def check() -> None:
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                ran.append("cancelled")
                raise

        backend.check_model(check())
        await asyncio.sleep(0)
        await backend.aclose()

    asyncio.run(asyncio.wait_for(run(), 5))
    assert ran == ["cancelled"]


def test_the_openrouter_backend_opens_before_its_model_lookup_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    looked_up = asyncio.Event()
    asked: list[str] = []

    class _Models:
        async def get_async(self, **kwargs: Any) -> object:
            asked.append(f"{kwargs['author']}/{kwargs['slug']}")
            await looked_up.wait()  # OpenRouter answering slowly
            return type("R", (), {"data": type("M", (), {"id": "org/model"})()})()

    class _Client:
        chat = object()
        models = _Models()

        def __init__(self, **_kwargs: object) -> None:
            return None

        async def __aenter__(self) -> _Client:
            return self

        async def __aexit__(self, *_exc: object) -> None:
            return None

    monkeypatch.setattr("openrouter.OpenRouter", _Client)
    _install_transport(monkeypatch, lambda _request: httpx.Response(200), [])
    tune = LlmTune(api_key="sk", model="org/model")

    async def run() -> None:
        async with open_chat_backend(tune) as _backend:
            await asyncio.sleep(0)
            assert asked == ["org/model"]  # the lookup has started...
            assert not looked_up.is_set()  # ...and the session is open before it ends
        # Closing cancelled the lookup still waiting: nothing is left running.

    asyncio.run(asyncio.wait_for(run(), 5))


def test_a_reply_cancelled_while_the_check_runs_ends_and_leaves_the_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _quick_backend(monkeypatch)

    async def run() -> None:
        checked = asyncio.Event()

        async def check() -> None:
            await checked.wait()

        backend.check_model(check())
        cancel = asyncio.Event()
        reading = asyncio.create_task(
            _collect(backend.stream([{"role": "user", "content": "hi"}], cancel=cancel))
        )
        await asyncio.sleep(0.05)
        cancel.set()  # the user quits while the slow lookup is still out
        assert await asyncio.wait_for(reading, 1) == []  # the reply ends at once
        checked.set()
        assert await _read(backend) == ["ok"]  # the check finished for the next reply
        await backend.aclose()

    asyncio.run(asyncio.wait_for(run(), 5))


async def _collect(tokens: AsyncIterator[str]) -> list[str]:
    return [token async for token in tokens]
