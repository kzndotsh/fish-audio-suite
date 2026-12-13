"""The Fish TTS socket kept open between turns, against a scripted Fish over a Unix socket."""

from __future__ import annotations

import asyncio
import shutil
import socket
import tempfile
import time
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import ormsgpack
import pytest
from fishaudio.exceptions import APIError, WebSocketError
from fishaudio.types import FlushEvent, TextEvent
from websockets.asyncio.client import unix_connect
from websockets.asyncio.server import ServerConnection, unix_serve
from websockets.datastructures import Headers
from websockets.http11 import Request, Response
from wire_helpers import RecordingSink, make_run

from fish_audio_suite_voice.tts.live_socket import (
    FishBusyError,
    FishLink,
    LiveSocket,
    _Conn,  # pyright: ignore[reportPrivateUsage]
    _stop,  # pyright: ignore[reportPrivateUsage]
    socket_key,
    start_request,
)
from fish_audio_suite_voice.tts.speaker import FishSpeaker
from fish_audio_suite_voice.tts.turn import _tts_loop  # pyright: ignore[reportPrivateUsage]
from fish_audio_suite_voice.tts.websocket import TurnSpec

# The fake Fish server listens on a Unix socket, which Windows does not have. Only the tests
# that start it skip there: through _with_fish, or with this mark when they serve it alone.
_HAS_UNIX = hasattr(socket, "AF_UNIX")
_NEEDS_UNIX = pytest.mark.skipif(not _HAS_UNIX, reason="needs a Unix socket")

AUDIO = b"\x01\x02" * 8


def _said(text: str) -> bytes:
    """Return as much 44.1 kHz PCM as ``text`` takes to say at 16 characters a second, and a bit."""
    return b"\x00\x00" * ((len(text) + 2) * 44100 // 16)


@dataclass
class FakeFish:
    """Fish's side of the socket: audio and a finish for each session, unless told otherwise.

    ``fail`` names what the session at that index does instead: ``error`` sends an error
    event, ``finish-error`` a finish with reason error, ``drop`` closes the socket as soon
    as the session starts, ``chatter-drop`` sends a message that is not audio and then
    closes it, and ``echo`` sends audio for each text and never finishes. ``speak-drop-N``
    sends audio as long as each text takes to say and closes the socket with code 1011 after
    the Nth text, ``speak-drop-stop`` does the same at the stop, without a finish, and
    ``speak`` sends that audio and finishes as usual. ``echo-quiet-drop-stop`` echoes as
    ``echo`` does and, at the stop, waits a moment and closes the socket without a finish. ``echo-hang`` echoes and then
    ignores the stop, as a dead connection would.
    """

    fail: dict[int, str] = field(default_factory=dict[int, str])
    refuse: int | None = None
    refused: int = 0
    connections: int = 0
    sessions: list[list[str]] = field(default_factory=list[list[str]])
    headers: list[Headers] = field(default_factory=list[Headers])
    closed: asyncio.Event = field(default_factory=asyncio.Event)

    async def handle(self, ws: ServerConnection) -> None:
        self.connections += 1
        self.headers.append(ws.request.headers if ws.request else Headers())
        try:
            async for frame in ws:
                assert isinstance(frame, bytes)
                message = ormsgpack.unpackb(frame)
                event = message["event"]
                if event == "start":
                    self.sessions.append([])
                    assert message["request"]["reference_id"] == "v"
                    how = self.fail.get(len(self.sessions) - 1)
                    if how in ("drop", "chatter-drop"):
                        if how == "chatter-drop":
                            await ws.send(ormsgpack.packb({"event": "log", "message": "ready"}))
                        await ws.close()
                        return
                elif event == "text":
                    self.sessions[-1].append(message["text"])
                    how = self.fail.get(len(self.sessions) - 1, "")
                    if how in ("echo", "echo-quiet-drop-stop", "echo-hang"):
                        await ws.send(ormsgpack.packb({"event": "audio", "audio": AUDIO}))
                    elif how.startswith("speak"):
                        await ws.send(
                            ormsgpack.packb({"event": "audio", "audio": _said(message["text"])})
                        )
                        if how == f"speak-drop-{len(self.sessions[-1])}":
                            await ws.close(1011, "idle timeout")
                            return
                elif event == "stop" and self.fail.get(len(self.sessions) - 1) == "echo-hang":
                    continue
                elif event == "stop" and self.fail.get(len(self.sessions) - 1) == "speak-drop-stop":
                    await ws.close(1011, "idle timeout")
                    return
                elif event == "stop" and self.fail.get(len(self.sessions) - 1) == (
                    "echo-quiet-drop-stop"
                ):
                    await asyncio.sleep(0.2)
                    await ws.close(1011, "keepalive ping timeout")
                    return
                elif event == "stop":
                    await self._finish(ws, len(self.sessions) - 1)
        finally:
            self.closed.set()

    async def _finish(self, ws: ServerConnection, index: int) -> None:
        how = self.fail.get(index)
        if how == "error":
            await ws.send(ormsgpack.packb({"event": "error", "error": "Reference not found"}))
            return
        if how == "busy":
            busy = {"event": "error", "error": "Concurrency limit exceeded", "max_concurrency": 8}
            await ws.send(ormsgpack.packb(busy))
            return
        await ws.send(ormsgpack.packb({"event": "audio", "audio": AUDIO}))
        reason = "error" if how == "finish-error" else "stop"
        await ws.send(ormsgpack.packb({"event": "finish", "reason": reason}))

    def process_request(self, ws: ServerConnection, request: Request) -> Response | None:
        del request
        if self.refuse is None:
            return None
        self.refused += 1
        response = ws.respond(self.refuse, "busy\n")
        response.headers["Retry-After"] = "4"
        # Repeated, as a load balancer may send them.
        response.headers["Set-Cookie"] = "a=1"
        response.headers["Set-Cookie"] = "b=2"
        return response


@pytest.fixture
def sock_dir() -> Iterator[Path]:
    # A Unix socket path is limited to about 100 characters, which pytest's tmp_path can pass.
    path = Path(tempfile.mkdtemp(prefix="fl"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _spec() -> TurnSpec:
    run, _sink = make_run()
    return replace(run.spec, base_url="http://fish.test")


async def _texts(*pieces: str) -> AsyncIterator[Any]:
    for piece in pieces:
        yield TextEvent(text=piece)
    yield FlushEvent()


async def _turn(socket: LiveSocket, *pieces: str) -> bytes:
    audio = b""
    async for chunk in socket.stream(_texts(*pieces), _spec()):
        audio += chunk
    return audio


async def _with_fish(
    fish: FakeFish, sock_dir: Path, monkeypatch: pytest.MonkeyPatch, scene: Any
) -> Any:
    if not _HAS_UNIX:
        pytest.skip("needs a Unix socket")
    path = str(sock_dir / "fish")

    async def connect_over_unix(url: str, **kwargs: Any) -> Any:
        assert url == "ws://fish.test/v1/tts/live"
        # Fish does not answer pings while it generates: a late pong must not close the socket.
        assert kwargs["ping_timeout"] is None
        kwargs.pop("ssl")
        return await unix_connect(path, uri=url, **kwargs)

    monkeypatch.setattr("fish_audio_suite_voice.tts.live_socket.connect", connect_over_unix)
    async with unix_serve(fish.handle, path, process_request=fish.process_request):
        return await scene()


def test_a_second_turn_uses_the_socket_the_first_kept(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fish = FakeFish()
    link = FishLink()

    async def scene() -> list[bytes]:
        first = await _turn(LiveSocket({"traceparent": "t1"}, link), "Hello ", "there.")
        second = await _turn(LiveSocket({"traceparent": "t2"}, link), "Again.")
        await link.aclose()
        return [first, second]

    assert asyncio.run(_with_fish(fish, sock_dir, monkeypatch, scene)) == [AUDIO, AUDIO]
    assert fish.connections == 1
    assert fish.sessions == [["Hello ", "there."], ["Again."]]
    # The key is a header, never in the address, and the socket keeps its first trace.
    (opened,) = fish.headers
    assert opened["Authorization"] == "Bearer k"
    assert opened["model"] == "s2.1-pro"
    assert opened["traceparent"] == "t1"


def test_without_a_link_the_socket_closes_after_the_turn(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fish = FakeFish()

    async def scene() -> None:
        await _turn(LiveSocket({}), "Hello.")
        await asyncio.wait_for(fish.closed.wait(), 2)
        await _turn(LiveSocket({}), "Again.")

    asyncio.run(_with_fish(fish, sock_dir, monkeypatch, scene))
    assert fish.connections == 2


@pytest.mark.parametrize(
    ("how", "message"),
    [
        ("error", "WebSocket stream failed: Reference not found"),
        ("finish-error", "WebSocket stream ended with error"),
        ("busy", "WebSocket stream failed: Concurrency limit exceeded"),
    ],
)
def test_a_failed_session_raises_as_the_sdk_does_and_is_not_kept(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch, how: str, message: str
) -> None:
    fish = FakeFish(fail={0: how})
    link = FishLink()

    async def scene() -> bytes:
        socket = LiveSocket({}, link)
        with pytest.raises(WebSocketError) as raised:
            await _turn(socket, "Hello.")
        assert str(raised.value) == message
        # Only a refusal that names the account's ceiling is a busy error.
        assert isinstance(raised.value, FishBusyError) == (how == "busy")
        await socket.close()  # what the turn does after a failed attempt
        audio = await _turn(LiveSocket({}, link), "Again.")
        await link.aclose()
        return audio

    assert asyncio.run(_with_fish(fish, sock_dir, monkeypatch, scene)) == AUDIO
    assert fish.connections == 2


def test_a_kept_socket_that_closed_is_replaced_and_the_text_sent_again(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fish = FakeFish(fail={1: "drop"})
    link = FishLink()

    async def scene() -> bytes:
        await _turn(LiveSocket({}, link), "Hello.")
        audio = await _turn(LiveSocket({}, link), "Second ", "turn.")
        await link.aclose()
        return audio

    assert asyncio.run(_with_fish(fish, sock_dir, monkeypatch, scene)) == AUDIO
    assert fish.connections == 2
    assert fish.sessions[-1] == ["Second ", "turn."]


def test_a_kept_socket_that_says_something_then_closes_is_still_replaced(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fish = FakeFish(fail={1: "chatter-drop"})
    link = FishLink()

    async def scene() -> bytes:
        await _turn(LiveSocket({}, link), "Hello.")
        audio = await _turn(LiveSocket({}, link), "Second.")
        await link.aclose()
        return audio

    # Nothing played, so the text goes again on a new socket.
    assert asyncio.run(_with_fish(fish, sock_dir, monkeypatch, scene)) == AUDIO
    assert fish.sessions[-1] == ["Second."]


def test_a_source_that_fails_while_the_caller_holds_audio_is_not_lost(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fish = FakeFish(fail={0: "echo"})
    played = asyncio.Event()

    async def source() -> AsyncIterator[Any]:
        yield TextEvent(text="Hello ")
        await played.wait()
        raise RuntimeError("llm stream broke")

    async def scene() -> None:
        socket = LiveSocket({}, FishLink())
        stream = socket.stream(source(), _spec())
        assert await anext(stream) == AUDIO
        played.set()
        await asyncio.sleep(0.05)  # the caller is busy with the chunk while the source fails
        with pytest.raises(RuntimeError, match="llm stream broke"):
            await asyncio.wait_for(anext(stream), 2)
        await socket.close()

    asyncio.run(_with_fish(fish, sock_dir, monkeypatch, scene))


def test_a_fresh_socket_that_drops_is_not_retried_here(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fish = FakeFish(fail={0: "drop"})

    async def scene() -> None:
        with pytest.raises(WebSocketError, match="disconnected"):
            await _turn(LiveSocket({}, FishLink()), "Hello.")

    asyncio.run(_with_fish(fish, sock_dir, monkeypatch, scene))
    assert fish.connections == 1


def test_a_turn_stopped_mid_session_closes_its_socket(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fish = FakeFish()
    link = FishLink()

    async def scene() -> None:
        socket = LiveSocket({}, link)
        async for _chunk in socket.stream(_texts("Hello."), _spec()):
            break  # a barge-in: the pump stops reading and closes the socket
        await socket.close()
        await asyncio.wait_for(fish.closed.wait(), 2)
        await _turn(LiveSocket({}, link), "Again.")
        await link.aclose()

    asyncio.run(_with_fish(fish, sock_dir, monkeypatch, scene))
    assert fish.connections == 2


def test_a_refused_upgrade_raises_its_status_and_retry_after(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fish = FakeFish(refuse=429)

    async def scene() -> None:
        with pytest.raises(APIError) as raised:
            await _turn(LiveSocket({}, FishLink()), "Hello.")
        assert raised.value.status == 429
        assert raised.value.headers is not None
        assert raised.value.headers.get("Retry-After") == "4"
        assert raised.value.headers.get_list("Set-Cookie") == ["a=1", "b=2"]
        # The body is not shown: it can name internals.
        assert "busy" not in str(raised.value)

    asyncio.run(_with_fish(fish, sock_dir, monkeypatch, scene))


def test_the_text_source_error_goes_up_as_itself(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fish = FakeFish()

    async def broken() -> AsyncIterator[Any]:
        yield TextEvent(text="Hello ")
        raise RuntimeError("llm stream broke")

    async def scene() -> None:
        socket = LiveSocket({}, FishLink())
        with pytest.raises(RuntimeError, match="llm stream broke"):
            async for _chunk in socket.stream(broken(), _spec()):
                pass
        await socket.close()

    asyncio.run(_with_fish(fish, sock_dir, monkeypatch, scene))


def test_the_start_event_is_the_sdks() -> None:
    start = start_request(_spec())
    assert start["event"] == "start"
    request = start["request"]
    assert (request["text"], request["reference_id"], request["format"]) == ("", "v", "pcm")
    assert request["latency"] == "balanced"
    assert request["prosody"]["speed"] == 1.0


@_NEEDS_UNIX
def test_two_replies_from_one_speaker_share_one_socket(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fish = FakeFish()
    path = str(sock_dir / "fish")

    async def connect_over_unix(url: str, **kwargs: Any) -> Any:
        kwargs.pop("ssl")
        return await unix_connect(path, uri=url, **kwargs)

    monkeypatch.setattr("fish_audio_suite_voice.tts.live_socket.connect", connect_over_unix)
    # The server runs on the TTS loop, where every turn of the speaker runs.
    loop = _tts_loop()

    async def serve() -> Any:
        return await unix_serve(fish.handle, path)

    server = asyncio.run_coroutine_threadsafe(serve(), loop).result()
    try:
        tts = FishSpeaker(api_key="k", voice_id="v", base_url="http://fish.test")
        first = tts.speak("Hello there.", RecordingSink())
        second = tts.speak("And again.", RecordingSink())
    finally:
        server.close()
        asyncio.run_coroutine_threadsafe(server.wait_closed(), loop).result()
    assert first.got_audio
    assert second.got_audio
    assert not first.failed
    assert not second.failed
    assert fish.connections == 1
    assert len(fish.sessions) == 2


def test_what_fish_sends_is_logged_without_the_audio(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from loguru import logger

    monkeypatch.setenv("FISH_VOICE_DEBUG", "1")
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(message.record["message"]), level="DEBUG")
    fish = FakeFish(fail={1: "error"})
    link = FishLink()

    async def scene() -> None:
        await _turn(LiveSocket({}, link), "Hello.")
        with pytest.raises(WebSocketError):
            await _turn(LiveSocket({}, link), "Again.")
        await link.aclose()

    try:
        asyncio.run(_with_fish(fish, sock_dir, monkeypatch, scene))
    finally:
        logger.remove(sink)
    assert any(line.startswith("tts.finish reason=stop chunks=") for line in lines)
    assert "fish.ws {'event': 'error', 'error': 'Reference not found'}" in lines


def test_a_warmed_socket_carries_the_first_turn(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fish = FakeFish()
    link = FishLink()

    async def scene() -> tuple[bytes, int]:
        link.warm(_warm_key())
        # Started while the socket is still opening: the turn waits for it, not a new one.
        audio = await _turn(LiveSocket({}, link), "Hello.")
        opened = fish.connections
        link.warm(_warm_key())  # one is idle already, so nothing opens
        await asyncio.sleep(0.05)
        await link.aclose()
        return audio, opened

    assert asyncio.run(_with_fish(fish, sock_dir, monkeypatch, scene)) == (AUDIO, 1)
    assert fish.connections == 1
    assert fish.sessions == [["Hello."]]


def test_a_socket_closed_by_a_barge_in_is_opened_again_before_the_next_turn(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fish = FakeFish()
    link = FishLink()

    async def scene() -> None:
        socket = LiveSocket({}, link)
        await _turn(socket, "Hello.")
        # A barge-in closes the turn's socket: take it and close it, as the turn does.
        conn, reused = await link.take(_warm_key(), {})
        assert reused
        await conn.ws.close()
        link.warm(_warm_key())
        for _ in range(100):
            if fish.connections == 2:
                break
            await asyncio.sleep(0.01)
        await _turn(LiveSocket({}, link), "Again.")
        await link.aclose()

    asyncio.run(_with_fish(fish, sock_dir, monkeypatch, scene))
    assert fish.connections == 2
    assert fish.sessions == [["Hello."], ["Again."]]


def test_a_warm_up_fish_refuses_is_only_logged_and_the_turn_opens_its_own(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fish = FakeFish(refuse=503)
    link = FishLink()

    async def scene() -> bytes:
        link.warm(_warm_key())
        for _ in range(200):
            if fish.refused:
                break
            await asyncio.sleep(0.01)
        assert fish.refused == 1  # the warm-up was refused, and raised nothing
        await asyncio.sleep(0.01)
        fish.refuse = None
        audio = await _turn(LiveSocket({}, link), "Hello.")
        await link.aclose()
        return audio

    assert asyncio.run(_with_fish(fish, sock_dir, monkeypatch, scene)) == AUDIO
    assert fish.sessions == [["Hello."]]


@_NEEDS_UNIX
def test_a_speaker_warms_its_socket_before_the_first_reply(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch, allow_tts_warm: None
) -> None:
    del allow_tts_warm
    fish = FakeFish()
    path = str(sock_dir / "fish")

    async def connect_over_unix(url: str, **kwargs: Any) -> Any:
        kwargs.pop("ssl")
        return await unix_connect(path, uri=url, **kwargs)

    monkeypatch.setattr("fish_audio_suite_voice.tts.live_socket.connect", connect_over_unix)
    loop = _tts_loop()

    async def serve() -> Any:
        return await unix_serve(fish.handle, path)

    server = asyncio.run_coroutine_threadsafe(serve(), loop).result()
    try:
        tts = FishSpeaker(api_key="k", voice_id="v", base_url="http://fish.test")
        tts.warm()
        for _ in range(200):
            if fish.connections:
                break
            time.sleep(0.01)
        assert fish.connections == 1
        assert not fish.sessions  # opened before any reply
        result = tts.speak("Hello there.", RecordingSink())
    finally:
        server.close()
        asyncio.run_coroutine_threadsafe(server.wait_closed(), loop).result()
    assert result.got_audio
    assert fish.connections == 1


def test_a_speaker_without_a_usable_key_warms_nothing(
    monkeypatch: pytest.MonkeyPatch, allow_tts_warm: None
) -> None:
    del allow_tts_warm
    scheduled: list[object] = []
    monkeypatch.setattr("fish_audio_suite_voice.tts.speaker.call_on_tts_loop", scheduled.append)
    FishSpeaker(api_key="  ", voice_id="v").warm()
    FishSpeaker(api_key="bad\nkey", voice_id="v").warm()
    assert scheduled == []
    FishSpeaker(api_key="k", voice_id="v").warm()
    assert len(scheduled) == 1


def test_a_kept_socket_fish_closed_is_replaced_by_a_warm_up(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fish = FakeFish()
    link = FishLink()

    async def scene() -> None:
        await _turn(LiveSocket({}, link), "Hello.")
        # Fish drops the kept socket while it sits idle; the link still holds it.
        conn, reused = await link.take(_warm_key(), {})
        assert reused
        await link.give_back(conn)
        await conn.ws.close()
        link.warm(_warm_key())
        for _ in range(100):
            if fish.connections == 2:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.02)
        await _turn(LiveSocket({}, link), "Again.")
        await link.aclose()

    asyncio.run(_with_fish(fish, sock_dir, monkeypatch, scene))
    # The warm-up replaced the shut socket, and the turn reused the new one.
    assert fish.connections == 2
    assert fish.sessions == [["Hello."], ["Again."]]


def _warm_key() -> Any:
    key = socket_key("http://fish.test", "k", "s2.1-pro")
    assert key is not None
    return key


async def _slow_to_die(started: asyncio.Event, release: asyncio.Event) -> None:
    """A child that takes a moment to wind down after it is cancelled."""
    started.set()
    try:
        await asyncio.sleep(10)
    except asyncio.CancelledError:
        await release.wait()
        raise


async def _caller_cancel_gets_through(closer: Any) -> None:
    caller = asyncio.ensure_future(closer())
    await asyncio.sleep(0.01)
    caller.cancel()
    # A swallowed cancel leaves the caller waiting on the child: fail fast, not at the suite timeout.
    async with asyncio.timeout(2):
        with pytest.raises(asyncio.CancelledError):
            await caller


def test_cancelling_the_caller_of_aclose_is_not_swallowed() -> None:
    async def scene() -> None:
        started, release = asyncio.Event(), asyncio.Event()
        link = FishLink()
        link._warming = asyncio.ensure_future(  # pyright: ignore[reportPrivateUsage]
            _slow_to_die(started, release)
        )
        await started.wait()
        try:
            await _caller_cancel_gets_through(link.aclose)
        finally:
            release.set()

    asyncio.run(scene())


def test_cancelling_the_caller_of_stop_is_not_swallowed() -> None:
    async def scene() -> None:
        started, release = asyncio.Event(), asyncio.Event()
        task = asyncio.ensure_future(_slow_to_die(started, release))
        await started.wait()
        try:
            await _caller_cancel_gets_through(lambda: _stop(task))
        finally:
            release.set()

    asyncio.run(scene())


def test_aclose_still_closes_the_idle_socket_when_its_caller_is_cancelled() -> None:
    class Ws:
        closed = False

        async def close(self) -> None:
            self.closed = True

    async def scene() -> None:
        started, release = asyncio.Event(), asyncio.Event()
        ws = Ws()
        link = FishLink()
        link._idle = _Conn(key=_warm_key(), ws=ws)  # pyright: ignore[reportPrivateUsage, reportArgumentType]
        link._warming = asyncio.ensure_future(  # pyright: ignore[reportPrivateUsage]
            _slow_to_die(started, release)
        )
        await started.wait()
        try:
            await _caller_cancel_gets_through(link.aclose)
        finally:
            release.set()
        assert ws.closed
        assert link._idle is None  # pyright: ignore[reportPrivateUsage]

    asyncio.run(scene())


def _resumed_turn(
    fish: FakeFish, sock_dir: Path, monkeypatch: pytest.MonkeyPatch, *pieces: str
) -> Any:
    async def scene() -> bytes:
        socket = LiveSocket({}, FishLink())
        try:
            return await _turn(socket, *pieces)
        finally:
            await socket.close()

    return asyncio.run(_with_fish(fish, sock_dir, monkeypatch, scene))


def test_a_socket_fish_drops_mid_reply_goes_on_from_the_unheard_sentence(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fish = FakeFish(fail={0: "speak-drop-2"})

    audio = _resumed_turn(
        fish, sock_dir, monkeypatch, "First sentence here. ", "Second one is cut ", "off here."
    )

    assert fish.connections == 2
    # "Second one is cut" played, but its sentence had not finished: it is said again whole.
    assert " ".join("".join(fish.sessions[1]).split()) == "Second one is cut off here."
    assert audio.endswith(AUDIO)  # the new session finished the reply
    err = capsys.readouterr().err
    assert "WebSocket disconnected unexpectedly (close code 1011 'idle timeout', after" in err
    assert "s after the last text" in err
    assert "reconnecting to finish the reply" in err


def test_a_reply_dropped_too_often_gives_up_with_how_it_dropped(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fish = FakeFish(fail={0: "speak-drop-1", 1: "speak-drop-1", 2: "drop"})

    async def gated() -> AsyncIterator[Any]:
        yield TextEvent(text="One whole sentence. ")
        yield TextEvent(text="Two whole sentences here. ")
        await asyncio.Event().wait()  # the rest never comes

    async def scene() -> None:
        socket = LiveSocket({}, FishLink())
        with pytest.raises(
            WebSocketError,
            match=r"disconnected unexpectedly \(close code 1000, after .* kB of audio\)",
        ):
            async for _chunk in socket.stream(gated(), _spec()):
                pass
        await socket.close()

    asyncio.run(_with_fish(fish, sock_dir, monkeypatch, scene))
    assert fish.connections == 3  # the first socket and two resumes


def test_a_drop_after_every_word_was_spoken_is_not_resumed(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fish = FakeFish(fail={0: "speak-drop-stop"})

    with pytest.raises(WebSocketError, match="disconnected"):
        _resumed_turn(fish, sock_dir, monkeypatch, "All of this was heard.")
    assert fish.connections == 1


def test_a_drop_in_an_encoded_format_is_not_resumed(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fish = FakeFish(fail={0: "speak-drop-1"})
    spec = _spec()
    spec = replace(spec, config=spec.config.model_copy(update={"format": "mp3"}))

    async def scene() -> None:
        socket = LiveSocket({}, FishLink())
        with pytest.raises(WebSocketError, match="disconnected"):
            async for _chunk in socket.stream(_texts("Hello there. ", "More."), spec):
                pass
        await socket.close()

    asyncio.run(_with_fish(fish, sock_dir, monkeypatch, scene))
    assert fish.connections == 1  # mp3 cannot be measured, so the cut point is unknown


def test_a_drop_without_a_close_frame_says_so() -> None:
    from websockets.exceptions import ConnectionClosedError

    from fish_audio_suite_voice.tts.live_socket import _Outbox  # pyright: ignore[reportPrivateUsage]

    error = _Outbox().dropped(ConnectionClosedError(None, None))
    assert str(error) == "WebSocket disconnected unexpectedly (no close frame, 0 kB of audio)"


def test_a_short_last_sentence_is_still_said_after_a_drop(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fish = FakeFish(fail={0: "speak-drop-1"})

    _resumed_turn(fish, sock_dir, monkeypatch, "First sentence here. ", "Yes.")

    assert fish.connections == 2
    assert "".join(fish.sessions[1]).strip() == "Yes."


def test_a_reply_without_a_stop_that_was_all_spoken_is_not_resumed(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fish = FakeFish(fail={0: "speak-drop-stop"})

    # No sentence stop to cut back to, but every word was heard: nothing to say again.
    with pytest.raises(WebSocketError, match="disconnected"):
        _resumed_turn(fish, sock_dir, monkeypatch, "yes all of it was heard")
    assert fish.connections == 1


def test_words_a_resume_says_twice_are_not_counted_twice(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fish = FakeFish(fail={0: "speak-drop-2", 1: "speak"})

    async def scene() -> int:
        socket = LiveSocket({}, FishLink())
        await _turn(socket, "First sentence here. ", "Second one is cut ", "off here.")
        await socket.close()
        return socket.repeated_bytes

    repeated = asyncio.run(_with_fish(fish, sock_dir, monkeypatch, scene))
    # About "Second one is cut" was played on the first socket and again on the second.
    assert len(_said("Second one is")) < repeated < len(_said("Second one is cut off"))


def test_a_resume_that_plays_nothing_takes_nothing_off_what_was_heard(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The new socket drops at once: none of the words owed a second time were played.
    fish = FakeFish(fail={0: "speak-drop-2", 1: "drop", 2: "drop"})

    async def scene() -> int:
        socket = LiveSocket({}, FishLink())
        with pytest.raises(WebSocketError, match="disconnected"):
            await _turn(socket, "First sentence here. ", "Second one is cut ", "off here.")
        await socket.close()
        return socket.repeated_bytes

    assert asyncio.run(_with_fish(fish, sock_dir, monkeypatch, scene)) == 0


def test_a_drop_after_fish_voiced_everything_and_went_quiet_is_not_resumed(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The audio is far shorter than the rate estimate expects, so the estimate alone would
    # say the reply was cut and say it again. Fish had voiced it all and gone quiet.
    monkeypatch.setattr("fish_audio_suite_voice.tts.live_socket._ALL_VOICED_S", 0.1)
    fish = FakeFish(fail={0: "echo-quiet-drop-stop"})

    with pytest.raises(WebSocketError, match="disconnected"):
        _resumed_turn(fish, sock_dir, monkeypatch, "First sentence here. ", "Then the last one.")
    assert fish.connections == 1


def test_fish_voiced_all_only_once_its_audio_came_after_the_last_text_and_stopped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fish_audio_suite_voice.tts.live_socket import _Outbox  # pyright: ignore[reportPrivateUsage]

    now = [100.0]
    monkeypatch.setattr("fish_audio_suite_voice.tts.live_socket.time.monotonic", lambda: now[0])
    outbox = _Outbox(last_text=90.0)
    assert not outbox.voiced_all()  # no audio yet
    outbox.last_audio = 89.0
    assert not outbox.voiced_all()  # text came after the last audio
    outbox.last_audio = 97.0
    assert not outbox.voiced_all()  # audio may still be coming
    outbox.last_audio = 94.0
    assert outbox.voiced_all()
    outbox.resume_with("rest")
    assert outbox.last_audio is None


def test_a_socket_this_side_closed_says_so_with_its_code() -> None:
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close

    from fish_audio_suite_voice.tts.live_socket import _Outbox  # pyright: ignore[reportPrivateUsage]

    error = _Outbox().dropped(ConnectionClosedError(None, Close(1011, "keepalive ping timeout")))
    assert str(error) == (
        "WebSocket disconnected unexpectedly (no close frame, closed here with code 1011 "
        "'keepalive ping timeout', 0 kB of audio)"
    )


def test_a_socket_silent_long_after_the_stop_ends_the_turn_instead_of_hanging(
    sock_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A late pong no longer closes the socket, so a dead network is caught by this instead.
    monkeypatch.setattr("fish_audio_suite_voice.tts.live_socket._NO_REPLY_S", 0.2)
    fish = FakeFish(fail={0: "echo-hang", 1: "echo-hang", 2: "echo-hang"})

    with pytest.raises(WebSocketError, match=r"nothing from Fish for 0s after the stop"):
        _resumed_turn(fish, sock_dir, monkeypatch, "Hello there. ", "More.")
    assert fish.connections == 3  # resumed twice, as for any drop, then given up
