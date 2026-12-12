"""Fakes and helpers for the daemon tests: an engine with no audio, and a daemon on a real socket."""

from __future__ import annotations

import contextlib
import http.client
import json
import queue
import threading
import time
from collections.abc import Callable, Generator, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from fish_audio_suite_daemon import Daemon, DaemonClient
from fish_audio_suite_voice import CallHandle, SpeakResult, Utterance
from fish_audio_suite_voice.session.events import Event, Listening, Speaking


def eventually(check: Callable[[], Any], timeout: float = 3.0) -> Any:
    """Poll until ``check()`` is truthy and return it, or fail after ``timeout`` seconds."""
    deadline = time.monotonic() + timeout
    while True:
        value = check()
        if value:
            return value
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {check}")
        time.sleep(0.005)


def said(text: str, duration_s: float = 1.5) -> Utterance:
    return Utterance(text, duration_s=duration_s, asr_ms=10.0)


@dataclass
class FakeEngine:
    """Scripted stand-in for ``VoiceEngine``: ``listen`` pops ``heard``, ``speak`` pops ``spoken``."""

    voice_id: str = "voice-1"
    heard: queue.Queue[Utterance | Exception | None] = field(default_factory=queue.Queue)
    spoken: queue.Queue[SpeakResult | Exception] = field(default_factory=queue.Queue)
    listen_calls: list[float | None] = field(default_factory=list)
    speak_calls: list[str] = field(default_factory=list)
    stream_pieces: list[list[str]] = field(default_factory=list)
    played: list[tuple[int, int]] = field(default_factory=list)
    play_error: Exception | None = None
    stops: int = 0
    handle_stops: list[CallHandle] = field(default_factory=list)
    handles_seen: list[tuple[str, CallHandle | None]] = field(default_factory=list)
    then_listen_calls: list[bool] = field(default_factory=list)
    closed: bool = False
    hold_speech: threading.Event | None = None
    _state: Literal["idle", "listening", "speaking"] = "idle"
    _callbacks: list[Callable[[Event], None]] = field(default_factory=list)
    _active: dict[threading.Event, CallHandle | None] = field(default_factory=dict)
    _stopped: set[CallHandle] = field(default_factory=set)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _busy: threading.Lock = field(default_factory=threading.Lock)

    @property
    def state(self) -> Literal["idle", "listening", "speaking"]:
        return self._state

    def set_voice(self, voice_id: str) -> None:
        if not voice_id.strip():
            raise ValueError("voice_id must not be blank")
        self.voice_id = voice_id.strip()

    def subscribe(self, callback: Callable[[Event], None]) -> Callable[[], None]:
        self._callbacks.append(callback)
        return lambda: self._callbacks.remove(callback) if callback in self._callbacks else None

    def emit(self, event: Event) -> None:
        for callback in list(self._callbacks):
            callback(event)

    def _begin(self, handle: CallHandle | None = None) -> threading.Event:
        call = threading.Event()
        with self._lock:
            self._active[call] = handle
            if handle is not None and handle in self._stopped:
                call.set()
        return call

    def _end(self, call: threading.Event) -> None:
        with self._lock:
            self._active.pop(call, None)

    def stop(self, *, call: CallHandle | None = None) -> None:
        with self._lock:
            if call is None:
                self.stops += 1
                calls = list(self._active)
            else:
                self.handle_stops.append(call)
                self._stopped.add(call)
                calls = [e for e, h in self._active.items() if h is call]
        for ended in calls:
            ended.set()

    def close(self) -> None:
        self.closed = True
        self.stop()

    def _take_turn(self, call: threading.Event) -> bool:
        """Wait for the engine as the real one does: a call stopped while waiting gives up."""
        while not self._busy.acquire(timeout=0.005):
            if call.is_set():
                self._end(call)
                return False
        return True

    @contextlib.contextmanager
    def _release_on_exit(self) -> Generator[None]:
        try:
            yield
        finally:
            self._busy.release()

    def _check_open(self) -> None:
        if self.closed:  # as VoiceEngine does
            raise RuntimeError("the engine is closed")

    def listen(
        self, timeout_s: float | None = None, *, call: CallHandle | None = None
    ) -> Utterance | None:
        self._check_open()
        self.handles_seen.append(("listen", call))
        cancel = self._begin(call)
        if not self._take_turn(cancel):
            return None
        with self._release_on_exit():
            self.listen_calls.append(timeout_s)
            self._state = "listening"
            self.emit(Listening())
            try:
                deadline = None if timeout_s is None else time.monotonic() + timeout_s
                while not cancel.is_set():
                    try:
                        item = self.heard.get(timeout=0.01)
                    except queue.Empty:
                        if deadline is not None and time.monotonic() >= deadline:
                            return None
                        continue
                    if isinstance(item, Exception):
                        raise item
                    return item
                return None
            finally:
                self._state = "idle"
                self._end(cancel)

    def play(
        self, pcm: bytes, *, sample_rate: int, wait_s: float = 1.5, call: CallHandle | None = None
    ) -> bool:
        del wait_s, call
        self._check_open()
        if self.play_error is not None:
            raise self.play_error
        with self._busy:
            self._state = "speaking"
            self.emit(Speaking())
            self.played.append((len(pcm), sample_rate))
            self._state = "idle"
        return True

    def speak(
        self,
        text: str | Iterable[str],
        *,
        barge_in: bool = True,
        call: CallHandle | None = None,
        then_listen: bool = False,
    ) -> SpeakResult:
        del barge_in
        self._check_open()
        self.handles_seen.append(("speak", call))
        self.then_listen_calls.append(then_listen)
        cancel = self._begin(call)
        if not self._take_turn(cancel):
            return SpeakResult(completed=False, heard="", interrupted_by="stop")
        with self._release_on_exit():
            self._state = "speaking"
            self.emit(Speaking())
            try:
                if not isinstance(text, str):
                    text = self._read_stream(text, cancel)
                self.speak_calls.append(text)
                if self.hold_speech is not None:
                    while not (cancel.is_set() or self.hold_speech.is_set()):
                        time.sleep(0.005)
                if cancel.is_set():
                    return SpeakResult(completed=False, heard="", interrupted_by="stop")
                try:
                    item = self.spoken.get_nowait()
                except queue.Empty:
                    return SpeakResult(completed=True, heard=text)
                if isinstance(item, Exception):
                    raise item
                return item
            finally:
                self._state = "idle"
                self._end(cancel)

    def _read_stream(self, pieces: Iterable[str], call: threading.Event) -> str:
        """Read a stream of pieces as the engine does, on another thread, until it ends or a stop."""
        got: list[str] = []
        failed: list[BaseException] = []
        done = threading.Event()

        def drain() -> None:
            try:
                got.extend(pieces)
            except Exception as e:  # noqa: BLE001 - handed to the caller, as the engine does
                failed.append(e)
            finally:
                done.set()

        threading.Thread(target=drain, daemon=True).start()
        while not (done.is_set() or call.is_set()):
            time.sleep(0.002)
        if failed:
            raise failed[0]
        self.stream_pieces.append(list(got))
        return "".join(got)


@dataclass
class Running:
    """A daemon serving on a real loopback socket."""

    daemon: Daemon
    engine: FakeEngine
    client: DaemonClient
    directory: Path
    thread: threading.Thread

    @property
    def port(self) -> int:
        return self.daemon.state.port

    @property
    def token(self) -> str:
        return self.daemon.state.token

    def raw(
        self,
        method: str,
        path: str,
        body: Any = None,
        *,
        headers: dict[str, str] | None = None,
        token: str | None = "",
        host: str | None = None,
    ) -> tuple[int, dict[str, Any], dict[str, str]]:
        """Send a request by hand. ``token=""`` is the right one, None sends none."""
        sent: dict[str, str] = {}
        if token is not None:
            sent["Authorization"] = f"Bearer {token or self.token}"
        sent.update(headers or {})
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            payload = body if isinstance(body, bytes) else json.dumps(body).encode()
            conn.putrequest(method, path, skip_host=host is not None)
            if host is not None:
                conn.putheader("Host", host)
            for name, value in sent.items():
                conn.putheader(name, value)
            if body is not None:
                conn.putheader("Content-Length", str(len(payload)))
            conn.endheaders(payload if body is not None else None)
            response = conn.getresponse()
            data = response.read()
            parsed: dict[str, Any] = json.loads(data) if data else {}
            return response.status, parsed, dict(response.getheaders())
        finally:
            conn.close()

    def post(self, path: str, body: Any = None) -> tuple[int, dict[str, Any]]:
        status, data, _ = self.raw("POST", path, {} if body is None else body)
        return status, data

    def events(self, *, until: str, limit: int = 50) -> list[dict[str, Any]]:
        """Collect events from a new stream up to and including the first of type ``until``."""
        seen: list[dict[str, Any]] = []
        stream = self.client.events(idle_timeout_s=5)
        try:
            for event in stream:
                seen.append(event)
                if event["type"] == until or len(seen) >= limit:
                    break
        finally:
            stream.close()
        return seen
