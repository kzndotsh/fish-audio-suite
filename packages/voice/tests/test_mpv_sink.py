from __future__ import annotations

from typing import Any

import pytest

from fish_audio_suite_voice.tts.playback import MpvSink


def test_start_without_mpv_on_path_fails_with_a_clear_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("fish_audio_suite_voice.tts.playback.shutil.which", lambda _name: None)
    with pytest.raises(FileNotFoundError, match="mpv is not on PATH"):
        MpvSink().start()


def test_start_runs_the_resolved_binary_without_a_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[list[str], dict[str, Any]]] = []

    class Proc:
        stdin = None

        def kill(self) -> None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return 0

    def popen(args: list[str], **kwargs: Any) -> Proc:
        calls.append((args, kwargs))
        return Proc()

    monkeypatch.setattr(
        "fish_audio_suite_voice.tts.playback.shutil.which", lambda _n: "/opt/bin/mpv"
    )
    monkeypatch.setattr("fish_audio_suite_voice.tts.playback.subprocess.Popen", popen)
    sink = MpvSink()
    sink.start()
    args, kwargs = calls[0]
    assert args[0] == "/opt/bin/mpv"
    assert args[-1] == "-"
    assert "shell" not in kwargs
    sink.finish(kill=True)


class _DrainingProc:
    """An mpv that keeps playing its buffer until killed."""

    def __init__(self) -> None:
        self.stdin = None
        self.killed = False
        self.waits = 0

    def kill(self) -> None:
        self.killed = True

    def wait(self, timeout: float | None = None) -> int:
        import subprocess

        self.waits += 1
        if self.killed:
            return -9
        raise subprocess.TimeoutExpired("mpv", timeout or 0)


def test_finish_kills_a_draining_player_once_cancel_is_set() -> None:
    import threading

    cancel = threading.Event()
    proc = _DrainingProc()
    sink = MpvSink(cancel=cancel)
    sink.proc = proc  # type: ignore[assignment]
    original = proc.wait

    def wait(timeout: float | None = None) -> int:
        if proc.waits == 2:
            cancel.set()  # the stop lands while mpv drains
        return original(timeout)

    proc.wait = wait  # type: ignore[method-assign]
    sink.finish(kill=False)
    assert proc.killed
    assert sink.proc is None


def test_finish_without_cancel_lets_mpv_play_out(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = _DrainingProc()
    calls = iter([False, False, True])

    def wait(timeout: float | None = None) -> int:
        import subprocess

        if next(calls):
            return 0
        raise subprocess.TimeoutExpired("mpv", timeout or 0)

    proc.wait = wait  # type: ignore[method-assign]
    sink = MpvSink()
    sink.proc = proc  # type: ignore[assignment]
    sink.finish(kill=False)
    assert not proc.killed


def test_finish_reaps_a_player_that_outlives_the_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = iter([0.0, 1000.0])
    monkeypatch.setattr("fish_audio_suite_voice.tts.playback.time.monotonic", lambda: next(clock))
    proc = _DrainingProc()
    sink = MpvSink()
    sink.proc = proc  # type: ignore[assignment]
    sink.finish(kill=False)
    assert proc.killed


def test_make_sink_hands_the_cancel_event_to_mpv() -> None:
    import threading

    from fish_audio_suite_voice.tts.playback import make_sink

    cancel = threading.Event()
    sink = make_sink("mpv", cancel=cancel)
    assert isinstance(sink, MpvSink)
    assert sink._cancel is cancel  # pyright: ignore[reportPrivateUsage]
