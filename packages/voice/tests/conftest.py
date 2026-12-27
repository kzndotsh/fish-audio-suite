from __future__ import annotations

from collections.abc import Iterator

import pytest

from fish_audio_suite_voice.logutil import debug as voice_debug
from fish_audio_suite_voice.logutil import format as log_format
from fish_audio_suite_voice.tts import speaker


def _no_display() -> None:
    return None


def _reset() -> None:
    voice_debug.reset_debug_level()  # so ``warn`` writes to stderr again
    # A display a test left open: take the hook over, then let it go back to nothing.
    voice_debug.on_terminal_line(_no_display)()
    log_format.stop_turn_clock()
    speaker._warn_coerced.cache_clear()
    speaker._warn_no_low_latency.cache_clear()
    speaker._warn_no_prosody.cache_clear()


@pytest.fixture(autouse=True)
def _reset_voice_globals() -> Iterator[None]:
    """Clear the few process-wide switches so test order cannot matter.

    Duplex cancel state lives on ``DuplexSession`` and the echo tap on
    ``EchoCanceller``, so only logging state and the warn-once caches are global.
    """
    _reset()
    yield
    _reset()


@pytest.fixture(autouse=True)
def _chats_saved_under_the_test_temp(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """A session started from ``load_config`` saves its chat, so never into the real home."""
    monkeypatch.setenv("FISH_VOICE_CHAT_DIR", str(tmp_path_factory.getbasetemp() / "chats"))


@pytest.fixture
def allow_tts_warm() -> None:
    """Ask for this to keep ``FishSpeaker.warm`` real; the test fakes Fish's socket itself."""


@pytest.fixture(autouse=True)
def _no_fish_socket_warm_up(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """``FishSpeaker.warm`` opens a real socket to Fish in the background, so it does nothing.

    A test of the warm-up asks for ``allow_tts_warm`` and fakes the socket.
    """
    if "allow_tts_warm" not in request.fixturenames:
        monkeypatch.setattr(speaker.FishSpeaker, "warm", lambda _self: None)
