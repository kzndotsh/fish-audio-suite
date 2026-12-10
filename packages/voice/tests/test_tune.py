"""The tunes: ``SttTune`` read from the environment, and every tune checked when built in code."""

from __future__ import annotations

from collections.abc import Callable
from operator import attrgetter

import pytest

from fish_audio_suite_voice.asr.backends import RECOGNISERS
from fish_audio_suite_voice.config.tune import (
    IMPULSE_START_EXTRA,
    STREAMING_STT_PROVIDERS,
    STT_PROVIDERS,
    AecTune,
    ListenTune,
    SttTune,
    TurnTune,
)
from fish_audio_suite_voice.llm.tune import LlmTune
from fish_audio_suite_voice.tts.tune import TtsTune

_KEYS = (
    "FISH_VOICE_STT",
    "FISH_VOICE_STT_SAVE_DIR",
    "FISH_VOICE_EAGER_EOT_THRESHOLD",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _KEYS:
        monkeypatch.delenv(key, raising=False)


def test_the_defaults_stream_the_speech(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("FISH_VOICE_STT", "FISH_VOICE_EAGER_EOT_THRESHOLD", "FISH_VOICE_EAGER_TTS"):
        monkeypatch.delenv(name, raising=False)
    tune = SttTune.from_env()
    assert tune == SttTune()
    assert tune.provider == "fish-realtime"
    assert tune.eager_eot_threshold == 0.5
    assert tune.eager_tts
    assert set(STREAMING_STT_PROVIDERS) == set(STT_PROVIDERS) - {"fish"}


def test_fish_realtime_is_chosen_by_name_and_needs_no_key_of_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FISH_VOICE_STT", " Fish-Realtime ")
    monkeypatch.setenv("FISH_VOICE_STT_SAVE_DIR", " tmp/stt ")
    tune = SttTune.from_env()
    assert tune.provider == "fish-realtime"
    assert tune.save_dir == "tmp/stt"


@pytest.mark.parametrize(
    ("name", "value", "field", "fallback"),
    [
        ("FISH_VOICE_STT", "whisper", "provider", "fish-realtime"),
        ("FISH_VOICE_EAGER_EOT_THRESHOLD", "1.4", "eager_eot_threshold", 0.5),
        ("FISH_VOICE_EAGER_EOT_THRESHOLD", "soon", "eager_eot_threshold", 0.5),
    ],
)
def test_an_unusable_value_is_ignored_with_a_warning_and_the_default_is_used(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *,
    name: str,
    value: str,
    field: str,
    fallback: object,
) -> None:
    monkeypatch.setenv(name, value)
    assert attrgetter(field)(SttTune.from_env()) == fallback
    assert name in capsys.readouterr().err  # the user is told which setting was ignored


def test_a_blank_provider_means_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FISH_VOICE_STT", "   ")
    assert SttTune.from_env().provider == "fish-realtime"


def test_the_early_end_of_turn_is_on_by_default_and_is_kept_within_its_range(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("FISH_VOICE_STT", "fish-realtime")
    monkeypatch.delenv("FISH_VOICE_EAGER_EOT_THRESHOLD", raising=False)
    assert SttTune.from_env().eager_eot_threshold == 0.5
    monkeypatch.setenv("FISH_VOICE_EAGER_EOT_THRESHOLD", "0")
    assert not SttTune.from_env().eager
    monkeypatch.setenv("FISH_VOICE_EAGER_EOT_THRESHOLD", "0.85")
    tune = SttTune.from_env()
    assert tune.eager_eot_threshold == 0.85
    assert tune.eager
    assert capsys.readouterr().err == ""
    monkeypatch.setenv("FISH_VOICE_EAGER_EOT_THRESHOLD", "0.1")  # below the range
    assert SttTune.from_env().eager_eot_threshold == 0.3
    assert "FISH_VOICE_EAGER_EOT_THRESHOLD" in capsys.readouterr().err


def test_every_streaming_provider_setting_names_a_registered_recogniser() -> None:
    assert tuple(RECOGNISERS) == STREAMING_STT_PROVIDERS
    for name, spec in RECOGNISERS.items():
        assert spec.name == name


@pytest.mark.parametrize(
    ("build", "field"),
    [
        (lambda: ListenTune(vad_aggressiveness=4), "vad_aggressiveness"),
        (lambda: ListenTune(min_voiced_frames=0), "min_voiced_frames"),
        (lambda: ListenTune(min_speech_rms=0.0), "min_speech_rms"),
        (lambda: TurnTune(max_extensions=3), "max_extensions"),
        (lambda: AecTune(wet=1.5), "wet"),
        (lambda: AecTune(noise_suppression_db=7), "noise_suppression_db"),
        (lambda: SttTune(eager_eot_threshold=0.1), "eager_eot_threshold"),
        (lambda: SttTune(provider="fish-realtime", eager_eot_threshold=0.95), "0.3 to 0.9"),
        (lambda: LlmTune(temperature=2.5), "temperature"),
        (lambda: LlmTune(provider_sort="fastest"), "provider_sort"),
        (lambda: TtsTune(fade_ms=60.0), "fade_ms"),
    ],
)
def test_a_tune_built_in_code_refuses_what_its_environment_would(
    build: Callable[[], object], field: str
) -> None:
    with pytest.raises(ValueError, match=field):
        build()


def test_a_short_pre_roll_is_lengthened_to_hold_a_loud_start_as_from_env_does() -> None:
    assert (
        ListenTune(start_speech_frames=4, pre_pad_frames=0).pre_pad_frames
        == 4 + IMPULSE_START_EXTRA
    )
    assert ListenTune(pre_pad_frames=40).pre_pad_frames == 40
