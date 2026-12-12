"""Each voice environment name reaches its setting. A blank system prompt means none."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from operator import attrgetter
from typing import Any, NamedTuple

import pytest

from fish_audio_suite_kit import SuiteDefaults
from fish_audio_suite_voice.config.settings import (
    DEFAULT_HISTORY_TURNS,
    VoiceCliConfig,
    load_config,
    sink_latency,
)
from fish_audio_suite_voice.llm.prompt import default_system_prompt


class EnvCase(NamedTuple):
    name: str
    raw: str
    value: Any
    read: Callable[[VoiceCliConfig], Any]


_CASES: list[EnvCase] = [
    EnvCase("FISH_VOICE_PLAYBACK", "file", "file", attrgetter("playback")),
    EnvCase("FISH_TTS_CUES", " Free ", "free", attrgetter("tts_cues")),
    EnvCase("FISH_VOICE_OUTPUT_LATENCY", " HIGH ", "high", attrgetter("output_latency")),
    EnvCase("FISH_VOICE_HISTORY_TURNS", "7", 7, attrgetter("history_turns")),
    EnvCase("FISH_VOICE_HISTORY_CUE_TURNS", "3", 3, attrgetter("history_cue_turns")),
    EnvCase("FISH_VOICE_SYSTEM_PROMPT", "a prompt", "a prompt", attrgetter("prompt")),
    EnvCase("FISH_VOICE_STREAM_TTS", "0", False, attrgetter("stream_tts")),
    EnvCase("FISH_VOICE_REPEAT_WINDOW", "2.5", 2.5, attrgetter("repeat_window_s")),
    EnvCase("FISH_VOICE_FADE_MS", "6", 6.0, attrgetter("tts.fade_ms")),
    EnvCase("FISH_VOICE_PRE_PAD_FRAMES", "40", 40, attrgetter("listen.pre_pad_frames")),
    EnvCase("FISH_VOICE_MIN_VOICED_FRAMES", "9", 9, attrgetter("listen.min_voiced_frames")),
    EnvCase("FISH_VOICE_BARGE_PLAYING_GAIN", "3.5", 3.5, attrgetter("barge.playing_gain")),
    EnvCase("FISH_VOICE_AEC_BLEED_DELAY", "0.5", 0.5, attrgetter("barge.aec_bleed_delay_s")),
    EnvCase("FISH_TTS_MOOD_LEAD", "1", True, attrgetter("mood_lead")),
    EnvCase("FISH_TTS_DROP_NARRATION", "1", True, attrgetter("drop_narration")),
    EnvCase("FISH_LLM_API_KEY", "sk-new", "sk-new", attrgetter("llm.api_key")),
    EnvCase("FISH_TTS_MODEL", "s1", "s1", attrgetter("tts_model")),
    EnvCase("FISH_SPEED", "1.2", 1.2, attrgetter("tts.speed")),
    EnvCase("FISH_VOICE_NORMALIZE_LOUDNESS", "1", -18.0, attrgetter("tts.loudness_db")),
    EnvCase("FISH_VOICE_HEAR_TONE", "1", True, attrgetter("hear_tone")),
    EnvCase("FISH_VOICE_TURN_CHECK", "1", True, attrgetter("turn.enabled")),
    EnvCase("FISH_VOICE_TURN_SILENCE_FRAMES", "9", 9, attrgetter("turn.silence_frames")),
    EnvCase("FISH_VOICE_TURN_EXTEND_FRAMES", "55", 55, attrgetter("turn.extend_frames")),
    EnvCase("FISH_VOICE_TURN_EXTENSIONS", "2", 2, attrgetter("turn.max_extensions")),
]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for case in _CASES:
        monkeypatch.delenv(case.name, raising=False)


@pytest.mark.parametrize("case", _CASES, ids=[case.name for case in _CASES])
def test_the_env_name_reaches_its_setting(monkeypatch: pytest.MonkeyPatch, case: EnvCase) -> None:
    assert case.read(load_config()) != case.value
    monkeypatch.setenv(case.name, case.raw)
    assert case.read(load_config()) == case.value


def test_a_blank_system_prompt_means_no_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FISH_VOICE_SYSTEM_PROMPT", "")
    assert load_config().prompt == ""


def test_unset_keeps_the_defaults() -> None:
    c = load_config()
    assert c.history_turns == DEFAULT_HISTORY_TURNS
    assert c.history_cue_turns is None  # every reply keeps its cues
    assert c.prompt == default_system_prompt(SuiteDefaults().tts_model)


@pytest.mark.parametrize("raw", ["-1", "two", "1.5"])
def test_an_unusable_cue_turn_count_keeps_every_cue(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], raw: str
) -> None:
    monkeypatch.setenv("FISH_VOICE_HISTORY_CUE_TURNS", raw)
    assert load_config().history_cue_turns is None
    assert "FISH_VOICE_HISTORY_CUE_TURNS" in capsys.readouterr().err


def test_zero_cue_turns_sends_every_reply_without_cues(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FISH_VOICE_HISTORY_CUE_TURNS", "0")
    assert load_config().history_cue_turns == 0


def test_a_negative_cue_turn_count_in_code_is_refused() -> None:
    with pytest.raises(ValueError, match="history_cue_turns"):
        replace(load_config(), history_cue_turns=-1)


def test_an_unknown_output_latency_is_ignored_and_auto_means_low_outside_the_screen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert sink_latency(load_config().output_latency, full_screen=False) == "low"  # auto
    monkeypatch.setenv("FISH_VOICE_OUTPUT_LATENCY", "enormous")
    config = load_config()
    assert config.output_latency == "auto"
    assert sink_latency(config.output_latency, full_screen=False) == "low"


def test_cues_are_official_by_default_and_an_unknown_choice_is_ignored(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert load_config().tts_cues == "official"
    assert load_config().cue_style.mode == "official"
    monkeypatch.setenv("FISH_TTS_CUES", "free")
    assert load_config().cue_style.mode == "free"
    monkeypatch.setenv("FISH_TTS_CUES", "everything")
    assert load_config().tts_cues == "official"
    assert "FISH_TTS_CUES" in capsys.readouterr().err


def test_the_three_human_touches_are_off_by_default() -> None:
    c = load_config()
    assert c.tts.loudness_db is None
    assert c.hear_tone is False
    assert c.turn.enabled is False


def test_the_loudness_target_is_read_only_when_normalising_is_on(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("FISH_VOICE_LOUDNESS_TARGET_DB", "-14")
    assert load_config().tts.loudness_db is None
    monkeypatch.setenv("FISH_VOICE_NORMALIZE_LOUDNESS", "1")
    assert load_config().tts.loudness_db == -14.0
    monkeypatch.setenv("FISH_VOICE_LOUDNESS_TARGET_DB", "3")
    assert load_config().tts.loudness_db == -18.0
    assert "FISH_VOICE_LOUDNESS_TARGET_DB" in capsys.readouterr().err


def test_the_turn_check_keeps_its_cap_to_one_or_two_and_ignores_nonsense(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("FISH_VOICE_TURN_EXTENSIONS", "3")
    monkeypatch.setenv("FISH_VOICE_TURN_SILENCE_FRAMES", "0")
    monkeypatch.setenv("FISH_VOICE_TURN_EXTEND_FRAMES", "long")
    turn = load_config().turn
    assert (turn.max_extensions, turn.silence_frames, turn.extend_frames) == (1, 12, 40)
    err = capsys.readouterr().err
    for name in ("EXTENSIONS", "SILENCE_FRAMES", "EXTEND_FRAMES"):
        assert f"FISH_VOICE_TURN_{name}" in err
