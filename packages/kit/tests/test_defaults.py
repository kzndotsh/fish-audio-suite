from __future__ import annotations

import re

import pytest

from fish_audio_suite_kit import (
    DEFAULT_SYSTEM_PROMPT,
    DIRECTED_SYSTEM_PROMPT,
    chunk_length_hi,
    clamp_number,
    cut_at_control,
    default_system_prompt,
    env_base,
    env_bool,
    env_float,
    env_int,
    env_text,
    env_token,
    is_header_safe,
    is_insecure_fish_base,
    known_latency,
    known_mp3_bitrate,
    known_opus_bitrate,
    normalize_tts_model,
    official_cue,
    parse_flag,
    parse_number,
)
from fish_audio_suite_kit.tts.cues import FISH_BREAKS, FISH_EMOTIONS, FISH_SOUNDS
from fish_audio_suite_kit.types.catalog import PAIRED_TAGS


def test_bitrate_snaps_to_documented_values() -> None:
    assert known_mp3_bitrate(64) == 64
    assert known_mp3_bitrate(96) == 128
    assert known_mp3_bitrate(192) == 192
    assert known_opus_bitrate(24000) == 24000
    assert known_opus_bitrate(1) == -1000


def test_clamp_number_keeps_fish_ranges() -> None:
    assert clamp_number(900, 100, chunk_length_hi("https://api.fish.audio"), 200, int) == 300
    assert clamp_number(800, 100, chunk_length_hi("http://127.0.0.1:8080"), 200, int) == 800
    assert clamp_number("nope", 0.5, 2.0, 1.05, float) == 1.05
    assert clamp_number(float("nan"), 0.5, 2.0, 1.05, float) == 1.05
    assert clamp_number(float("inf"), 0.5, 2.0, 1.05, float) == 1.05
    assert clamp_number(float("inf"), 100, 300, 200, int) == 200
    assert clamp_number(9, 0.5, 2.0, 1.05, float) == 2.0
    assert clamp_number(True, 0.0, 1.0, 0.7, float) == 0.7
    assert parse_number("16000.0", 44100, int) == 16000
    assert parse_number("16,000", 44100, int) == 44100
    assert parse_number("16,5", 44100, int) == 44100
    assert parse_number(True, 0.0, float) == 0.0
    assert parse_number(False, 3, int) == 3


def test_int_rejects_a_fractional_float_like_a_fractional_string() -> None:
    assert parse_number("42.5", 7, int) == 7
    assert parse_number(42.5, 7, int) == 7
    assert parse_number(42.0, 7, int) == 42
    assert parse_number(float("inf"), 7, int) == 7
    assert parse_number(float("nan"), 7, int) == 7
    assert clamp_number(150.5, 100, 300, 200, int) == 200


def test_known_model_and_latency() -> None:
    assert normalize_tts_model(" S2.1-PRO ") == "s2.1-pro"
    assert normalize_tts_model("MyModel") == "MyModel"
    assert normalize_tts_model("custom\r\nX-Injected: 1") == "s3-pro"
    assert normalize_tts_model("MyModel\ud800") == "s3-pro"
    assert known_latency(" Normal ", "balanced") == "normal"
    assert known_latency("turbo", "balanced") == "balanced"


def test_env_number_keeps_default_when_blank_or_junk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FISH_TEST_NUM", "12")
    assert env_int("FISH_TEST_NUM", 3) == 12
    assert env_float("FISH_TEST_NUM", 0.5) == 12.0
    monkeypatch.setenv("FISH_TEST_NUM", "1.5")
    assert env_float("FISH_TEST_NUM", 0.5) == 1.5
    assert env_int("FISH_TEST_NUM", 3) == 3
    monkeypatch.setenv("FISH_TEST_NUM", "nope")
    assert env_int("FISH_TEST_NUM", 3) == 3
    assert env_float("FISH_TEST_NUM", 0.5) == 0.5
    monkeypatch.setenv("FISH_TEST_NUM", "nan")
    assert env_float("FISH_TEST_NUM", 0.5) == 0.5
    monkeypatch.setenv("FISH_TEST_NUM", "inf")
    assert env_float("FISH_TEST_NUM", 0.5) == 0.5
    monkeypatch.setenv("FISH_TEST_NUM", "  ")
    assert env_int("FISH_TEST_NUM", 3) == 3
    assert env_int("FISH_TEST_MISSING", 3) == 3
    monkeypatch.setenv("FISH_TEST_FLAG", " YES ")
    assert env_bool("FISH_TEST_FLAG") is True
    monkeypatch.setenv("FISH_TEST_FLAG", "0")
    assert env_bool("FISH_TEST_FLAG", default=True) is False
    monkeypatch.setenv("FISH_TEST_FLAG", "   ")
    assert env_bool("FISH_TEST_FLAG", default=True) is True
    assert env_bool("FISH_TEST_FLAG_MISSING") is False
    assert env_base("FISH_TEST_BASE_MISSING", "https://api.fish.audio/") == "https://api.fish.audio"
    assert env_text("FISH_TEST_TEXT_MISSING", "plain") == "plain"
    monkeypatch.setenv("FISH_TEST_TEXT", "  kept  ")
    assert env_text("FISH_TEST_TEXT") == "kept"
    monkeypatch.setenv("FISH_TEST_TOKEN", "  ")
    assert env_token("FISH_TEST_TOKEN", "normal") == "normal"
    monkeypatch.setenv("FISH_TEST_TOKEN", " low ")
    assert env_token("FISH_TEST_TOKEN", "normal") == "low"
    monkeypatch.setenv("FISH_TEST_BASE", "https://example.test/v1/")
    assert env_base("FISH_TEST_BASE", "https://api.fish.audio") == "https://example.test/v1"
    monkeypatch.setenv("FISH_TEST_BASE", "")
    assert env_base("FISH_TEST_BASE", "https://api.fish.audio") == "https://api.fish.audio"
    monkeypatch.setenv("FISH_TEST_BASE", "   ")
    assert env_base("FISH_TEST_BASE", "https://api.fish.audio/") == "https://api.fish.audio"
    monkeypatch.setenv("FISH_TEST_BASE", "  https://example.test/v1/  ")
    assert env_base("FISH_TEST_BASE", "https://api.fish.audio") == "https://example.test/v1"
    monkeypatch.setenv("FISH_TEST_BASE", "https://example.test/v1\nbad")
    assert env_base("FISH_TEST_BASE", "https://api.fish.audio") == "https://example.test/v1"
    assert env_bool("FISH_TEST_FLAG_MISSING", default=True) is True


@pytest.mark.parametrize(
    "banned",
    ["decline", "refuse", "adult", "character", "roleplay", "scene"],
)
def test_the_default_prompts_are_neutral(banned: str) -> None:
    assert banned not in DEFAULT_SYSTEM_PROMPT.lower()
    assert banned not in DIRECTED_SYSTEM_PROMPT.lower()


def test_a_directed_model_gets_the_directed_prompt_and_an_s_model_the_listed_one() -> None:
    assert default_system_prompt("drama-3") == DIRECTED_SYSTEM_PROMPT
    assert default_system_prompt(" DRAMA-3 ") == DIRECTED_SYSTEM_PROMPT
    assert default_system_prompt("s2.1-pro") == DEFAULT_SYSTEM_PROMPT
    assert default_system_prompt("a-model-fish-added-later") == DEFAULT_SYSTEM_PROMPT


def test_the_directed_prompt_offers_its_paired_tags_and_no_fixed_cue_list() -> None:
    for tag in PAIRED_TAGS:
        assert f"<{tag}>" in DIRECTED_SYSTEM_PROMPT
    # Free directions in place of the S models' word list, sounds included.
    assert "[" not in DIRECTED_SYSTEM_PROMPT
    assert not any(f"[{name}]" in DIRECTED_SYSTEM_PROMPT for name in FISH_EMOTIONS)


def test_the_directed_prompt_asks_for_short_directions() -> None:
    # The voice starts only once the first sentence, its direction included, is written.
    rule = next(s for s in DIRECTED_SYSTEM_PROMPT.split(". ") if s.startswith("Write directions"))
    assert "in two to four words" in rule
    assert "a few natural words" not in DIRECTED_SYSTEM_PROMPT


def test_s3_pro_gets_the_listed_cues_and_is_offered_the_paired_tags() -> None:
    prompt = default_system_prompt("s3-pro")
    assert prompt.startswith(DEFAULT_SYSTEM_PROMPT)
    assert all(f"<{tag}>" in prompt for tag in PAIRED_TAGS)
    assert "<whisper>" not in DEFAULT_SYSTEM_PROMPT


def test_both_prompts_share_the_voice_rules() -> None:
    shared = DEFAULT_SYSTEM_PROMPT[: DEFAULT_SYSTEM_PROMPT.index("Square-bracket cues")]
    assert shared
    assert DIRECTED_SYSTEM_PROMPT.startswith(shared)


@pytest.mark.parametrize(
    ("base", "expected"),
    [
        ("https://api.fish.audio", 300),
        ("https://api.fish.audio/v1", 300),
        ("API.FISH.AUDIO", 300),
        ("api.fish.audio:443", 300),
        ("https://eu.api.fish.audio", 300),
        ("http://127.0.0.1:8080", 1000),
        ("http://localhost:8080/proxy/api.fish.audio", 1000),
        ("https://api.fish.audio.evil.example", 1000),
        ("https://notapi.fish.audio.example", 1000),
        ("", 1000),
    ],
)
def test_chunk_length_hi_reads_the_hostname(base: str, expected: int) -> None:
    assert chunk_length_hi(base) == expected


@pytest.mark.parametrize(
    ("base", "expected"),
    [
        ("api.fish.audio/v1//edge", 300),
        ("https://api.fish.audio", 300),
        ("//api.fish.audio", 300),
        ("http://127.0.0.1:8080//x", 1000),
        ("evil.com/api.fish.audio//", 1000),
    ],
)
def test_cloud_is_detected_from_the_host_even_with_a_double_slash_in_the_path(
    base: str, expected: int
) -> None:
    assert chunk_length_hi(base) == expected


@pytest.mark.parametrize(
    ("base", "insecure"),
    [
        ("http://10.0.0.5:8080", True),
        ("http://fish.internal", True),
        ("HTTP://Fish.Example.com/v1", True),
        ("https://api.fish.audio", False),
        ("https://10.0.0.5:8080", False),
        ("http://127.0.0.1:8080", False),
        ("http://127.5.5.5", False),
        ("http://localhost:8080", False),
        ("http://api.localhost", False),
        ("http://[::1]:8080", False),
        ("http://[2001:db8::1]:8080", True),
        ("api.fish.audio", False),
        ("", False),
        ("http://[::1", False),
    ],
)
def test_is_insecure_fish_base(base: str, insecure: bool) -> None:
    assert is_insecure_fish_base(base) is insecure


@pytest.mark.parametrize(
    "value",
    ["\uff11\uff10", "\u0663", "1_000", "0x10", "1 000", "ten", "nan", "inf", "1e", "--5"],
)
def test_env_numbers_ignore_lookalike_and_malformed_values(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("FISH_TEST_NUM", value)
    assert env_int("FISH_TEST_NUM", 7) == 7
    assert env_float("FISH_TEST_NUM", 7.5) == 7.5


@pytest.mark.parametrize(
    ("value", "as_int", "as_float"),
    [
        ("10", 10, 10.0),
        (" 10 ", 10, 10.0),
        ("-3", -3, -3.0),
        ("+4", 4, 4.0),
        ("16000.0", 16000, 16000.0),
        ("1e3", 1000, 1000.0),
        ("2.5", 7, 2.5),
        (".5", 7, 0.5),
    ],
)
def test_env_numbers_still_accept_ordinary_decimals(
    monkeypatch: pytest.MonkeyPatch, value: str, as_int: int, as_float: float
) -> None:
    monkeypatch.setenv("FISH_TEST_NUM", value)
    assert env_int("FISH_TEST_NUM", 7) == as_int
    assert env_float("FISH_TEST_NUM", 7.5) == as_float


def test_the_default_prompt_offers_every_emotion_fish_documents_and_nothing_else() -> None:
    listed = re.search(r"or an action: ([a-z, \[\]]+)\. Pick the word", DEFAULT_SYSTEM_PROMPT)
    assert listed is not None
    # In brackets, as a cue is written: a bare list taught models to drop the brackets.
    moods = re.findall(r"\[([a-z ]+)\]", listed.group(1))
    assert ", ".join(f"[{mood}]" for mood in moods) == listed.group(1)
    assert len(moods) == len(set(moods))
    assert set(moods) == set(FISH_EMOTIONS)
    # Official mode keeps every mood the prompt offers as it is.
    assert all(official_cue(mood) == mood for mood in moods)


def test_every_sound_and_pause_the_default_prompt_names_is_a_fish_cue() -> None:
    listed = re.search(r"Sounds are cues too: ([^.]+)\.", DEFAULT_SYSTEM_PROMPT)
    assert listed is not None
    sounds = re.findall(r"\[([^\]]+)\]", listed.group(1))
    assert sounds
    assert set(sounds) <= FISH_SOUNDS
    assert all(official_cue(sound) == sound for sound in sounds)
    for pause in FISH_BREAKS:
        assert f"[{pause}]" in DEFAULT_SYSTEM_PROMPT
        assert official_cue(pause) == pause


@pytest.mark.parametrize(
    ("word", "lenient", "strict"),
    [
        ("1", True, True),
        (" TRUE ", True, True),
        ("yes", True, None),
        ("on", True, None),
        ("0", False, False),
        ("False", False, False),
        ("no", False, None),
        ("off", False, None),
        ("", None, None),
        ("maybe", None, None),
    ],
)
def test_parse_flag_reads_on_and_off_words(
    word: str, lenient: bool | None, strict: bool | None
) -> None:
    assert parse_flag(word) is lenient
    assert parse_flag(word, strict=True) is strict


def test_cut_at_control_keeps_one_line() -> None:
    assert cut_at_control("plain") == "plain"
    assert cut_at_control(" a\nb") == " a"
    assert cut_at_control("a\tb") == "a"
    assert cut_at_control("\nb") == ""
    assert cut_at_control("caf\u00e9 ok") == "caf\u00e9 ok"


def test_is_header_safe_accepts_printable_ascii_only() -> None:
    assert is_header_safe("Bearer abc")
    assert is_header_safe("")
    assert not is_header_safe("a\nb")
    assert not is_header_safe("caf\u00e9")
    assert not is_header_safe("\x7f")
    assert is_header_safe("s2-pro", token=True)
    assert not is_header_safe("s2 pro", token=True)
    assert not is_header_safe("", token=True)
