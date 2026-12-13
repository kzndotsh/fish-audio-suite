from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from fish_audio_suite_voice.tts.played_text import (
    heard_written,
    spoken_prefix,
    unspoken_text,
    whole_sentences,
)

SENT = "[curious] Oh, really? [surprised] I'd love to help you with that. [whispering] Tell me more about it."


@pytest.mark.parametrize(
    ("heard", "rest"),
    [
        ("", SENT),
        (
            "Oh, really?",
            "[surprised] I'd love to help you with that. [whispering] Tell me more about it.",
        ),
        (
            "Oh, really? I'd love to help",
            "[surprised] you with that. [whispering] Tell me more about it.",
        ),
        ("Oh, really? I'd love to help you with that.", "[whispering] Tell me more about it."),
    ],
)
def test_returns_the_rest_led_by_the_cue_in_force(heard: str, rest: str) -> None:
    assert unspoken_text(SENT, heard) == rest


@pytest.mark.parametrize(
    "heard",
    ["wrong words entirely", SENT, "Oh, really? I'd love to help you with that. Tell me more"],
)
def test_gives_nothing_back_when_heard_does_not_fit_or_little_is_left(heard: str) -> None:
    assert unspoken_text(SENT, heard) == ""


def test_works_without_spaces_between_words() -> None:
    assert (
        unspoken_text("你好。我们今天见面吧。很高兴认识你。", "你好。我们")
        == "今天见面吧。很高兴认识你。"
    )


@given(st.text(max_size=80), st.integers(min_value=0, max_value=80))
def test_the_rest_is_always_a_suffix_of_the_reply(text: str, cut: int) -> None:
    rest = unspoken_text(text, text[:cut])
    assert rest == "" or text.endswith(rest) or rest.startswith("[")


def test_a_paired_tag_is_not_heard_and_is_not_spoken_again() -> None:
    # s3-pro reads paired tags. Counted as letters, they made the heard words fail to match,
    # so an interrupted reply was not resumed, and "<emphasis>" could reach the history.
    sent = "[calm] It is <emphasis>late</emphasis>, so we should head home now before the rain."
    heard = spoken_prefix(
        sent,
        bytes_played=16_000 * 2,  # one second at 16 kHz
        sample_rate=16_000,
        audio_format="pcm",
        got_audio=True,
        cancelled=True,
    )
    assert heard == "It is late, so"
    assert (
        unspoken_text(sent, "It is late,") == "[calm] so we should head home now before the rain."
    )
    assert heard_written(sent, heard) == "[calm] It is <emphasis>late</emphasis>, so"


@pytest.mark.parametrize(
    ("heard", "whole"),
    [
        ("Hello there. How was", "Hello there."),
        ("Hello there.", "Hello there."),
        ("Is it? Yes! And", "Is it? Yes!"),
        ("It costs 3.5 dollars", ""),
        ("你好。我们", "你好。"),
        ("", ""),
    ],
)
def test_whole_sentences_cuts_back_to_the_last_finished_sentence(heard: str, whole: str) -> None:
    assert whole_sentences(heard) == whole


def test_a_short_rest_is_kept_when_asked() -> None:
    assert unspoken_text("Hello there. Yes.", "Hello there.") == ""
    assert unspoken_text("Hello there. Yes.", "Hello there.", min_chars=1) == "Yes."
