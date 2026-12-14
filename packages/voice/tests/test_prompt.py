from __future__ import annotations

import re

import pytest

from fish_audio_suite_kit import FISH_BREAKS, FISH_EMOTIONS, PAIRED_TAGS, CueStyle
from fish_audio_suite_voice.llm.prompt import (
    DEFAULT_SYSTEM_PROMPT,
    DIRECTED_SYSTEM_PROMPT,
    default_system_prompt,
)

_OFFICIAL = CueStyle("official")


def _official_keeps(cue: str) -> bool:
    """Whether official mode sends ``[cue]`` as written, so it is a Fish cue and not remapped."""
    return _OFFICIAL.shape(f"[{cue}] hello there.") == f"[{cue}] hello there."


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


def test_the_directed_prompt_asks_for_pauses_as_directions_and_never_a_break_tag() -> None:
    # Drama 3 takes a pause as a free direction where it falls; <break> is scrubbed as HTML.
    rule = next(s for s in DIRECTED_SYSTEM_PROMPT.split(". ") if s.startswith("A pause"))
    assert "short pause or long pause" in rule
    # A pause goes only where a person would stop: "use them often" stamped one after every first sentence.
    assert "many replies need none" in DIRECTED_SYSTEM_PROMPT
    assert "use them often" not in DIRECTED_SYSTEM_PROMPT
    assert any(s.startswith("A short pause is") for s in DIRECTED_SYSTEM_PROMPT.split(". "))
    assert any(s.startswith("A long pause is") for s in DIRECTED_SYSTEM_PROMPT.split(". "))
    never = next(s for s in DIRECTED_SYSTEM_PROMPT.split(". ") if "<break>" in s)
    assert never.startswith("Never write <break>")


def test_the_directed_prompt_says_any_sound_is_a_direction() -> None:
    # A model once told the user there was no moan tag; drama-3 takes any sound as a direction.
    assert "There is no fixed list of tags" in DIRECTED_SYSTEM_PROMPT
    assert "Never tell the user a sound or tag does not exist" in DIRECTED_SYSTEM_PROMPT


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


def test_the_default_prompt_offers_every_emotion_fish_documents_and_nothing_else() -> None:
    listed = re.search(r"or an action: ([a-z, \[\]]+)\. Pick the word", DEFAULT_SYSTEM_PROMPT)
    assert listed is not None
    # In brackets, as a cue is written: a bare list taught models to drop the brackets.
    moods = re.findall(r"\[([a-z ]+)\]", listed.group(1))
    assert ", ".join(f"[{mood}]" for mood in moods) == listed.group(1)
    assert len(moods) == len(set(moods))
    assert set(moods) == set(FISH_EMOTIONS)
    # Official mode keeps every mood the prompt offers as it is.
    assert all(_official_keeps(mood) for mood in moods)


def test_every_sound_and_pause_the_default_prompt_names_is_a_fish_cue() -> None:
    listed = re.search(r"Sounds are cues too: ([^.]+)\.", DEFAULT_SYSTEM_PROMPT)
    assert listed is not None
    sounds = re.findall(r"\[([^\]]+)\]", listed.group(1))
    assert sounds
    assert all(_official_keeps(sound) for sound in sounds)
    for pause in FISH_BREAKS:
        assert f"[{pause}]" in DEFAULT_SYSTEM_PROMPT
        assert _official_keeps(pause)


@pytest.mark.parametrize("model", ["s3-pro", "drama-3", "s2.1-pro"])
def test_every_prompt_asks_for_spoken_texture(model: str) -> None:
    prompt = default_system_prompt(model)
    for kind in ("A filler such as um", "A false start", "self-correction", "A word repeated"):
        assert kind in prompt
    assert "Most replies have one or two of these" in prompt
    assert "keep numbers, names and steps the user must follow clean" in prompt
    assert "at most once in a reply" not in prompt
    examples = prompt.split("Replies that sound right: ", 1)[1].split(" Match ", 1)[0]
    assert examples.count(".' '") + examples.count("?' '") == 2
    # An example that stumbles over a number would teach the model to garble one.
    assert not any(ch.isdigit() for ch in examples)
    assert not re.search(
        r"\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b", examples
    )


def test_the_directed_prompt_forbids_a_default_opening_direction() -> None:
    # DeepSeek flash opened ten replies in a row with the same direction.
    assert "never from a default mood" in DIRECTED_SYSTEM_PROMPT
    # Naming the habit risks priming it.
    assert "thoughtful" not in DIRECTED_SYSTEM_PROMPT


def test_the_directed_prompt_asks_for_a_shift_partway_through() -> None:
    # Live replies carried one direction at the start and none after.
    assert "shifts at least once partway through" in DIRECTED_SYSTEM_PROMPT


def test_the_listed_prompt_asks_for_a_cue_on_every_sentence_not_just_the_first() -> None:
    # Live s3-pro replies carried one cue at the start and none after.
    assert "not one at the start and none after" in DEFAULT_SYSTEM_PROMPT
