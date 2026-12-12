from __future__ import annotations

import pytest
from kit_helpers import assert_linear_time

from fish_audio_suite_kit import (
    CueMode,
    CueStyle,
    MoodCarry,
    split_cues,
    strip_cue_tags,
    trailing_cue_run,
)
from fish_audio_suite_kit.tts.cues import (
    is_paren_cue,
    last_emotion,
    normalize_cues,
    official_cue,
)
from fish_audio_suite_kit.tts.scrub_tts import (
    scrub_tts,
)
from fish_audio_suite_kit.tts.stream_holds import (
    mood_lead_hold_at,
    tts_hold_at,
)
from fish_audio_suite_kit.types.catalog import (
    takes_directions,
)


def test_every_alias_is_a_known_tag_like_the_tag_it_stands_for() -> None:
    # (sob), (groan) and (cry) were aliases but not known tags, so they were left as
    # asides and [groan] and [sob] were kept as words.
    assert normalize_cues("(sob) hi (groan) (cry) (laugh)") == (
        "[sobbing] hi [groaning] [sobbing] [laughing]"
    )
    assert strip_cue_tags("[groan] hi [sob] [laugh]") == "hi"
    assert is_paren_cue("groan")
    for alias in ("groan", "yawn", "sob", "cry", "laugh", "pause", "whisper"):
        assert is_paren_cue(alias), alias
        assert official_cue(alias) is not None, alias


def test_mood_lead_becomes_cue() -> None:
    assert normalize_cues("Excited, hello", lead=True) == "[excited] hello"


def test_official_emotion_lead_only_at_sentence_start() -> None:
    assert normalize_cues("Anxious: wait", lead=True) == "[anxious] wait"
    assert normalize_cues("I am anxious today", lead=True) == "I am anxious today"
    assert (
        normalize_cues("你好。Excited, goodbye now please.", lead=True)
        == "你好。[excited] goodbye now please."
    )
    assert (
        normalize_cues("你好。 Excited, goodbye now please.", lead=True)
        == "你好。 [excited] goodbye now please."
    )
    assert (
        normalize_cues("你好！Sad, the news is bad today friend.", lead=True)
        == "你好！[sad] the news is bad today friend."
    )
    assert (
        normalize_cues("Hello؟ Excited, yes today friend.", lead=True)
        == "Hello؟ [excited] yes today friend."
    )
    assert (
        normalize_cues("Hello؟Excited, yes today friend.", lead=True)
        == "Hello؟Excited, yes today friend."
    )
    assert (
        normalize_cues("今天天气很好。我们打算下午出去走走。", lead=True)
        == "今天天气很好。我们打算下午出去走走。"
    )
    assert (
        normalize_cues("Dr. Happy, the patient arrived today.", lead=True)
        == "Dr. Happy, the patient arrived today."
    )
    assert (
        normalize_cues("1. Excited, the first item is ready today.", lead=True)
        == "1. Excited, the first item is ready today."
    )
    assert (
        normalize_cues("The visit ended. Excited, goodbye now please.", lead=True)
        == "The visit ended. [excited] goodbye now please."
    )


def test_tone_lead_becomes_cue() -> None:
    assert normalize_cues("Shouting, hey", lead=True) == "[shouting] hey"


def test_tts_hold_at_keeps_a_mood_until_the_comma() -> None:
    assert tts_hold_at("Excited,", line_start=True, sentence_start=True, lead=True) == 0
    finished = "Excited, hello"
    assert tts_hold_at(finished, line_start=True, sentence_start=True, lead=True) == len(finished)


def test_mood_lead_holds_only_an_unfinished_word() -> None:
    assert mood_lead_hold_at("Exc", sentence_start=True) == 0
    assert mood_lead_hold_at("  Exc", sentence_start=True) == 2
    assert mood_lead_hold_at("Excited,", sentence_start=True) == 0
    assert mood_lead_hold_at("Excited, hi", sentence_start=True) is None
    assert mood_lead_hold_at("Anxious!", sentence_start=True) == 0
    assert mood_lead_hold_at("Anxious !!", sentence_start=True) == 0
    assert mood_lead_hold_at("Anxious! Hello", sentence_start=True) is None
    assert mood_lead_hold_at("Excited*", sentence_start=True) == 0
    assert mood_lead_hold_at("Example", sentence_start=True) is None
    assert mood_lead_hold_at("Happy birthday", sentence_start=True) is None
    assert mood_lead_hold_at("Happy ", sentence_start=True) == 0
    assert mood_lead_hold_at("Happ ", sentence_start=True) is None
    assert mood_lead_hold_at("* E", sentence_start=True) == 2
    assert mood_lead_hold_at("* Excited, hi", sentence_start=True) is None
    assert mood_lead_hold_at("- [x] Ex", sentence_start=True) == 6
    assert mood_lead_hold_at("### Ex", sentence_start=True) == 4
    assert mood_lead_hold_at("*Sad", sentence_start=True) == 1
    assert mood_lead_hold_at("excited", sentence_start=False) is None
    assert mood_lead_hold_at("Hello\nEx", sentence_start=False) == 6


def test_sound_effect_lead_stays_spoken() -> None:
    assert normalize_cues("Pause, wait", lead=True) == "Pause, wait"


def test_unlisted_lead_stays_spoken() -> None:
    assert normalize_cues("Soft, hello", lead=True) == "Soft, hello"


def test_cue_lowercase() -> None:
    assert normalize_cues("[Excited] Hello.", lead=True) == "[excited] Hello."


def test_laugh_aliases() -> None:
    assert "[laughing]" in normalize_cues("[laugh] ha", lead=True)
    assert "[laughing]" in normalize_cues("[laughs] ha", lead=True)


def test_sigh_and_chuckle_aliases() -> None:
    assert "[sighing]" in normalize_cues("[sigh] ok", lead=True)
    assert "[chuckling]" in normalize_cues("[chuckle] ha", lead=True)


def test_stacked_leading_cues_kept() -> None:
    assert (
        normalize_cues("[sad][whispering] I miss you", lead=True) == "[sad] [whispering] I miss you"
    )
    assert "[whisper in small voice]" in normalize_cues(
        "[whisper in small voice] keep it low", lead=True
    )
    # A doubled bracket is not a cue stack. The inner "[" used to take a space.
    assert (
        normalize_cues("[[page]] and then more words", lead=True) == "[[page]] and then more words"
    )


def test_whisper_aliases() -> None:
    assert "[whispering]" in normalize_cues("[whispers] psst", lead=True)
    assert "[whispering]" in normalize_cues("[whisper] psst", lead=True)
    assert "[whispering]" in normalize_cues("<whisper>psst</whisper>", lead=True)


def test_inline_chuckle_and_cough() -> None:
    out = normalize_cues("I'll call you back [chuckle] in a minute [cough]", lead=True)
    assert "[chuckling]" in out
    assert "[cough]" in out
    assert "[coughing]" not in out


def test_pause_alias_vs_moss_duration() -> None:
    assert "[break]" in normalize_cues("[pause] wait", lead=True)
    stripped = scrub_tts("hello [pause 3.2s] there")
    assert "pause" not in stripped.lower()
    assert "hello" in stripped
    assert "there" in stripped


def test_fullwidth_lead_punctuation_is_a_cue() -> None:
    out = normalize_cues(scrub_tts("Excited， hello there friend."), lead=True)
    assert "[excited]" in out
    assert "Excited" not in out
    followed = normalize_cues(
        scrub_tts("Hello there friend。Excited， hi there friend."), lead=True
    )
    assert "[excited]" in followed
    assert "[anxious]" in normalize_cues("Anxious！ hello there friend.", lead=True)


def test_mood_glued_to_a_stop_is_a_cue() -> None:
    out = normalize_cues(scrub_tts("Done.Excited, hi there friend."), lead=True)
    assert "[excited]" in out
    assert "Excited" not in out
    assert "3.14" in scrub_tts("It is 3.14 exactly today friend.")
    assert "[happy]" not in normalize_cues(scrub_tts("Dr. Happy birthday today friend."), lead=True)
    # "No." ends a sentence, so the mood after it is a lead.
    assert "[excited]" in normalize_cues(scrub_tts("No. Excited, hello there friend."), lead=True)
    corner = normalize_cues(
        scrub_tts("Open the door today friend。」 Excited, wait there."), lead=True
    )
    assert "[excited]" in corner
    assert "Excited" not in corner
    guillemet = normalize_cues(
        scrub_tts("She said «open the door today friend.» Excited, wait there."), lead=True
    )
    assert "[excited]" in guillemet
    assert "Excited" not in guillemet
    assert "[excited]" not in normalize_cues(
        scrub_tts("Hello」 there today friend please."), lead=True
    )


def test_s1_parens_become_cues() -> None:
    out = normalize_cues(scrub_tts("(happy) Hello there friend (break)"), lead=True)
    assert "[happy]" in out
    assert "[break]" in out
    assert "(" not in out


def test_cue_before_a_parenthetical_stays_a_cue() -> None:
    out = scrub_tts("[happy](softly) Hello there friend")
    assert "[happy]" in out
    assert "softly" not in out
    assert "Hello there friend" in out


def test_mood_lead_with_no_remainder_is_only_the_cue() -> None:
    assert normalize_cues("", lead=True) == ""
    assert normalize_cues("Excited, ", lead=True) == "[excited]"


@pytest.mark.parametrize(
    "text",
    [
        "Curious, isn't it?",
        "Calm down. Sad, but true.",
        "Proud, that is what I am.",
        "Moved, the sofa is by the door.",
        "Excited, hello",
        "Anxious: wait",
    ],
)
def test_mood_words_are_left_alone_by_default(text: str) -> None:
    assert normalize_cues(text) == text
    assert normalize_cues(text, lead=False) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Curious, isn't it?", "[curious] isn't it?"),
        ("Calm down. Sad, but true.", "Calm down. [sad] but true."),
    ],
)
def test_mood_leads_are_rewritten_only_on_request(text: str, expected: str) -> None:
    assert normalize_cues(text, lead=True) == expected


def test_a_continued_chunk_skips_only_its_first_sentence() -> None:
    assert normalize_cues("excited, hello", lead=True, continued=True) == "excited, hello"
    assert (
        normalize_cues("excited, hello. Sad, bye", lead=True, continued=True)
        == "excited, hello. [sad] bye"
    )
    assert normalize_cues("excited, hello", continued=True) == "excited, hello"


def test_a_new_line_in_a_continued_chunk_starts_a_sentence() -> None:
    # The whole reply reads a new line as a new sentence, so a chunk that continues
    # "Line one" must not keep the mood word after its line break as speech.
    assert normalize_cues("\nExcited, two.", lead=True, continued=True) == "\n[excited] two."
    assert normalize_cues("\n\nExcited, two.", lead=True, continued=True) == ("\n\n[excited] two.")
    assert normalize_cues("\nExcited, two.", continued=True) == "\nExcited, two."


def test_a_stop_at_the_start_of_a_continued_chunk_ends_a_sentence_only_by_what_came_before() -> (
    None
):
    chunk = ". Happy, the patient arrived."
    assert normalize_cues(chunk, lead=True, continued=True, before="Dr") == (
        ". Happy, the patient arrived."
    )
    assert normalize_cues(chunk, lead=True, continued=True, before="Well and more") == (
        ". [happy] the patient arrived."
    )
    # Only the line the chunk continues counts: a list number on its own line is a marker.
    assert normalize_cues(chunk, lead=True, continued=True, before="Done.\n1") == chunk


@pytest.mark.parametrize("mode", ["official", "free"])
def test_a_style_shapes_later_sentences_of_a_chunk_that_continues_one(mode: CueMode) -> None:
    # A chunk that continues a sentence once turned the lead off for all of it, so
    # "Excited," after "more." was spoken while the whole reply led with it.
    style = CueStyle(mode, lead=True)
    chunk = "and more. Excited, hi there. Sad, bye."
    assert style.shape(chunk, sentence_start=False) == "and more. [excited] hi there. [sad] bye."
    assert style.shape("Excited, hi. Sad, bye.", sentence_start=False) == (
        "Excited, hi. [sad] bye."
    )
    off = CueStyle(mode, lead=False)
    assert off.shape(chunk, sentence_start=False) == chunk


def test_a_style_keeps_the_gap_scrub_kept_for_the_word_before_the_chunk() -> None:
    # A closer then a tab ("*" then "\thello") left the tab at the edge, and only an
    # edge space was put back, so "hello" joined the word before it.
    assert CueStyle().shape("*\thello there", before="hello", line_start=False) == ("\thello there")
    assert CueStyle(lead=True).shape("\tExcited, hi", before="Done.", line_start=False) == (
        "\t[excited] hi"
    )
    # At the start of a line there is no word before the gap.
    assert CueStyle().shape("*\thello there", before="hello\n") == "hello there"


def test_explicit_cues_are_normalized_without_the_lead_switch() -> None:
    assert normalize_cues("[Happy] hi. (sigh) ok") == "[happy] hi. [sighing] ok"


def test_strip_cue_tags_keeps_what_the_speaker_says() -> None:
    assert strip_cue_tags("[happy] Hello  [Whispering] there [clear]") == "Hello there"
    assert strip_cue_tags("a[i][j] is an index") == "a[i][j] is an index"
    assert strip_cue_tags("[laughing]") == ""
    assert strip_cue_tags("") == ""


def test_the_mood_hold_is_off_unless_leads_are_on() -> None:
    assert tts_hold_at("Excited,", line_start=True, sentence_start=True) == len("Excited,")
    assert tts_hold_at("Exc", line_start=True, sentence_start=True) == len("Exc")
    assert tts_hold_at("Exc", line_start=True, sentence_start=True, lead=True) == 0


def test_strip_cue_tags_keeps_a_tag_nested_in_a_larger_bracket() -> None:
    assert strip_cue_tags("[[happy]] hi") == "[[happy]] hi"
    assert strip_cue_tags("[happy] hi [calm] there") == "hi there"
    assert strip_cue_tags("[sad][whispering] hi") == "hi"


@pytest.mark.perf
@pytest.mark.parametrize(
    "text",
    [
        "<whisper>" + "<whisper>a" * 8_000,
        "[" + "[\\" * 8_000,
        "[" * 20_000,
        "[ " * 10_000,
        "<whisper " * 8_000,
    ],
)
def test_cue_rewriting_is_linear_on_hostile_input(text: str) -> None:
    assert_linear_time(normalize_cues, text)
    assert_linear_time(strip_cue_tags, text)


def test_a_cue_or_whisper_longer_than_the_cap_is_left_as_text() -> None:
    long_cue = "[" + "x" * 250 + "]"
    assert normalize_cues(long_cue) == long_cue
    assert normalize_cues("<whisper>hush</whisper>") == "[whispering] hush"
    assert normalize_cues("[happy] hi") == "[happy] hi"


def test_split_cues_marks_each_cue_and_loses_nothing() -> None:
    text = "[calm] Hello [soft encouragement] there. a[i] done\n[sigh]"
    pieces = split_cues(text)
    assert "".join(piece for piece, _ in pieces) == text
    assert [piece for piece, is_cue in pieces if is_cue] == [
        "[calm]",
        "[soft encouragement]",
        "[i]",
        "[sigh]",
    ]
    assert all(piece for piece, _ in pieces)


def test_split_cues_leaves_a_too_long_or_broken_bracket_as_text() -> None:
    long_cue = "[" + "x" * 250 + "]"
    assert split_cues(long_cue) == [(long_cue, False)]
    assert split_cues("[open\nclose]") == [("[open\nclose]", False)]
    assert split_cues("") == []


@pytest.mark.perf
def test_split_cues_is_linear_on_hostile_input() -> None:
    for text in ("[" * 20_000, "[ " * 10_000, "[a" * 10_000, "]" * 20_000):
        assert_linear_time(split_cues, text)


@pytest.mark.parametrize(
    ("cue", "official"),
    [
        ("happy", "happy"),
        ("Happy ", "happy"),
        ("very excited", "very excited"),
        ("slightly sad", "slightly sad"),
        ("laugh", "laughing"),
        ("gasp", "gasping"),
        ("sob", "sobbing"),
        ("smiling", "happy"),
        ("smiling wider", "happy"),
        ("soft chuckle", "chuckling"),  # a sound beats the word "soft"
        ("laughing nervously", "laughing"),
        ("whispers sweetly", "whispering"),
        ("sultry", "soft tone"),
        ("cheerful", "happy"),
        ("impressed", "surprised"),
        ("reassuring", "empathetic"),
        ("frightened", "scared"),
        ("intrigued", "curious"),
        ("gentle", "calm"),
        ("in a storytelling voice", None),
        ("echoing voice", None),
        ("back to normal voice", None),
        ("madly in love", None),  # "mad" is a whole word only
    ],
)
def test_a_cue_becomes_the_nearest_official_one_or_none(cue: str, official: str | None) -> None:
    assert official_cue(cue) == official


def test_in_official_mode_invented_cues_are_mapped_and_unmappable_ones_removed() -> None:
    text = "[gentle] I can tell. [smiling] You sound so relaxed. [smiling wider] Now, tell [in a storytelling voice] me."
    assert normalize_cues(text, official=True) == (
        "[calm] I can tell. [happy] You sound so relaxed. [happy] Now, tell me."
    )
    # Left alone by default: S2 reads free-form cues.
    assert "[smiling wider]" in normalize_cues(text)


def test_official_mode_keeps_stacks_intensity_and_sounds() -> None:
    text = "[sad][whispering] I miss you. [very excited][laughing] Ha ha."
    assert normalize_cues(text, official=True) == (
        "[sad] [whispering] I miss you. [very excited][laughing] Ha ha."
    )


def test_the_last_emotion_skips_sounds_and_keeps_an_intensity_word() -> None:
    assert last_emotion("[happy] Hi. [laughing] Ha. [very sad] Oh.") == "very sad"
    assert last_emotion("[calm] Hi. [laughing] Ha.") == "calm"
    assert last_emotion("[laughing] Ha. [break] Well.") is None
    assert last_emotion("no cues") is None


def test_a_sentence_without_a_cue_gets_the_last_mood_and_a_continued_one_does_not() -> None:
    carry = MoodCarry()
    sent = [
        carry.apply(piece)
        for piece in (
            "[calm] I can tell. ",
            "That sounds fine. ",
            "[happy] Just perfect. ",
            "Now, why don't you tell ",  # no sentence ended before it: not a new start
            "me what you think?",
        )
    ]
    assert sent == [
        "[calm] I can tell. ",
        "[calm] That sounds fine. ",
        "[happy] Just perfect. ",
        "[happy] Now, why don't you tell ",
        "me what you think?",
    ]


def test_a_sound_first_sentence_still_gets_the_mood_and_one_with_its_own_is_left_alone() -> None:
    carry = MoodCarry()
    assert carry.apply("[sad] Oh. ") == "[sad] Oh. "
    assert carry.apply("[laughing] Ha. ") == "[sad] [laughing] Ha. "
    assert carry.apply("[curious] Really? ") == "[curious] Really? "
    assert carry.apply("Tell me. ") == "[curious] Tell me. "
    assert MoodCarry().apply("No mood yet. ") == "No mood yet. "


def test_a_directed_model_gets_every_direction_in_lowercase_and_whisper_tags_as_written() -> None:
    text = "[Barely holding it together, forcing a smile] I'm Fine. [Shaky breath] <whisper>Really</whisper>. [pause]"
    shaped = "[barely holding it together, forcing a smile] I'm Fine. [shaky breath] <whisper>Really</whisper>. [pause]"
    assert normalize_cues(text, directed=True) == shaped
    # The official mapping would shrink or drop them, so it does not apply.
    assert normalize_cues(text, directed=True, official=True) == shaped
    assert normalize_cues("[Smiling] hi", official=True) == "[happy] hi"


def test_s3_pro_keeps_its_paired_tags_and_still_shapes_cues_like_an_s_model() -> None:
    text = "[Smiling] I found a <whisper>shortcut</whisper>, it is <emphasis>faster</emphasis>, <b>ok</b>."
    for model in ("s3-pro", "s3-pro-free"):
        style = CueStyle.for_model(model, official=True, lead=False)
        assert (style.mode, style.paired_tags, style.carries_mood) == ("official", True, True)
        assert style.shape(text) == (
            "[happy] I found a <whisper>shortcut</whisper>, it is <emphasis>faster</emphasis>, ok."
        )
    older = CueStyle.for_model("s2.1-pro", official=True, lead=False)
    assert older.shape(text) == "[happy] I found a [whispering] shortcut, it is faster, ok."


def test_only_drama_3_takes_directions() -> None:
    assert takes_directions("drama-3")
    assert takes_directions(" Drama-3 ")
    for model in ("s3-pro", "s2.1-pro", "s2-pro", "drama-3-preview", ""):
        assert not takes_directions(model)


def test_a_directed_style_never_rewrites_a_mood_lead() -> None:
    style = CueStyle.for_model("drama-3", official=True, lead=True)
    assert (style.mode, style.lead) == ("directed", False)
    assert style.shape("Excited, hi there.") == "Excited, hi there."


def test_a_mood_word_after_a_stop_inside_a_cue_is_not_a_lead() -> None:
    text = "Well [laugh!] Excited, I said."
    assert normalize_cues(text, lead=True) == text
    assert normalize_cues("(he pauses. then) Excited, hi.", lead=True) == (
        "(he pauses. then) Excited, hi."
    )


def test_a_cue_word_written_without_brackets_gets_them() -> None:
    assert normalize_cues("happy Hi there.") == "[happy] Hi there."
    assert normalize_cues("Okay. sad That is a shame.") == "Okay. [sad] That is a shame."
    assert normalize_cues("calm\nexcited Let's go.") == "calm\n[excited] Let's go."


def test_a_directed_reply_keeps_every_word_as_written() -> None:
    for text in ("happy Hi there.", "Okay. sad That is a shame.", "[softly] calm Down."):
        assert normalize_cues(text, directed=True) == text


@pytest.mark.parametrize(
    "text",
    ["happy hour starts at six.", "I am happy Bob came.", "Happy Hi there.", "happy"],
)
def test_ordinary_words_are_not_taken_for_a_bare_cue(text: str) -> None:
    assert normalize_cues(text) == text


def test_a_bare_cue_word_is_left_alone_mid_sentence_in_a_stream() -> None:
    assert normalize_cues("happy Hi there.", continued=True) == "happy Hi there."


def test_strip_cue_tags_drops_paired_tags_too() -> None:
    assert strip_cue_tags("[calm] It is <emphasis>late</emphasis>, <whisper>shh</whisper>.") == (
        "It is late, shh."
    )


@pytest.mark.parametrize("model", ["drama-3", "s3-pro", "s2.1-pro"])
def test_a_reply_of_only_cues_sends_two_in_a_row(model: str) -> None:
    # A model that lost its words wrote nothing but silent cues for a whole reply.
    style = CueStyle.for_model(model, official=True, lead=False)
    looped = "[sad] " * 3 + "[calm] [sad] " * 20
    assert style.shape(looped) == "[sad] [sad]"
    shaped = style.shape("[sad] [calm] [happy] Fine. [sad] [calm] [happy] [sad] Bye.")
    assert shaped == "[sad] [calm] Fine. [sad] [calm] Bye."


def test_a_cue_run_carries_from_the_text_before() -> None:
    style = CueStyle.for_model("drama-3", official=False, lead=False)
    assert style.shape("[slow] Hi.", before="Ok. [soft] [low] ", line_start=False) == "Hi."
    assert style.shape("[slow] Hi.", before="Ok. [soft] ", line_start=False) == "[slow] Hi."


def test_trailing_cue_run_counts_only_cues_after_the_last_word() -> None:
    assert trailing_cue_run("") == 0
    assert trailing_cue_run("[soft] [low]") == 2
    # Paired tags and punctuation neither count nor end the run.
    assert trailing_cue_run("Hi. [soft] <emphasis></emphasis> ... [low]") == 2
    # A cue still being written neither counts nor ends the run.
    assert trailing_cue_run("Hi [soft] [lo") == 1
