"""Paths, code names and flags are said the way a person reads them; prose is left alone."""

from __future__ import annotations

import pytest
from daemon_helpers import Running, eventually

from fish_audio_suite_daemon.spoken_forms import SpokenStream, spoken_form


@pytest.mark.parametrize(
    ("written", "said"),
    [
        # Paths: short ones in full, long ones as the file and its folder.
        ("Open hooks/lib/speech.js.", "Open hooks slash lib slash speech dot J S."),
        (
            "Edit packages/daemon/src/fish_audio_suite_daemon/service.py now.",
            "Edit service dot pie, in fish audio suite daemon now.",
        ),
        ("See docs/INSTALL.md", "See docs slash install dot M D"),
        ("In ~/.claude/settings.json", "In home dot claude slash settings dot jason"),
        ("Run ./scripts/release_prep.py", "Run scripts slash release prep dot pie"),
        ("Look in /etc/hosts.", "Look in etc slash hosts."),
        ("Type /fish listen", "Type slash fish listen"),
        ("The src/ folder", "The src folder"),
        # File names and dotfiles.
        ("Check package.json and .env", "Check package dot jason and dot env"),
        ("Edit vite.config.ts.", "Edit vite dot config dot T S."),
        ("The __init__.py file", "The dunder init dot pie file"),
        # Code names.
        ("Call `speak_stream()` first.", "Call speak stream first."),
        ("The VoiceEngine class", "The Voice Engine class"),
        ("Use createSpeaker here", "Use create Speaker here"),
        ("Use os.path.join", "Use os dot path dot join"),
        ("Call `engine.speak`", "Call engine dot speak"),
        ("Read engine.speak_stream", "Read engine dot speak stream"),
        ("Override `__init__`", "Override dunder init"),
        # Flags and settings.
        ("Pass --dry-run or -v.", "Pass dash dash dry run or dash v."),
        ("Set FISH_VOICE_VAD=2", "Set fish voice VAD equals 2"),
        ("Set PORT=8080", "Set port equals 8080"),
        ("Set PATTERN=foo()", "Set pattern equals foo()"),
        ("End with foo_bar()```", "End with foo bar```"),
        ("Unset BARGE_RMS", "Unset barge RMS"),
    ],
)
def test_code_is_said_as_words(written: str, said: str) -> None:
    assert spoken_form(written) == said


@pytest.mark.parametrize(
    "prose",
    [
        "Do this and/or that, e.g. tomorrow.",
        "A well-known, state-of-the-art idea.",
        "Python 3.12 shipped on 12/13/2026 at 1/2 price.",
        "TCP/IP and I/O are fine. The API is up.",
        "It went from -5 to 10 -- slowly.",
        "My iPhone, eBay and McDonald stay.",
        "The end. Next sentence...",
        "Mr. Smith said so (quietly).",
        "Jo, a.k.a. the boss, i.e. me.",
        "Plain engine.speak stays, since one dot between words may be a typo.",
    ],
)
def test_prose_is_left_alone(prose: str) -> None:
    assert spoken_form(prose) == prose


@pytest.mark.parametrize(
    "kept",
    [
        "[the docs](https://docs.fish.audio/x_y.md)",
        "https://example.com/a_b/c.py",
        "mail admin_x@example.com",
        "[very_soft] and [whispering]",
        "<my_tag>late</my_tag>",
        "```py\nfoo_bar = baz.qux()\n```",
    ],
)
def test_links_cues_tags_and_fences_are_left_for_scrubbing(kept: str) -> None:
    assert spoken_form(kept) == kept


def test_a_stream_never_cuts_a_path_in_two() -> None:
    stream = SpokenStream()
    said = [stream.feed(p) for p in ["Edit src/fish_", "voice/cli", ".py now", "."]]
    said.append(stream.finish())
    assert "".join(said) == "Edit src slash fish voice slash cli dot pie now."
    assert said == ["Edit ", "", "src slash fish voice slash cli dot pie ", "", "now."]


def test_a_stream_leaves_a_fence_alone_across_pieces() -> None:
    stream = SpokenStream()
    pieces = ["Run this:\n```py\n", "foo_bar = baz.qux()\n", "```\nThen ", "edit cli.py."]
    said = "".join(stream.feed(p) for p in pieces) + stream.finish()
    assert said == "Run this:\n```py\nfoo_bar = baz.qux()\n```\nThen edit cli dot pie."


def test_a_stream_says_its_pieces_as_words(running: Running) -> None:
    client = running.client
    client.speak_stream(session="s1", stream="t:0", text="Open speech.")
    client.speak_stream(session="s1", stream="t:0", text="js now. ", end=True)
    eventually(lambda: running.engine.speak_calls == ["Open speech dot J S now. "])


def test_a_whole_speech_is_said_as_words(running: Running) -> None:
    running.client.speak("Run --help.", session="s1")
    assert running.engine.speak_calls == ["Run dash dash help."]


def test_long_runs_of_capitals_and_marks_stay_fast() -> None:
    import time

    start = time.perf_counter()
    for hostile in [
        "A" * 5000 + "!",
        "aA" * 3000 + "_",
        "x" * 20000 + " y",
        "a" + "." * 20000 + "json",
    ]:
        spoken_form(hostile)
    assert time.perf_counter() - start < 1.0


def test_a_stream_releases_text_written_without_spaces() -> None:
    stream = SpokenStream()
    assert stream.feed("你好。我们") == "你好。"
    assert stream.feed("x" * 300) == "我们" + "x" * 300
