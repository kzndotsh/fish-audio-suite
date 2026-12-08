"""The log lines the docs quote are lines the code can still print."""

from __future__ import annotations

import ast
import re
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VOICE = ROOT / "packages" / "voice" / "src" / "fish_audio_suite_voice"
DOCS = [ROOT / "docs" / n for n in ("TROUBLESHOOTING.md", "PERFORMANCE.md", "GLOSSARY.md")]

# A quoted log line starts with a tag, as ``[tts] ...``, or with a tag word and a message.
_TAGS = "listen|barge|barge-in|aec|asr|stt|tts|llm|turn|fish-voice"
_LOG_LINE = re.compile(rf"^(?:\[(?:{_TAGS})(?: [a-z]+)?\]|(?:{_TAGS})(?=[ .:])):?\s*")
# A one-word event is quoted only in a dotted or bracketed shape: `turn.dropped`.
_ONE_WORD_EVENT = re.compile(rf"^(?:{_TAGS})\.[a-z_]+$")
_BACKTICKED = re.compile(r"`([^`\n]+)`")


def _normal(text: str) -> str:
    """Fold ``tag.name`` to ``tag name`` and collapse whitespace, as the log column does."""
    return " ".join(re.sub(r"(?<=\w)\.(?=\w)", " ", text).split())


def _stem(fragment: str) -> str:
    """Return the literal part of a quoted line: what comes before a value or a placeholder.

    Parameters
    ----------
    fragment : str
        The text between backticks, such as ``barge hit 3/10 rms=812``.

    Returns
    -------
    str
        The leading words, up to the first one that holds a digit, ``=``, ``...``, a quote
        or a bracket, or that is a one-letter placeholder such as ``N``. A ``:`` also ends
        it, because the text after is often Fish's or the OS's own. Empty when the fragment
        is not a log line.
    """
    if not _LOG_LINE.match(fragment):
        return ""
    words: list[str] = []
    for word in _normal(fragment.replace("...", " ... ")).split():
        if re.search(r"[\d=<>{}()'\"]|^\.\.\.$|^[A-Z]$", word):
            break
        words.append(word)
        if word.endswith(":"):
            break
    return " ".join(words).rstrip(":").strip()


def _is_voice_module(fragment: str) -> bool:
    # `tts.room_tone` names a module the glossary points at, not a log event.
    tag, _, name = fragment.partition(".")
    return (VOICE / tag / f"{name}.py").exists()


def _quoted_stems(markdown: str) -> list[str]:
    stems: list[str] = []
    for fragment in _BACKTICKED.findall(markdown):
        stem = _stem(str(fragment))
        if len(_LOG_LINE.sub("", stem, count=1).split()) >= 2 or (
            stem and _ONE_WORD_EVENT.match(str(fragment)) and not _is_voice_module(str(fragment))
        ):
            stems.append(stem)
    return stems


@cache
def _literals() -> str:
    """Every string constant in the source, folded as ``_normal`` does, joined by newlines."""
    parts: list[str] = []
    for path in sorted((ROOT / "packages").glob("*/src/**/*.py")):
        parts += [
            _normal(node.value)
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        ]
    return "\n".join(parts)


def _message(stem: str) -> str:
    """Drop the leading tag, since the code passes it as a separate word or a prefix."""
    return _LOG_LINE.sub("", stem, count=1).strip()


def _in_the_source(stem: str, source: str) -> bool:
    """Say whether the code can print the line this stem opens.

    The code builds many lines from a constant and a value (``"listen.reject {} frames=..."``),
    so the page's words after the event name may come from a variable. A stem therefore passes
    when the whole line, the message after the tag, the tag and event name, or the last three
    words of the message occur in one string constant.
    """
    words = _normal(stem).split()
    message = _message(_normal(stem)).split()
    tail = " ".join(message[-3:])
    if len(message) < 2:
        # A one-word event: the tag and the event together, or the name says nothing.
        return " ".join(words) in source
    return any(
        candidate in source
        for candidate in (" ".join(words), " ".join(message), " ".join(words[:2]), tail)
    )


def test_every_quoted_log_line_exists_in_the_source() -> None:
    """Change the code's log line and this page together: the page quotes it for diagnosing."""
    source = _literals()
    missing = sorted(
        {
            f"{doc.relative_to(ROOT)}: {stem}"
            for doc in DOCS
            for stem in _quoted_stems(doc.read_text(encoding="utf-8"))
            if not _in_the_source(stem, source)
        }
    )
    assert not missing, (
        "a doc quotes a log line whose event no string in the source contains; "
        "update the page or the line:\n" + "\n".join(f"  {stem}" for stem in missing)
    )


def test_a_quoted_stem_stops_at_the_first_value_or_placeholder() -> None:
    assert _stem("barge hit 3/10 rms=812") == "barge hit"
    assert _stem("listen reject too_little_voice frames=... voiced_hits=7") == (
        "listen reject too_little_voice"
    )
    assert _stem("[tts] WebSocket stream failed: Reference not found") == (
        "[tts] WebSocket stream failed"
    )
    assert _stem("stt empty Fish was sent N kB") == "stt empty Fish was sent"
    assert _stem("FISH_VOICE_ID") == ""
    assert _stem("--debug") == ""


def test_a_quoted_line_the_source_lacks_is_reported() -> None:
    quoted = _quoted_stems("see `barge never printed this` and `listen held typing`")
    absent = [s for s in quoted if not _in_the_source(s, _literals())]
    assert absent == ["barge never printed this"]


def test_a_one_word_event_is_checked_in_its_dotted_shape() -> None:
    quoted = _quoted_stems("`turn.dropped` and `tts.never_printed` but not `turn`")
    assert quoted == ["turn dropped", "tts never_printed"]
    absent = [s for s in quoted if not _in_the_source(s, _literals())]
    assert absent == ["tts never_printed"]
    assert _quoted_stems("in `tts.room_tone`") == []
