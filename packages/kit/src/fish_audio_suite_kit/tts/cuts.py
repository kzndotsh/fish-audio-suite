"""Sentence cuts for one Fish TTS send."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Final

from fish_audio_suite_kit.text._charsets import (
    ASCII_STOPS,
    IDEOGRAPHIC_STOPS,
    LATIN_CLOSER_CHARS,
    SENTENCE_CLOSER_CHARS,
    SENTENCE_CLOSERS,
    SPACED_STOPS,
)
from fish_audio_suite_kit.types.catalog import PAIRED_TAGS

__all__ = [
    "ends_sentence",
    "next_tts_cut",
    "sentence_cuts",
    "split_tts_piece",
]

# Flush a long clause when no sentence end has arrived. ``SuiteDefaults.tts_partial_chars``.
PARTIAL_CHARS: Final = 40
# A partial cut at the last space is used only when that space is at least this
# far in. Earlier than that, a hard cut at the window beats a tiny first piece.
_MIN_WORD_CUT = 12

# Sentence end. Trailing closers and one following space stay on the sentence.
# Ideographic stops need no space, and "Done.Excited" glued is still a new
# sentence. Arabic, Devanagari, and Urdu stops require the space. A decimal or
# an abbreviation is not a stop.
_SENT_END = re.compile(
    rf"(?:[{re.escape(ASCII_STOPS)}]+[{re.escape(SENTENCE_CLOSER_CHARS)}]*\s?"
    rf"|[{SPACED_STOPS}]+[{re.escape(SENTENCE_CLOSER_CHARS)}]*\s"
    rf"|[{IDEOGRAPHIC_STOPS}]+[{re.escape(SENTENCE_CLOSER_CHARS)}]*\s?)"
)


def _trailing_word(text: str) -> tuple[int, str] | None:
    """Find the token just before a period: an abbreviation, an initial or a number.

    Parameters
    ----------
    text : str
        Text that ends where the period starts.

    Returns
    -------
    tuple of int and str, or None
        The start index and the last run of digits, or of ASCII letters, once
        trailing whitespace is ignored. None when the text does not end in one.
    """
    end = len(text)
    while end and text[end - 1].isspace():
        end -= 1
    if not end:
        return None
    last = text[end - 1]
    if last.isdecimal():
        start = end
        while start and text[start - 1].isdecimal():
            start -= 1
    elif "A" <= last <= "Z" or "a" <= last <= "z":
        start = end
        while start and ("A" <= text[start - 1] <= "Z" or "a" <= text[start - 1] <= "z"):
            start -= 1
    else:
        return None
    return start, text[start:end]


# Titles and Latin-script abbreviations whose period is not a sentence end. A
# one-letter initial is handled separately. Words that are also common sentence
# enders ("no", "co", "est") are not listed here: they are abbreviations only in
# the contexts below.
_ABBREVIATIONS = frozenset(
    {
        "dr",
        "mr",
        "mrs",
        "ms",
        "prof",
        "sr",
        "jr",
        "vs",
        "etc",
        "st",
        "ave",
        "inc",
        "ltd",
        "vol",
        "fig",
        "approx",
    }
)


# "No. 5" is a number and "Acme Co. Ltd." is a company, but "No. I will not" is
# a sentence. These words count as abbreviations only when the text after the
# period says so. With nothing after it yet, the period ends the sentence.
_COMPANY_SUFFIXES = ("ltd", "inc", "corp", "llc", "plc", "&")
# The stops and Latin closers that may sit between a number's period and a digit that
# continues it ("3.14"). The guillemets and CJK closers are not in this run.
_NUMBER_STOP_RUN = ASCII_STOPS + LATIN_CLOSER_CHARS
# How far before a stop the abbreviation check reads.
ABBREVIATION_LOOKBACK: Final = 64


def _context_abbreviation(word: str, rest: str) -> bool:
    if word == "no":
        return rest[:1].isdigit()
    if word == "co":
        return rest.lower().startswith(_COMPANY_SUFFIXES)
    return False


def _skip_abbreviation(buf: str, end_start: int) -> bool:
    """Return whether the period belongs to ``Dr.``, a one-letter initial, or ``1.``.

    A sentence cut must not flush ``Dr.`` as its own TTS request. ``No.`` before
    a digit and ``Co.`` before a company suffix count too.
    """
    # Only the word before the stop and the start of its line matter, so look back a
    # short way. Copying and searching the whole buffer for every stop is quadratic
    # in a long reply of short sentences.
    window_start = max(0, end_start - ABBREVIATION_LOOKBACK)
    before = buf[window_start:end_start]
    found = _trailing_word(before)
    if found is None:
        return False
    word_start, w = found
    # A word that fills the window began before it. It is too long to be a title.
    if window_start and word_start == 0 and not w.isdigit():
        return False
    if w.isdigit():
        # "3.14" is one number. A leading "1." is a list marker, so it is
        # not its own sentence. "page 12." and "10:30." do end the sentence,
        # or the next mood is spoken as a word.
        index = end_start
        while index < len(buf) and buf[index] in _NUMBER_STOP_RUN:
            index += 1
        if index < len(buf) and buf[index].isdigit():
            return True
        prefix = before[:word_start]
        newline = prefix.rfind("\n")
        if newline >= 0:
            prefix = prefix[newline + 1 :]
        return len(w) <= 2 and prefix.strip() == ""
    if len(w) == 1 and w.isalpha():
        return True
    if buf[end_start : end_start + 1] == ".":
        rest = buf[end_start + 1 :].lstrip()
        if _context_abbreviation(w.lower(), rest):
            return True
    return w.lower() in _ABBREVIATIONS


def _stop_run_start(text: str, stops: frozenset[str]) -> int:
    index = len(text) - 1
    while index > 0 and text[index - 1] in stops:
        index -= 1
    return index


def _strip_sentence_closers(text: str) -> tuple[str, bool]:
    # Closers stay with the stop, so "Done.\"" still ends the sentence.
    saw_space = text[-1:].isspace()
    body = text
    while True:
        trimmed = body.rstrip()
        if trimmed != body:
            saw_space = True
        if not trimmed or trimmed[-1] not in SENTENCE_CLOSERS:
            return trimmed, saw_space
        body = trimmed[:-1]


def ends_sentence(text: str) -> bool:
    """Return whether text ends on a real sentence boundary.

    Parameters
    ----------
    text : str
        Buffered model text.

    Returns
    -------
    bool
        True when the last stop ends a sentence. False for ``Dr.``,
        a one-letter initial, ``1.``, and a stop that still needs its
        following space. A closing quote or parenthesis after the stop still
        counts.
    """
    # The Arabic, Devanagari, and Urdu stops are in _SENT_END. They count
    # only after the space. "Dr..." is still an abbreviation: skip from the
    # first mark in the run, not the last.
    stripped, saw_space = _strip_sentence_closers(text)
    if not stripped:
        return False
    last = stripped[-1]
    if last in IDEOGRAPHIC_STOPS:
        return True
    if last in SPACED_STOPS:
        if not saw_space:
            return False
        return not _skip_abbreviation(stripped, _stop_run_start(stripped, frozenset(SPACED_STOPS)))
    if last not in ASCII_STOPS:
        return False
    return not _skip_abbreviation(stripped, _stop_run_start(stripped, frozenset(ASCII_STOPS)))


def _sentence_cut(buf: str) -> int:
    search_from = 0
    while True:
        m = _SENT_END.search(buf, search_from)
        if not m:
            return -1
        if _skip_abbreviation(buf, m.start()):
            search_from = m.end()
            continue
        return m.end()


def _partial_cut(buf: str, partial_chars: int) -> int:
    # A zero window returns a zero-length piece and the same buffer. The
    # caller would spin. No window means keep buffering until flush.
    if partial_chars < 1 or len(buf) < partial_chars:
        return -1
    # Search only the window. The last space in the whole buffer would send
    # the entire clause once it passes the threshold. Any whitespace counts,
    # newline and non-breaking space included, so a word next to one is not
    # cut in half.
    cut = -1
    for index, ch in enumerate(buf[:partial_chars]):
        if ch.isspace():
            cut = index
    if cut >= _MIN_WORD_CUT:
        return cut + 1
    return partial_chars


# A paired tag Fish reads, opening or closing, such as <whisper> or </emphasis>. The cue
# module builds on it, so it is defined here, below it.
PAIRED_TAG_SOURCE: Final = r"<\s{0,8}/?\s{0,8}(?:" + "|".join(PAIRED_TAGS) + r")\s{0,8}>"
_PAIRED_TAG_RE: Final = re.compile(PAIRED_TAG_SOURCE, re.IGNORECASE)
# Longer than any paired tag, spaces included.
_PAIRED_TAG_REACH: Final = 48


def _cut_outside_tags(buf: str, cut: int) -> int:
    # A cut inside </emphasis> sends "</emph" and "asis>", and Fish speaks the markup.
    if cut <= 0:
        return cut
    for match in _PAIRED_TAG_RE.finditer(
        buf, max(0, cut - _PAIRED_TAG_REACH), cut + _PAIRED_TAG_REACH
    ):
        if match.start() < cut < match.end():
            return match.start() if match.start() >= _MIN_WORD_CUT else match.end()
    return cut


def _cut_outside_brackets(buf: str, cut: int) -> int:
    # A partial cut can land inside [whispering]. Fish then hears
    # "[whi" and "spering]" as two pieces and speaks the markup.
    if cut <= 0:
        return cut
    depth = 0
    start = -1
    for index, ch in enumerate(buf):
        if ch == "[":
            if depth == 0:
                start = index
            depth += 1
        elif ch == "]" and depth:
            depth -= 1
            if depth == 0 and start >= 0 and start < cut <= index:
                if start >= _MIN_WORD_CUT:
                    return start
                return index + 1
            if depth == 0:
                start = -1
        if index >= cut and depth == 0:
            break
    if depth and start >= 0 and start < cut:
        if start >= _MIN_WORD_CUT:
            return start
        return -1
    return cut


def next_tts_cut(buf: str, *, partial_chars: int = PARTIAL_CHARS) -> int:
    """Return how many leading characters are ready for one Fish TTS send.

    Parameters
    ----------
    buf : str
        Text buffered from the model so far.
    partial_chars : int, optional
        Flush near this length when no sentence end is in the buffer.
        Default ``SuiteDefaults().tts_partial_chars``, 40 characters.

    Returns
    -------
    int
        End index of the piece to send, or -1 to keep buffering.

    Notes
    -----
    A sentence end wins, except ``Dr.``, a one-letter initial, and ``1.``.
    An ideographic full stop ends a sentence with no space required. A space
    that is already after it stays on that sentence, so the next cue is not
    glued to the stop. An ASCII stop glued to the next word (``Done.Next``)
    still ends the sentence, unless it is a decimal or an abbreviation. A finished
    sentence longer than the window still cuts early, or the first audio
    would wait for the whole sentence. Otherwise the cut is the last space
    or newline before ``partial_chars``, or ``partial_chars`` itself when
    there is no usable break. A cut that would land inside ``[whispering]``
    or ``[hello. there]`` moves to the bracket instead.

    Examples
    --------
    >>> text = "Hello there. How are you? Fine."
    >>> next_tts_cut(text)
    13
    >>> text[:13]
    'Hello there. '
    >>> next_tts_cut("Dr. Smith is here. Okay.")
    19
    """
    if not buf:
        return -1
    end = _sentence_cut(buf)
    # The final period of a long reply is a sentence end. Using it as the
    # only cut sends the whole sentence before any audio starts.
    if end == len(buf) and len(buf) > partial_chars:
        end = -1
    if end >= 0:
        # "Note [hello. there]" is one cue. The period is not a sentence end
        # until the bracket closes, or the words before the bracket go first.
        adjusted = _cut_outside_tags(buf, _cut_outside_brackets(buf, end))
        if adjusted > 0:
            return adjusted
    partial = _partial_cut(buf, partial_chars)
    if partial < 0:
        return -1
    return _cut_outside_tags(buf, _cut_outside_brackets(buf, partial))


def split_tts_piece(buf: str, partial_chars: int, *, flush_rest: bool) -> tuple[str, str] | None:
    """Split one ready TTS piece from the unsent tail.

    Parameters
    ----------
    buf : str
        Buffered model text.
    partial_chars : int
        Passed to ``next_tts_cut``.
    flush_rest : bool
        When True and no cut is ready, return the whole buffer as the piece.
        When False, return None so the stream keeps buffering.

    Returns
    -------
    tuple of str and str or None
        ``(piece, tail)``, or None while the caller should wait.
    """
    cut = next_tts_cut(buf, partial_chars=partial_chars)
    if cut < 0:
        if not flush_rest:
            return None
        return buf, ""
    return buf[:cut], buf[cut:]


def sentence_cuts(text: str) -> Iterator[int]:
    """Yield the end of each finished sentence in ``text``, in order.

    Parameters
    ----------
    text : str
        Model text.

    Yields
    ------
    int
        The index just past a sentence end, with its closers and one following space,
        as ``next_tts_cut`` places it. Text after the last one, with no sentence end of
        its own, is not yielded.

    Notes
    -----
    Only a real sentence end cuts, never a long clause or a word, so ``Dr. Happy`` is
    one sentence. A stop inside an open ``[cue]`` or ``(aside)`` on the same line does
    not cut either, so ``Well [laugh!] Excited`` is one sentence.

    Examples
    --------
    >>> list(sentence_cuts("Hi there. Dr. Who is here! And"))
    [10, 27]
    >>> list(sentence_cuts("(he pauses. then) Hi. Ok."))
    [22, 25]
    """
    at = 0
    while at < len(text):
        cut = _sentence_cut_outside_spans(text[at:])
        if cut < 1:
            return
        at += cut
        yield at


def _sentence_cut_outside_spans(buf: str) -> int:
    # A stop inside "[laugh!]" or "(he pauses. then)" ends no sentence. The span is
    # read up to the end of the stop's closers, so "(He came back.) Then" still cuts
    # after the ")". A span never runs past a line break, so a stray "(" cannot hold
    # every later stop on the reply.
    depth = {"[": 0, "(": 0}
    closes = {"]": "[", ")": "("}
    scanned = 0
    search_from = 0
    while True:
        m = _SENT_END.search(buf, search_from)
        if not m:
            return -1
        search_from = m.end()
        for ch in buf[scanned : m.end()]:
            if ch in depth:
                depth[ch] += 1
            elif ch in closes and depth[closes[ch]]:
                depth[closes[ch]] -= 1
            elif ch == "\n":
                depth = dict.fromkeys(depth, 0)
        scanned = m.end()
        if any(depth.values()) or _skip_abbreviation(buf, m.start()):
            continue
        return m.end()
