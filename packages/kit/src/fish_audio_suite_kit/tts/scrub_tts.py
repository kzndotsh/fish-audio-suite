"""Strip markdown, HTML, thoughts, and stage markup from text bound for Fish TTS."""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import cache, partial

from fish_audio_suite_kit.text._charsets import (
    ANGLE_TOKEN_RE,
    BREAKS_RE,
    EMPHASIS_MARKS,
    PUNCT_BEFORE_CLOSER,
    THOUGHT_CLOSE_RE,
    THOUGHT_OPEN_RE,
    plain_breaks,
    utf8_text,
)
from fish_audio_suite_kit.text._single_pass import (
    blank_table_separators,
    collapse_space_before_stop,
    emphasis_runs,
    flatten_table_rows,
    strip_space_before_newline,
)
from fish_audio_suite_kit.tts.cues import WHISPER_TAG, is_paren_cue, rewrite_s1_parens
from fish_audio_suite_kit.types.catalog import PAIRED_TAGS

__all__ = [
    "scrub_tts",
]

# (the last two characters before the chunk, the first one after it). Empty means
# the call is the whole string, so the string's own edges are the edges. Two before,
# because a closer after a stop ("Note:" then "**") is told by the word before the stop.
_Edge = tuple[str, str]
_Repl = str | Callable[[re.Match[str]], str]
_Replacement = tuple[tuple[re.Pattern[str], _Repl], ...]

# Every pattern below that scans for a closer is bounded, or is anchored so it
# starts once per run. Reply text is model output, and an unbounded scan from each
# of thousands of openers is quadratic. A label, tag, or aside longer than the bound
# is left as text, which is what a real reply never contains.
_LABEL = 200
_TAG = 300
_ASIDE = 500

# --- Blocks that are removed whole -------------------------------------------

# Chain-of-thought is scratch work. An unclosed block means the model was cut
# off, so the rest of the reply is scratch too. A closed span is removed by
# _erase_spans, which scans once. The tail patterns drop what is left after an
# opener that never closed.
_THOUGHT_TAIL_RE = re.compile(f"{THOUGHT_OPEN_RE.pattern}.*", re.IGNORECASE | re.DOTALL)
# Fenced code (backticks or tildes) is source, not speech. An unclosed fence of
# either kind swallows the rest of the reply.
_FENCE_OPEN_RE = re.compile(r"```|~~~")
_FENCE_CLOSERS = {"```": re.compile("```"), "~~~": re.compile("~~~")}
_FENCE_TAIL_RE = re.compile(r"(?:```|~~~).*", re.DOTALL)
_HTML_COMMENT_OPEN_RE = re.compile(r"<!--")
# A comment ends at "-->" or at "--!>", which browsers also accept.
_HTML_COMMENT_CLOSE_RE = re.compile(r"--!?>")
_HTML_COMMENT_TAIL_RE = re.compile(r"<!--.*", re.DOTALL)
# <script>, <style>, and <ref> hold source or notes. The generic tag rule would
# keep their contents, so they are removed with the tags.
_HTML_BLOCK_NAMES = r"script|style|ref"
_HTML_BLOCK_TAIL_RE = re.compile(
    rf"<\s*(?:{_HTML_BLOCK_NAMES})\b[^>]{{0,{_TAG}}}>.*", re.IGNORECASE | re.DOTALL
)
HTML_BLOCK_OPEN_RE = re.compile(rf"<\s*({_HTML_BLOCK_NAMES})\b[^>]{{0,{_TAG}}}>", re.IGNORECASE)
HTML_BLOCK_CLOSE_RE = re.compile(rf"<\s*/\s*({_HTML_BLOCK_NAMES})\s*>", re.IGNORECASE)
_HTML_BLOCK_CLOSERS = {
    name: re.compile(rf"<\s*/\s*{name}\s*>", re.IGNORECASE) for name in _HTML_BLOCK_NAMES.split("|")
}
# CosyVoice stage directions. Phoneme tokens use a different shape and stay.
_STAGE_TOKEN_RE = re.compile(r"<\|(?:ACT|DELAY|CALL)\b[^|]{0,200}\|>", re.IGNORECASE)
# MOSS duration pause. Fish [pause] has no number and is an alias, not this.
_MOSS_PAUSE_RE = re.compile(r"\[pause\s+\d+(?:\.\d+)?s\]", re.IGNORECASE)
# TTSD speaker labels [S1] through [S5]. A Fish [cue] is words, not S plus a digit.
_TTSD_SPEAKER_RE = re.compile(r"\[S[1-5]\]")

# TTS only. Fish [cue] and <|phoneme|> tokens are not in this list.
_TTS_ERASE: _Replacement = (
    (_STAGE_TOKEN_RE, " "),
    (_MOSS_PAUSE_RE, " "),
    (_TTSD_SPEAKER_RE, " "),
)

# --- Links and URLs ----------------------------------------------------------

# The address is ASCII. Inside a parenthesis it stops at the first non-ASCII
# character, so CJK text after the address is the sentence, not the link.
_URL_ASCII = r"[A-Za-z0-9\-._~:/?#\[\]@!$&'*+=%,;]"
# Only a URL target makes a Markdown link. [happy](softly) is a cue plus an aside.
# A title after the URL belongs to the link.
# The address is possessive: it can only end at a character the class excludes,
# so giving characters back never helps and would cost a scan per position.
_MD_LINK_RE = re.compile(
    rf"\[([^\]]{{1,{_LABEL}}})\]\(\s*<?https?://"
    + _URL_ASCII
    + rf"++>?(?:\s+[\"'][^\"']{{0,{_LABEL}}}[\"'])?([^)]{{0,{_ASIDE}}})\)",
    re.IGNORECASE,
)
# A link whose closing parenthesis never arrived: keep the label, drop the URL.
_OPEN_MD_LINK_RE = re.compile(
    rf"\[([^\]]{{1,{_LABEL}}})\]\(\s*<?https?://" + _URL_ASCII + r"++[ \t]*",
    re.IGNORECASE,
)
_OPEN_URL_PAREN_RE = re.compile(
    r"\(\s*<?https?://" + _URL_ASCII + r"++[ \t]*",
    re.IGNORECASE,
)
# "(https://example.com)." The space before the parenthesis belongs to the
# link, so the stop attaches to the word before it. The lookbehind starts the
# match at the first space of a run.
_CLOSED_URL_PAREN_RE = re.compile(
    r"(?<![ \t])[ \t]*\(\s*<?https?://" + _URL_ASCII + rf"++>?([^)]{{0,{_ASIDE}}})\)",
    re.IGNORECASE,
)
# ![alt](url) is an image: keep the alt text, drop the bang with it.
_MD_IMAGE_RE = re.compile(rf"!\[([^\]]{{0,{_LABEL}}})\]\([^)\n]{{0,{_ASIDE}}}\)")
# A bare URL. The address is ASCII and ends at whitespace or a closer.
# A trailing period, question mark, or comma is the sentence. A comma, bang,
# or colon before a letter starts the next word. A colon before a digit is a
# port. The space before the address belongs to the link.
_URL_RE = re.compile(
    "(?<![ \t])[ \t]*https?://(?:[A-Za-z0-9\\-_~/?#\\[\\]@$&'*+=%]"
    "|\\.(?!\\s|$)"
    "|[,!?;:](?!\\s|$|[A-Za-z]))+"
    "(?:[,!:;](?=[A-Za-z]))?",
    re.IGNORECASE,
)
# <https://example.com> is one link, not a less-than sign plus a URL.
_MD_AUTOLINK_RE = re.compile(rf"<https?://[^>\s]{{1,{_ASIDE}}}>", re.IGNORECASE)
# [the door](softly) is the words. [happy](softly) is a cue and stays.
_MD_PLAIN_LINK_RE = re.compile(rf"\[([^\]]{{1,{_LABEL}}})\]\([^)\n]{{0,{_ASIDE}}}\)")
# [docs][ref] is the word "docs". [happy][whispering] is two cues. a[i][j] is
# an index. The spaced-label form is handled by _MD_REF_LINK_RE.
_MD_BARE_REF_RE = re.compile(rf"(?<!\w)\[([^\]]{{1,{_LABEL}}})\]\[([^\]]{{0,{_LABEL}}})\]")

# --- Line-level markdown -----------------------------------------------------

# The line markers, each written once. A rule adds where the mark may sit and what must
# follow it; the stream holds and the mood-lead hold build their patterns from these.
LINE_INDENT = r"[ \t]{0,3}"
HEADING_MARK = r"#{1,6}"
LIST_MARK = r"[-*_~+]+"
# A task checkbox after the bullet. [x] would be read as a Fish cue.
TASK_BOX = r"\[[ \t]*(?:[xX][ \t]*)?\]"
# A blockquote mark. "> text" is a quote. "2 > 1" stays, because the mark sits at the line start.
QUOTE_MARK = r">+"
_MD_HEADING_RE = re.compile(rf"(?m)^{LINE_INDENT}{HEADING_MARK}\s+")
# A list marker needs a space after it and sits at the line start: "-5" and
# "2 - 3" are not bullets.
_MD_LIST_RE = re.compile(rf"(?m)^{LINE_INDENT}{LIST_MARK}[ \t]+")
# A line of only ---, ***, or ___ is a rule, not speech.
_MD_RULE_RE = re.compile(r"(?m)^[ \t]{0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$")
_MD_QUOTE_RE = re.compile(rf"(?m)^{LINE_INDENT}{QUOTE_MARK}[ \t]?")
_MD_TASK_RE = re.compile(rf"(?m)^{LINE_INDENT}{TASK_BOX}[ \t]+")
# ~~retracted~~ is a deletion. Dropping only the marks would speak the word.
_MD_STRIKE_RE = re.compile(r"~~[^~\n]+~~")
_MD_FOOTNOTE_RE = re.compile(rf"\[\^[^\]]{{1,{_LABEL}}}\]")
_MD_FOOTNOTE_DEF_RE = re.compile(rf"(?m)^[ \t]*\[\^[^\]]{{1,{_LABEL}}}\]:[ \t]*")
# [the docs][ref] is a reference link. The label must contain a space, or it
# could be a cue stack like [sad][whispering]. The lookahead finds that space
# first, so the label itself is scanned once.
_MD_REF_LINK_RE = re.compile(
    rf"\[(?=[^\]\s]{{0,{_LABEL}}}\s)([^\]]{{1,{_LABEL}}})\]\[([^\]]{{1,{_LABEL}}})\]"
)
_MD_REF_DEF_RE = re.compile(rf"(?m)^[ \t]{{0,3}}\[[^\]]{{1,{_LABEL}}}\]:[ \t]*\n?")
# Block tags are word boundaries. Inline tags (<sup>, <span>) are not.
# <|phoneme|> starts with a bar, so it is not a tag. <whisper> is a cue.
_MD_BREAK_RE = re.compile(
    r"<[ \t]*(?:/[ \t]*)?"
    r"(?:br|p|div|hr|li|tr|td|th|table|thead|tbody|tfoot|ul|ol|pre|details|summary"
    r"|h[1-6]|blockquote|section|article|header|footer|nav|figure|figcaption)\b"
    rf"[^>\n]{{0,{_TAG}}}>",
    re.IGNORECASE,
)
_MD_HTML_RE = re.compile(rf"<(?!/?\s*{WHISPER_TAG}\b)/?[A-Za-z][^>\n]{{0,{_TAG}}}>", re.IGNORECASE)
# A model that takes paired tags (s3-pro, drama-3) reads these around the words they change,
# so they are kept for it.
_MD_HTML_PAIRED_RE = re.compile(
    rf"<(?!/?\s*(?:{'|'.join(PAIRED_TAGS)})\s*>)/?[A-Za-z][^>\n]{{0,{_TAG}}}>",
    re.IGNORECASE,
)
HTML_ENTITY_RE = re.compile(r"&(#x[0-9A-Fa-f]+|#\d+|[A-Za-z]+);")
_HTML_NAMED = {"amp": "&", "lt": "<", "gt": ">", "quot": '"', "apos": "'", "nbsp": " "}

# --- Asides ------------------------------------------------------------------

# Stage asides. Runs after S1 (happy) becomes [happy], so a Fish paren tag
# survives. A digit means a phone number or code, so (555) stays. The space
# before the aside goes with it, so removal leaves a single gap.
_PARENS_RE = re.compile(rf"(?<![ \t])[ \t]*\([^)\d]{{0,{_ASIDE}}}\)")
_FW_PARENS_RE = re.compile(rf"（[^）\d]{{0,{_ASIDE}}}）")


def _edge_char(match: re.Match[str], *, end: bool, edge: _Edge) -> str:
    if end:
        nxt = match.string[match.end() : match.end() + 1]
        return nxt or edge[1][:1]
    if match.start():
        return match.string[match.start() - 1]
    return edge[0][-1:]


def _with_word_gap(match: re.Match[str], body: str, edge: _Edge) -> str:
    # A replacement must not glue to a word on either side of it.
    if _edge_char(match, end=False, edge=edge).isalnum():
        body = f" {body}"
    if _edge_char(match, end=True, edge=edge).isalnum():
        body = f"{body} "
    return body


def _keep_link_label(match: re.Match[str], edge: _Edge) -> str:
    return _with_word_gap(match, f"{match.group(1)}{match.group(2) or ''}", edge)


def _keep_image_alt(match: re.Match[str], edge: _Edge) -> str:
    return _with_word_gap(match, match.group(1), edge)


def _plain_md_link(match: re.Match[str], edge: _Edge) -> str:
    label = match.group(1).strip()
    if is_paren_cue(label):
        return match.group(0)
    return _with_word_gap(match, label, edge)


def _ref_link(match: re.Match[str], edge: _Edge) -> str:
    # A letter right before the bracket makes this an index (a[i][j]), even
    # when the chunk starts at the bracket and the letter is the neighbor.
    if _edge_char(match, end=False, edge=edge).isalnum():
        return match.group(0)
    label = match.group(1).strip()
    ref = match.group(2).strip()
    if _cue_stack(label, ref):
        return match.group(0)
    if is_paren_cue(label):
        return f"[{label}]"
    return _with_word_gap(match, label, edge)


def _cue_stack(label: str, ref: str) -> bool:
    """Say whether ``[label][ref]`` is two cues one after the other, not a reference link.

    A known cue on either side makes it a stack, so the layered form Fish documents, such as
    ``[mysterious][whispering]`` or ``[very excited][laughing]``, keeps both. S2 also takes
    free-form cues, and a reply that is spoken aloud has no markdown reference links to
    protect.
    """
    return is_paren_cue(ref) if ref else is_paren_cue(label)


def _spaced_ref(match: re.Match[str]) -> str:
    # [the docs][ref] is a reference link: the label is the words. A known cue after it means
    # the label is a cue too: [in a storytelling voice][calm].
    label, ref = match.group(1), match.group(2).strip()
    return match.group(0) if _cue_stack(label.strip(), ref) else label


def _unwrap_marks(text: str, edge: _Edge) -> str:
    # Emphasis marks go. Two or more between words are bold: "door**today" is two
    # words. One mark between words stays: 5*5 and fish_audio are single tokens.
    # A chunk's marks are read between its neighbours, so a closer that arrives alone
    # ("**Note:" then "** next") still closes, and an opener cut from its word ("**"
    # then "Note") still opens. A neighbour that is a mark could join a run across the
    # edge, so that side is left out.
    left = "" if any(ch in EMPHASIS_MARKS for ch in edge[0]) else edge[0]
    right = "" if edge[1] in EMPHASIS_MARKS else edge[1]
    out: list[str] = []
    last = 0
    for run_start, run_end in emphasis_runs(left + text + right):
        start = run_start - len(left)
        end = run_end - len(left)
        before = text[start - 1] if start else edge[0][-1:]
        after = text[end] if end < len(text) else edge[1][:1]
        out.append(text[last:start])
        if before.isalnum() and after.isalnum():
            out.append(text[start:end] if end - start == 1 else " ")
        last = end
    out.append(text[last:])
    return "".join(out)


def _markdown_subs(edge: _Edge) -> _Replacement:
    # Link text is kept and the URL is dropped. Parens run last, after S1 tags
    # have become brackets.
    return (
        (_MD_IMAGE_RE, partial(_keep_image_alt, edge=edge)),
        (_MD_LINK_RE, partial(_keep_link_label, edge=edge)),
        (_CLOSED_URL_PAREN_RE, r"\1"),
        (_OPEN_MD_LINK_RE, r"\1 "),
        (_OPEN_URL_PAREN_RE, ""),
        (_MD_AUTOLINK_RE, " "),
        (_URL_RE, " "),
        (_MD_PLAIN_LINK_RE, partial(_plain_md_link, edge=edge)),
        (_MD_BARE_REF_RE, partial(_ref_link, edge=edge)),
        (_PARENS_RE, ""),
        (_FW_PARENS_RE, " "),
    )


def _erase_spans(
    text: str,
    open_re: re.Pattern[str],
    close_for: Callable[[re.Match[str]], re.Pattern[str]],
) -> str:
    """Replace each opener-to-closer span with a space, scanning the text once.

    The first opener that has no closer ends the scan. A later opener cannot have
    one either, and a ``*_TAIL_RE`` pattern drops that unclosed tail afterwards.
    A lazy ``.*?`` pattern would rescan the rest of the text from every opener.
    """
    out: list[str] = []
    pos = 0
    while True:
        opener = open_re.search(text, pos)
        if opener is None:
            break
        closer = close_for(opener).search(text, opener.end())
        if closer is None:
            break
        out.append(text[pos : opener.start()])
        out.append(" ")
        pos = closer.end()
    out.append(text[pos:])
    return "".join(out)


def _replace(text: str, pairs: _Replacement) -> str:
    for pattern, repl in pairs:
        text = pattern.sub(repl, text)
    return text


def _line_sub(pattern: re.Pattern[str], repl: _Repl, text: str, *, line_start: bool) -> str:
    # A chunk that continues a line has no heading or bullet at index 0, but a
    # marker after a newline inside the chunk still is one.
    if line_start:
        return pattern.sub(repl, text)

    def keep_start(match: re.Match[str]) -> str:
        if match.start() == 0:
            return match.group(0)
        if callable(repl):
            return repl(match)
        return match.expand(repl)

    return pattern.sub(keep_start, text)


def html_char(match: re.Match[str]) -> str:
    """Decode one ``HTML_ENTITY_RE`` match to its character.

    Parameters
    ----------
    match : re.Match
        A match of ``HTML_ENTITY_RE``.

    Returns
    -------
    str
        The decoded character. A tab, newline, or carriage return becomes a
        space or newline, a non-breaking space becomes a space, and a control
        character or surrogate becomes empty. An unknown name is left as is.
    """
    body = match.group(1)
    named = _HTML_NAMED.get(body.lower())
    if named is not None:
        return named
    try:
        code = int("0" + body[1:], 0) if body[1:2].lower() == "x" else int(body[1:], 10)
        char = chr(code)
    except (ValueError, OverflowError):
        return match.group(0)
    # Whitespace controls are word breaks, so deleting them would join words.
    if char in "\t\n\r":
        return "\n" if char != "\t" else " "
    if char == "\u00a0":
        return " "
    # Another control, or a surrogate that UTF-8 cannot encode, is not speech.
    if ord(char) < 32 or 0xD800 <= ord(char) <= 0xDFFF:
        return ""
    return char


def _unwrap_edge_marks(text: str, *, line_start: bool, before: str, after: str) -> str:
    # A chunk of only emphasis marks: decide from its neighbors whether it is
    # an opener, a closer, or a literal operator such as "2*3".
    marks = EMPHASIS_MARKS
    prev = before[-1:]
    nxt = after[:1]
    # "]" closes an index, so a backtick after `a[i]` is still a closer, and so is a
    # mark after a word and a stop ("Note:" then "**").
    attached = (
        prev.isalnum() or prev == "]" or (prev in PUNCT_BEFORE_CLOSER and before[-2:-1].isalnum())
    )
    if text and all(ch in marks for ch in text):
        if len(text) == 1 and attached and nxt.isalnum():
            return text
        if attached and nxt.isalnum():
            return " "
        if nxt.isalnum() and not attached:
            return ""
        if attached and not nxt.isalnum():
            return ""
        if line_start and not prev.isalnum() and nxt.isspace():
            return ""
        return text
    # A closer plus the word space after "]": drop one mark only. "~~" and
    # "```" stay, so a strike and a fence are still one span.
    if (
        attached
        and text[:1] in marks
        and text[1:2] not in marks
        and text[1:2]
        and not text[1:2].isalnum()
    ):
        return text[1:]
    return text


def _strip_marks(text: str, *, line_start: bool, edge: _Edge, paired_tags: bool) -> str:
    # Entities decode first, so "&lt;br&gt;" is handled as the tag it spells.
    stripped = HTML_ENTITY_RE.sub(html_char, text)
    stripped = blank_table_separators(stripped, line_start=line_start)
    stripped = flatten_table_rows(stripped, line_start=line_start)
    stripped = _MD_STRIKE_RE.sub(" ", stripped)
    stripped = _line_sub(_MD_FOOTNOTE_DEF_RE, "", stripped, line_start=line_start)
    stripped = _MD_FOOTNOTE_RE.sub(" ", stripped)
    stripped = _MD_REF_LINK_RE.sub(_spaced_ref, stripped)
    stripped = _line_sub(_MD_REF_DEF_RE, "", stripped, line_start=line_start)
    stripped = _MD_BREAK_RE.sub(" ", stripped)
    stripped = (_MD_HTML_PAIRED_RE if paired_tags else _MD_HTML_RE).sub("", stripped)
    stripped = _line_sub(_MD_LIST_RE, "", stripped, line_start=line_start)
    stripped = _line_sub(_MD_TASK_RE, "", stripped, line_start=line_start)
    stripped = _line_sub(_MD_RULE_RE, "", stripped, line_start=line_start)
    stripped = _line_sub(_MD_QUOTE_RE, "", stripped, line_start=line_start)
    return _unwrap_marks(stripped, edge)


def _strip_markdownish(text: str, *, line_start: bool, edge: _Edge, paired_tags: bool) -> str:
    cleaned = rewrite_s1_parens(text)
    cleaned = _line_sub(_MD_HEADING_RE, "", cleaned, line_start=line_start)
    cleaned = _replace(cleaned, _markdown_subs(edge))
    # <|token|> spans are kept verbatim (phonemes). Only the text between them
    # is stripped, and only the first piece can be at the start of a line.
    parts: list[str] = []
    last = 0
    for m in ANGLE_TOKEN_RE.finditer(cleaned):
        parts.append(
            _strip_marks(
                cleaned[last : m.start()],
                line_start=line_start and last == 0,
                edge=edge,
                paired_tags=paired_tags,
            )
        )
        parts.append(m.group(0))
        last = m.end()
    parts.append(
        _strip_marks(
            cleaned[last:], line_start=line_start and last == 0, edge=edge, paired_tags=paired_tags
        )
    )
    return "".join(parts)


def _tidy_breaks(text: str, *, before: str = "", after: str = "") -> str:
    text = collapse_space_before_stop(text)
    text = BREAKS_RE.sub("\n\n", text)
    if not before and not after:
        return text.strip()
    # A chunk that has a neighbor keeps the one edge space a replacement
    # inserted, or the next word would join. Spaces strip; a decoded line
    # break stays.
    lead = text[:1] == " "
    trail = text[-1:] == " "
    body = text.strip(" ")
    if not body and (lead or trail):
        return " "
    if lead and body[:1] != " ":
        body = f" {body}"
    if trail and not body.endswith(" "):
        body = f"{body} "
    return body


def unclosed_span_start(text: str, open_ch: str, close_ch: str) -> int | None:
    """Return where the outermost unclosed span starts.

    Parameters
    ----------
    text : str
        Text that may contain nested pairs of ``open_ch`` and ``close_ch``.
    open_ch : str
        One opening character.
    close_ch : str
        The matching closing character.

    Returns
    -------
    int or None
        Index of the opener that never closed. None when every pair closes.
    """
    # Streaming calls this on every token, so skip text without the opener and
    # visit only the two bracket characters, not every character.
    if open_ch not in text:
        return None
    depth = 0
    start: int | None = None
    for match in _pair_chars(open_ch, close_ch).finditer(text):
        if match.group() == open_ch:
            if depth == 0:
                start = match.start()
            depth += 1
        elif depth:
            depth -= 1
            if depth == 0:
                start = None
    return start


@cache
def _pair_chars(open_ch: str, close_ch: str) -> re.Pattern[str]:
    return re.compile(f"[{re.escape(open_ch)}{re.escape(close_ch)}]")


def _drop_unclosed(
    text: str,
    open_ch: str,
    close_ch: str,
    *,
    keep_digit: bool,
    continued: bool,
) -> str:
    # A cutoff never sends the closer, so the unfinished tail would be spoken.
    start = unclosed_span_start(text, open_ch, close_ch)
    if start is None:
        return text
    tail = text[start:]
    # A digit means a phone number or code, which stays.
    if keep_digit and any(ch.isdigit() for ch in tail):
        return text
    inner = tail[1:].strip()
    # An unclosed paren that opens the reply and runs four or more words is
    # the reply itself. A cutoff after other words ("Hello (she smiles") is an aside.
    if not continued and not text[:start].strip() and len(inner.split()) >= 4:
        return inner
    return text[:start]


def _unwrap_spoken_paren(text: str, *, continued: bool) -> str:
    # A reply wholly wrapped in one pair of parens with four or more words is
    # speech, not a stage note. A short aside such as "(she smiles.)" still goes.
    if continued:
        return text
    stripped = text.strip()
    if len(stripped) < 2:
        return text
    open_ch = stripped[0]
    close_ch = stripped[-1]
    if (open_ch, close_ch) not in (("(", ")"), ("（", "）")):
        return text
    inner = stripped[1:-1].strip()
    if open_ch in inner or close_ch in inner or any(ch.isdigit() for ch in inner):
        return text
    if len(inner.split()) < 4:
        return text
    return inner


def scrub_tts(
    text: str,
    *,
    line_start: bool = True,
    continued: bool = False,
    before: str = "",
    after: str = "",
    paired_tags: bool = False,
) -> str:
    """Strip thoughts, markdown, and stage markup. Keep Fish cues.

    Parameters
    ----------
    text : str
        One reply, or one stable chunk of a streamed reply.
    line_start : bool, optional
        True when ``text`` begins a line. Default True, the whole-string call.
        A mid-line star is not a bullet.
    continued : bool, optional
        True when text was already sent before this chunk. Default False.
        A leading parenthesis is then an aside, not the whole reply.
    before : str, optional
        Text already spoken before this chunk. Only its last two characters
        are read: a mark after a word and a stop (``Note:`` then ``**``) closes
        emphasis. Default empty.
    after : str, optional
        Text still held after this chunk. Only its first character is read.
        Default empty.
    paired_tags : bool, optional
        True for a model that takes paired tags around words (``takes_paired_tags``).
        ``<emphasis>``, ``<soft>``, ``<fast>``, ``<slow>``, ``<stress>``, ``<forceful>`` and
        ``<whisper>`` are then kept. Default False, which removes them as markup.

    Returns
    -------
    str
        Spoken text. With no neighbors the result is stripped. With a
        neighbor, one edge space a replacement inserted is kept.

    Notes
    -----
    A streaming caller passes what came before and after as arguments
    (``before``, ``after``, ``continued``). Neighbor state never travels in a
    context variable, so a call has no hidden input.

    Examples
    --------
    >>> scrub_tts("**Hello** there!")
    'Hello there!'
    >>> scrub_tts("The bus is <emphasis>late</emphasis>, <b>again</b>.", paired_tags=True)
    'The bus is <emphasis>late</emphasis>, again.'
    """
    if not text:
        return ""
    edge = (before[-2:], after[:1])
    text = _unwrap_edge_marks(text, line_start=line_start, before=before, after=after)
    if not text:
        return ""
    cleaned = _unwrap_spoken_paren(plain_breaks(text), continued=continued)
    cleaned = _erase_spans(cleaned, THOUGHT_OPEN_RE, lambda _opener: THOUGHT_CLOSE_RE)
    cleaned = _replace(cleaned, _TTS_ERASE)
    cleaned = _THOUGHT_TAIL_RE.sub("", cleaned)
    cleaned = _erase_spans(cleaned, _FENCE_OPEN_RE, lambda opener: _FENCE_CLOSERS[opener.group(0)])
    cleaned = _FENCE_TAIL_RE.sub("", cleaned)
    # Blocks run after fences, so a <!-- or <script> inside a code block does
    # not eat the reply. Script runs before comments, so a comment inside a
    # script does not either.
    cleaned = _erase_spans(
        cleaned,
        HTML_BLOCK_OPEN_RE,
        lambda opener: _HTML_BLOCK_CLOSERS[opener.group(1).lower()],
    )
    cleaned = _HTML_BLOCK_TAIL_RE.sub("", cleaned)
    cleaned = _erase_spans(cleaned, _HTML_COMMENT_OPEN_RE, lambda _opener: _HTML_COMMENT_CLOSE_RE)
    cleaned = _HTML_COMMENT_TAIL_RE.sub("", cleaned)
    cleaned = _strip_markdownish(cleaned, line_start=line_start, edge=edge, paired_tags=paired_tags)
    cleaned = _drop_unclosed(cleaned, "(", ")", keep_digit=True, continued=continued)
    cleaned = _drop_unclosed(cleaned, "（", "）", keep_digit=True, continued=continued)
    cleaned = _drop_unclosed(cleaned, "[", "]", keep_digit=False, continued=continued)
    # Trailing spaces before a newline go; the newlines stay.
    cleaned = strip_space_before_newline(cleaned)
    # A lone surrogate cannot be encoded as UTF-8, and httpx would fail the request.
    return utf8_text(_tidy_breaks(cleaned, before=before, after=after))
