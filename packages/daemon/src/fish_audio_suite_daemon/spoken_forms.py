"""Say file paths, code names, flags and file names the way a person reads them aloud.

A reply bound for speech often names ``src/fish_voice/cli.py``, ``speak_stream`` or
``--dry-run``. Read as written, Fish spells the marks or runs the words together. ``spoken``
rewrites only tokens that are plainly code and leaves prose alone: ``and/or``, ``e.g.``,
``well-known``, ``3.12`` and a word in capitals stay as they are. Links, Fish cues, tags and
fenced code are not touched; scrubbing them is ``scrub_tts``'s job, later.

The rewrite works one whitespace-separated token at a time, so a stream can be rewritten
piece by piece as long as no token is cut in two (``SpokenStream``).
"""

from __future__ import annotations

import re
from typing import Final

__all__ = [
    "SpokenStream",
    "spoken_form",
]

# Regions passed through as written: fenced code (scrub drops it), links and addresses
# (scrub turns them into labels), tags and bracketed cues.
_KEEP_RE: Final = re.compile(
    r"```.*?(?:```|\Z)"
    r"|~~~.*?(?:~~~|\Z)"
    r"|\]\([^)\s]*\)"
    r"|<[^<>\n]{0,300}>"
    r"|\[[^\[\]\n]{0,200}\]"
    # Anchored at a token's start, so a long token is scanned once, not from every character.
    r"|(?<!\S)\S*(?:://|www\.|@)\S*",
    re.DOTALL | re.IGNORECASE,
)
_TOKEN_RE: Final = re.compile(r"\S+")
_FENCE_MARK_RE: Final = re.compile(r"```|~~~")
# Where a stream may cut: after whitespace, or after a stop or comma in text written without
# spaces (Chinese, Japanese), which a path never contains.
_BREAK_RE: Final = re.compile(r"[\s\u3001\u3002\uff01\uff0c\uff1f\uff1b\uff1a]")
_MAX_HELD: Final = 256
# Marks around a token that are punctuation, not part of the name. A trailing stop is the
# sentence's. A backtick is kept apart too, and marks the token as code.
_LEAD_RE: Final = re.compile("^[(\"'\u201c\u2018`*]+")
_TRAIL_MARKS: Final = ")\"'\u201d\u2019`*.,;:!?"

_WORD = r"[A-Za-z][A-Za-z0-9]*"
_SNAKE_RE: Final = re.compile(rf"^_*{_WORD}(?:_+[A-Za-z0-9]+)+_*$")
_DUNDER_RE: Final = re.compile(r"^__([a-z][a-z0-9]*)__$")
# Lower then upper inside a word: speakStream, VoiceEngine, HTTPServer, macOS.
_CAMEL_PART_RE: Final = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")
# Each hump is one capital and what follows it, so a run of capitals splits only one way.
_CAMEL_RE: Final = re.compile(r"^[A-Za-z][a-z0-9]*(?:[A-Z][a-z0-9]*)+$")
_FLAG_RE: Final = re.compile(r"^(--?)([A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*)$")
_ENV_ASSIGN_RE: Final = re.compile(r"^([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*)=(\S+)$")
_DOTTED_RE: Final = re.compile(rf"^{_WORD}(?:_\w+)?(?:\.[A-Za-z_]\w*)+$")
_DOTFILE_RE: Final = re.compile(r"^\.[A-Za-z][\w.-]*$")
_SEGMENT_RE: Final = re.compile(r"^[\w.@+-]*$")

# How a file extension or domain ending is said. Letters spaced apart are read as letters.
_EXTENSIONS: Final = {
    "py": "pie",
    "pyi": "pie eye",
    "js": "J S",
    "mjs": "M J S",
    "cjs": "C J S",
    "ts": "T S",
    "tsx": "T S X",
    "jsx": "J S X",
    "json": "jason",
    "jsonl": "jason L",
    "md": "M D",
    "mdx": "M D X",
    "toml": "toml",
    "yaml": "yaml",
    "yml": "yaml",
    "sh": "S H",
    "bash": "bash",
    "zsh": "Z S H",
    "fish": "fish",
    "txt": "text",
    "rs": "R S",
    "go": "go",
    "rb": "R B",
    "java": "java",
    "kt": "K T",
    "c": "C",
    "h": "H",
    "cpp": "C P P",
    "hpp": "H P P",
    "cs": "C S",
    "swift": "swift",
    "html": "H T M L",
    "css": "C S S",
    "scss": "S C S S",
    "svg": "S V G",
    "png": "P N G",
    "jpg": "J peg",
    "jpeg": "J peg",
    "gif": "gif",
    "wav": "wave",
    "mp3": "M P 3",
    "pcm": "P C M",
    "pdf": "P D F",
    "csv": "C S V",
    "sql": "sequel",
    "db": "D B",
    "lock": "lock",
    "log": "log",
    "env": "env",
    "ini": "ini",
    "cfg": "config",
    "conf": "conf",
    "nix": "nix",
    "xml": "X M L",
    "ipynb": "notebook",
    "dockerfile": "dockerfile",
    "service": "service",
    "plist": "P list",
    "exe": "exe",
    "dll": "D L L",
    "so": "S O",
    "whl": "wheel",
    "gz": "G Z",
    "tar": "tar",
    "zip": "zip",
    "com": "com",
    "org": "org",
    "net": "net",
    "io": "I O",
    "dev": "dev",
    "ai": "A I",
    "app": "app",
    "audio": "audio",
}
# A path longer than this many parts is said as its last part, "in", and the folder.
_MAX_PATH_PARTS: Final = 3


def _letters(word: str) -> str:
    # A short word in capitals (API, VAD, STT) is said letter by letter, so it stays as it is.
    # A longer one (FISH, VOICE) is a word.
    if word.isupper() and len(word) > 3:
        return word.lower()
    return word


def _split_camel(word: str) -> list[str] | None:
    if not _CAMEL_RE.match(word) or word.startswith(("Mc", "Mac")):
        return None
    parts = _CAMEL_PART_RE.findall(word)
    # One part is not camel case. "iPhone" and "eBay" start with one letter: a brand.
    if len(parts) < 2 or len(parts[0]) < 2:
        return None
    return parts


def _name(word: str) -> str:
    """Say one name with no dots or slashes in it: snake, kebab or camel case."""
    dunder = _DUNDER_RE.match(word)
    if dunder:
        return f"dunder {dunder.group(1)}"
    pieces = [p for p in re.split(r"[_-]+", word) if p]
    said: list[str] = []
    for piece in pieces:
        camel = _split_camel(piece)
        said.extend(camel or [_letters(piece)])
    return " ".join(said) or word


def _file(segment: str) -> str:
    """Say a file or folder name: a dotfile, a name with an extension, or a plain name."""
    if segment in {".", ".."}:
        return "dot" if segment == "." else "dot dot"
    lead = ""
    if segment.startswith(".") and len(segment) > 1:
        lead, segment = "dot ", segment[1:]
    parts = segment.split(".")
    if len(parts) == 1:
        return lead + _name(segment)
    said = [_name(p) for p in parts[:-1] if p]
    last = parts[-1]
    said.append(_EXTENSIONS.get(last.lower(), _name(last)) if last else "")
    return lead + " dot ".join(s for s in said if s)


def _is_path(token: str) -> bool:
    if "/" not in token or "//" in token.strip("/"):
        return False
    parts = [p for p in token.removeprefix("~/").split("/") if p]
    if not parts or not all(_SEGMENT_RE.match(p) for p in parts):
        return False
    if all(p.replace(".", "").isdigit() for p in parts):  # 1/2, 12/13/2026
        return False
    if token.startswith(("/", "~/", "./", "../")) or token.endswith("/"):
        return any(c.isalpha() for c in token)
    if len(parts) >= 3:
        return True
    # One slash between words is prose ("and/or", "TCP/IP") unless the end names a file.
    return len(parts) == 2 and _has_extension(parts[-1])


def _has_extension(segment: str) -> bool:
    stem, dot, ext = segment.rpartition(".")
    return bool(dot and stem.strip(".") and ext.lower() in _EXTENSIONS)


def _path(token: str) -> str:
    lead = ""
    rest = token
    if rest.startswith("~/"):
        lead, rest = "home ", rest[2:]
    elif rest.startswith("./"):
        rest = rest[2:]
    elif rest.startswith("/"):
        rest = rest.lstrip("/")
        # One part after a slash is a command such as /fish, said "slash fish".
        if "/" not in rest.rstrip("/") and not _has_extension(rest):
            return f"slash {_file(rest.rstrip('/'))}"
    parts = [p for p in rest.split("/") if p]
    said = [_file(p) for p in parts]
    if len(said) > _MAX_PATH_PARTS:
        return f"{said[-1]}, in {said[-2]}"
    return lead + " slash ".join(said)


def _word(core: str, *, code: bool) -> str | None:
    """Say one token, or return None to leave it as written."""
    if not core or not any(c.isalpha() for c in core):
        return None
    # A setting first: in PATTERN=foo() the parentheses belong to the value.
    env = _ENV_ASSIGN_RE.match(core)
    if env:
        return f"{_name(env.group(1))} equals {env.group(2)}"
    call = core.endswith("()")
    if call:
        core = core[:-2]
        code = True
        if not core:
            return None
    if _is_path(core):
        return _path(core)
    flag = _FLAG_RE.match(core)
    if flag and (flag.group(1) == "--" or len(flag.group(2)) <= 2 or code):
        dashes = "dash dash" if flag.group(1) == "--" else "dash"
        return f"{dashes} {_name(flag.group(2))}"
    if _DOTFILE_RE.match(core):
        return _file(core)
    if "." in core and _has_extension(core) and _SEGMENT_RE.match(core):
        return _file(core)
    # Letters with dots between them are an abbreviation (a.k.a., i.e.), not a name.
    if all(len(p) <= 1 for p in core.split(".")):
        return None
    if _DOTTED_RE.match(core) and (code or core.count(".") >= 2 or _codey(core)):
        return " dot ".join(_name(p) for p in core.split("."))
    if _SNAKE_RE.match(core) or (core.startswith("__") and _DUNDER_RE.match(core)):
        return _name(core)
    if _split_camel(core):
        return _name(core)
    return _name(core) if call else None


def _codey(dotted: str) -> bool:
    # A dotted name with a snake or camel part is code: engine.speak_stream, os.getenv.
    return any("_" in p or _split_camel(p) for p in dotted.split("."))


def _token(match: re.Match[str]) -> str:
    token = match.group(0)
    lead_m = _LEAD_RE.match(token)
    lead = lead_m.group(0) if lead_m else ""
    body = token[len(lead) :]
    # rstrip scans the run once; a search for "[marks]+$" retries from each mark in it.
    core = body.rstrip(_TRAIL_MARKS)
    trail = body[len(core) :]
    # "speak()" ends in marks the trail took: give the call's parentheses back.
    if trail.startswith(")") and core.endswith("("):
        core, trail = core + ")", trail[1:]
    code = "`" in lead or "`" in trail
    said = _word(core, code=code)
    if said is None:
        return token
    # The backticks were only there to mark code; the words need no marks. A fence's run of
    # them stays, or the fence would never close.
    return _unmark(lead) + said + _unmark(trail)


def _unmark(marks: str) -> str:
    return marks if "``" in marks else marks.replace("`", "")


def _rewrite(text: str) -> str:
    return _TOKEN_RE.sub(_token, text)


def spoken_form(text: str) -> str:
    """Rewrite the code in ``text`` the way a person says it aloud.

    Parameters
    ----------
    text : str
        Reply text, markdown and all.

    Returns
    -------
    str
        The same text with paths, file names, code names, flags and ``NAME=value`` settings
        spelled out as words. Everything else, links and fenced code included, is unchanged.

    Examples
    --------
    >>> spoken_form("Edit packages/daemon/src/fish_audio_suite_daemon/service.py next.")
    'Edit service dot pie, in fish audio suite daemon next.'
    >>> spoken_form("Call `speak_stream()` with --dry-run.")
    'Call speak stream with dash dash dry run.'
    >>> spoken_form("Read the docs and/or the README.md, e.g. tomorrow.")
    'Read the docs and/or the readme dot M D, e.g. tomorrow.'
    """
    out: list[str] = []
    last = 0
    for keep in _KEEP_RE.finditer(text):
        out.append(_rewrite(text[last : keep.start()]))
        out.append(keep.group(0))
        last = keep.end()
    out.append(_rewrite(text[last:]))
    return "".join(out)


def _last_break(text: str) -> int:
    # Searching backwards from the end visits only the held tail, not the whole text.
    for i in range(len(text) - 1, max(-1, len(text) - _MAX_HELD - 2), -1):
        if _BREAK_RE.match(text[i]):
            return i + 1
    return 0


class SpokenStream:
    """Rewrite a reply that arrives in pieces, never cutting a token in two.

    ``feed`` returns the rewritten text up to the last whitespace and holds the rest, which
    may be the first half of a path. ``finish`` returns what is held.
    """

    def __init__(self) -> None:
        self._held = ""
        self._fence: str | None = None  # the fence the released text is inside, if any

    def feed(self, piece: str) -> str:
        """Take the next piece and return what can be said now (possibly empty)."""
        text = self._held + piece
        cut = _last_break(text)
        # A run with no break that is longer than any path is not one: say it now.
        if len(text) - cut > _MAX_HELD:
            cut = len(text)
        self._held = text[cut:]
        return self._say(text[:cut]) if cut else ""

    def finish(self) -> str:
        """Return the held text, rewritten. The stream is empty afterwards."""
        text, self._held = self._held, ""
        said = self._say(text) if text else ""
        self._fence = None
        return said

    def _say(self, text: str) -> str:
        # A fence can open in one piece and close pieces later. Its code passes through as
        # written, as it does in a whole reply. A fence mark is never cut in two: it has no
        # whitespace in it, so it is held whole.
        out: list[str] = []
        pos = 0
        while pos < len(text):
            mark = _FENCE_MARK_RE.search(text, pos)
            if self._fence is not None:
                while mark is not None and mark.group() != self._fence:
                    mark = _FENCE_MARK_RE.search(text, mark.end())
                end = len(text) if mark is None else mark.end()
                out.append(text[pos:end])
                self._fence = None if mark is not None else self._fence
                pos = end
                continue
            end = len(text) if mark is None else mark.start()
            out.append(spoken_form(text[pos:end]))
            if mark is not None:
                out.append(mark.group())
                self._fence = mark.group()
                end = mark.end()
            pos = end
        return "".join(out)
