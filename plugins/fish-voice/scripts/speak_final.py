"""Stop hook: read the last answer of the turn aloud, when the plugin's speak_mode is "final".

Claude Code passes the hook's input as JSON on stdin; ``last_assistant_message`` is the answer.
The text is made speakable (code, tables and links are not read out), cut at a sentence end,
and handed to ``fish-voice-daemon say --final`` with the hook's ``session_id``: the daemon
leaves it out when that session already spoke or conversed during the turn, so nothing is said
twice. The script always exits 0 and never raises: a hook that reads aloud must not be able to
fail or hold up Claude Code. It runs as an async hook.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

MAX_CHARS = 500
ON_SCREEN = "The details are on screen."
DAEMON = Path(__file__).with_name("fish-voice-daemon.sh")

_FENCE = re.compile(r"```.*?(?:```|\Z)", re.DOTALL)
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_MARKS = re.compile(
    r"(`+)[^`][\s\S]*?(?<!`)\1(?!`)|\*|~(?!/)|(?<!\w)_+(?=[^\W_])|(?<=[^\W_])_+(?!\w)"
)
_TILDE_FENCE = re.compile(r"~{3,}")
_URL = re.compile(r"https?://\S+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s")


def speakable(message: str) -> str:
    """Turn a markdown answer into something worth hearing.

    Parameters
    ----------
    message : str
        The assistant's reply.

    Returns
    -------
    str
        Plain sentences, at most about ``MAX_CHARS`` long, with a short mention in place of
        code blocks and tables. Empty when nothing is worth saying.
    """
    on_screen = bool(_FENCE.search(message))
    text = _FENCE.sub(" ", message)
    lines: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("|"):  # a table row
            on_screen = True
            continue
        lines.append(re.sub(r"^(?:#{1,6}|[-*+]|\d+[.)]|>)\s+", "", line))
    text = _LINK.sub(r"\1", " ".join(lines))
    text = _URL.sub("a link", text)
    # As the mod does: inline code keeps its backticks, which tell the daemon it is code, and
    # an underscore inside a word is part of a name (speak_stream), so only edge ones go.
    # A home path keeps its ~, and a ~~~ inside inline code goes, as it would read as a fence.
    text = _MARKS.sub(lambda m: _TILDE_FENCE.sub("", m[0]) if m[0].startswith("`") else "", text)
    text = " ".join(text.split())
    if len(text) > MAX_CHARS:
        text = _cut(text)
        on_screen = True
    if on_screen and text:
        text = f"{text} {ON_SCREEN}"
    return text


def _cut(text: str) -> str:
    cut = text[:MAX_CHARS]
    ends = [m.start() for m in _SENTENCE_END.finditer(cut)]
    return cut[: ends[-1]] if ends else cut.rsplit(" ", 1)[0]


def main() -> int:
    """Read the hook input and speak the answer.

    Returns
    -------
    int
        Always 0.
    """
    with contextlib.suppress(Exception):  # a hook must not fail, whatever goes wrong
        if os.environ.get("CLAUDE_PLUGIN_OPTION_SPEAK_MODE") != "final":
            return 0
        event = json.load(sys.stdin)
        text = speakable(str(event.get("last_assistant_message") or ""))
        if text:
            runner = os.environ.get("FISH_VOICE_DAEMON_SH") or str(DAEMON)
            session = event.get("session_id")
            named = ["--session", session] if isinstance(session, str) and session else []
            subprocess.run(  # noqa: S603 - sh and a script of this plugin
                ["sh", runner, "say", "--final", *named, "--", text],  # noqa: S607
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=120,
                check=False,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
