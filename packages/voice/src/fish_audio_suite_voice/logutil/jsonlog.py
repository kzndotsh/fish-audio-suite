"""Each log line as one JSON object, for scripts: the run's ``.jsonl`` beside its ``.log``.

A line ``tts.first_audio 1035ms after tts.start (40960 bytes)`` becomes::

    {
        "ts": 1796580713.766,
        "session": "a1b2c3",
        "turn": 2,
        "turn_s": 0.53,
        "trace": "4bf9…",
        "tag": "tts",
        "event": "tts.first_audio",
        "text": "first_audio 1035ms after tts.start (40960 bytes)",
        "fields": {},
    }

and ``proc.sample cpu=12% over 5.0s rss=210MB`` gets ``"fields": {"cpu_pct": 12,
"rss_mb": 210}``: every ``key=value`` in the text whose value is a number, with its unit
(``ms``, ``s``, ``MB``, ``kB``, ``%``) moved into the key, so DuckDB or pandas read the
numbers without parsing prose.
"""

from __future__ import annotations

import re
import time
from typing import Any, Final

from fish_audio_suite_voice.logutil.format import turn_context

__all__ = [
    "json_record",
    "line_fields",
]

# key=value, the value up to a space, a comma or a closing bracket.
_PAIR: Final = re.compile(r"(?<![\w.])([a-z][\w.]*)=([^\s,\]\)]+)")
_NUMBER: Final = re.compile(r"^(-?\d+(?:\.\d+)?(?:e[-+]?\d+)?)(ms|s|MB|kB|%|chars)?$")
_UNIT_KEY: Final = {
    "ms": "_ms",
    "s": "_s",
    "MB": "_mb",
    "kB": "_kb",
    "%": "_pct",
    "chars": "_chars",
}
_WORDS: Final = frozenset({"true", "false"})


def line_fields(text: str) -> dict[str, Any]:
    """Return the ``key=value`` pairs of a log line, numbers as numbers.

    Parameters
    ----------
    text : str
        The line without its tag.

    Returns
    -------
    dict
        A number's unit goes into its key: ``asr=833ms`` is ``{"asr_ms": 833}``. A value
        that is not a number is kept as text, and ``True``/``False`` as booleans. A key
        seen twice keeps its first value.

    Examples
    --------
    >>> line_fields("cpu=12% over 5.0s rss=210MB threads=9 reason=eot ok=True")
    {'cpu_pct': 12, 'rss_mb': 210, 'threads': 9, 'reason': 'eot', 'ok': True}
    >>> line_fields("cooldown=1e-05s")
    {'cooldown_s': 1e-05}
    """
    fields: dict[str, Any] = {}
    for key, raw in _PAIR.findall(text):
        value: Any = raw.strip("'\"")
        number = _NUMBER.match(value)
        if number:
            digits, unit = number.groups()
            name = key + _UNIT_KEY.get(unit or "", "")
            value = int(digits) if digits.lstrip("-").isdigit() else float(digits)
        else:
            name = key
            if value.lower() in _WORDS:
                value = value.lower() == "true"
        fields.setdefault(name, value)
    return fields


def json_record(tag: str, body: str, session: str, when: float | None = None) -> dict[str, Any]:
    """Build the JSON object for one log line.

    Parameters
    ----------
    tag : str
        The tag column, such as ``tts``.
    body : str
        The rest of the line.
    session : str
        The run's id, the same on every line.
    when : float or None, optional
        The line's time in seconds since the epoch. Now when omitted.

    Returns
    -------
    dict
        ``ts``, ``session``, ``turn``, ``turn_s``, ``trace``, ``tag``, ``event``, ``text``
        and ``fields``. ``event`` is ``tag.name`` when the line starts with a name
        (``tts.first_audio``), else the tag alone.
    """
    turn, turn_s, trace = turn_context()
    first = body.split(" ", 1)[0]
    event = f"{tag}.{first}" if first.replace("_", "").isalnum() else tag
    return {
        "ts": round(when if when is not None else time.time(), 3),
        "session": session,
        "turn": turn,
        "turn_s": None if turn_s is None else round(turn_s, 3),
        "trace": trace,
        "tag": tag,
        "event": event,
        "text": body,
        "fields": line_fields(body),
    }
