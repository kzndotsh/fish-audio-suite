r"""Compare turn handoff across sessions run under different settings, from their JSON logs.

`fish-voice` writes each run's log twice when `FISH_VOICE_LOG_DIR` is set: the text `.log`
and a `.jsonl` with one object per line. This reads the `.jsonl` files, groups the
sessions by the settings their `session.settings` line records (recogniser, early end of
turn and early speech, cooldown, bleed delays, whether echo cancellation loaded, barge
judge, TTS model and streaming, output latency), and prints one row per group:

- turns, and the turn gap (`e2e`: from your last word until the reply is heard), median,
  nearest-rank p90 and range;
- the end-of-turn delay (`eou_delay`: last word until the turn was confirmed), p50;
- the model's time to first token after the turn was confirmed (`llm_ttft`), p50;
- barge-in: how often the gate tripped, how many trips the judge took for a turn, and
  how many it let the reply go on (a trip on something that was not speech).

    uv run python scripts/turn_report.py                     # logs/*.jsonl in the repo root
    uv run python scripts/turn_report.py logs/fish-voice-2026120*.jsonl
    uv run python scripts/turn_report.py --sessions          # one row per session too

With no paths it reads `logs/*.jsonl` under the repository root, not `FISH_VOICE_LOG_DIR`;
pass the files of any other folder. It reads files only. A session with no `session.settings` line (older logs) is grouped
under `unknown`.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parent.parent
# The settings that decide how fast a turn hands off, in the order a row names them.
SETTINGS = (
    "stt",
    "eager_threshold",
    "eager_tts",
    "eager_play",
    "aec",
    "cooldown_s",
    "bleed_delay_s",
    "aec_bleed_delay_s",
    "barge_judge",
    "tts_model",
    "stream_tts",
    "output_latency",
)


@dataclass
class Session:
    """What one log recorded: its settings and each turn's figures."""

    name: str
    settings: dict[str, Any] = field(default_factory=dict)
    e2e: list[float] = field(default_factory=list)
    eou: list[float] = field(default_factory=list)
    ttft: list[float] = field(default_factory=list)
    trips: int = 0
    judged_turn: int = 0
    went_on: int = 0

    @property
    def key(self) -> str:
        """The settings that group sessions, or ``unknown`` for a log that has none."""
        if not self.settings:
            return "unknown"
        return " ".join(f"{name}={self.settings.get(name, '?')}" for name in SETTINGS)


def read_session(path: Path) -> Session:
    """Read one ``.jsonl`` log. A line that is not JSON is skipped.

    Parameters
    ----------
    path : Path
        The log.

    Returns
    -------
    Session
        Its settings and per-turn figures.
    """
    session = Session(path.stem)
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        line_record = cast("dict[str, Any]", record)
        event = line_record.get("event")
        raw = line_record.get("fields")
        fields = cast("dict[str, Any]", raw) if isinstance(raw, dict) else {}
        match event:
            case "session.settings":
                session.settings = fields
            case "turn.metrics":
                for name, into in (
                    ("e2e_ms", session.e2e),
                    ("eou_delay_ms", session.eou),
                    ("llm_ttft_ms", session.ttft),
                ):
                    value = fields.get(name)
                    if isinstance(value, int | float):
                        into.append(float(value))
            case "barge.interrupt":
                session.trips += 1
            case "barge.judged":
                session.judged_turn += 1
            case "barge.go_on":
                session.went_on += 1
            case _:
                pass
    return session


def _pct(values: Sequence[float], fraction: float) -> str:
    """Nearest rank: the smallest value with at least ``fraction`` of the values at or below it."""
    if not values:
        return "-"
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return f"{ordered[index] / 1000:.2f}s"


def _range(values: Sequence[float]) -> str:
    return f"{min(values) / 1000:.2f}-{max(values) / 1000:.2f}s" if values else "-"


def _median(values: Sequence[float]) -> str:
    return f"{statistics.median(values) / 1000:.2f}s" if values else "-"


def _row(label: str, sessions: Iterable[Session]) -> list[str]:
    group = list(sessions)
    e2e = [v for s in group for v in s.e2e]
    return [
        label,
        str(len(group)),
        str(len(e2e)),
        _median(e2e),
        _pct(e2e, 0.9),
        _range(e2e),
        _median([v for s in group for v in s.eou]),
        _median([v for s in group for v in s.ttft]),
        str(sum(s.trips for s in group)),
        str(sum(s.judged_turn for s in group)),
        str(sum(s.went_on for s in group)),
    ]


HEADER = [
    "settings",
    "sessions",
    "turns",
    "turn gap p50",
    "p90",
    "range",
    "eou p50",
    "ttft p50",
    "barge trips",
    "judged turn",
    "went on",
]


def table(rows: Sequence[Sequence[str]]) -> str:
    """Render rows as a Markdown table.

    Parameters
    ----------
    rows : sequence of sequence of str
        The rows, without the header.

    Returns
    -------
    str
        The table.
    """
    lines = ["| " + " | ".join(HEADER) + " |", "|" + "---|" * len(HEADER)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run from the command line.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Arguments, without the program name.

    Returns
    -------
    int
        0, or 2 when no log was found.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("logs", nargs="*", type=Path, help="default: logs/*.jsonl")
    parser.add_argument("--sessions", action="store_true", help="also one row per session")
    args = parser.parse_args(argv)
    paths = args.logs or sorted((ROOT / "logs").glob("*.jsonl"))
    if not paths:
        print("No .jsonl logs found. Set FISH_VOICE_LOG_DIR and run a session.", file=sys.stderr)
        return 2
    sessions = [read_session(path) for path in paths]
    groups: dict[str, list[Session]] = defaultdict(list)
    for session in sessions:
        groups[session.key].append(session)
    print(table([_row(key, group) for key, group in sorted(groups.items())]))
    if args.sessions:
        print()
        print(table([_row(f"{s.name} ({s.key})", [s]) for s in sessions]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
