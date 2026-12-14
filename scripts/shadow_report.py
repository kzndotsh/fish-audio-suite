r"""Score the shadow end-of-turn judges against how turns really ended, from the JSON logs.

With `FISH_VOICE_SHADOW_JUDGES` set, `fish-voice` asks each judge at every pause whether
the turn is over and logs the answer (`shadow.judge`), then logs whether that pause really
was the end (`shadow.pause done=`). This reads the `.jsonl` logs and prints one row per
judge:

- pauses it answered, how many were real ends, its errors and its median answer time;
- the loosest threshold (tried from 0 up) at which it would have cut the user off on at
  most `--max-cut` (2%) of the pauses that were not the end, how many real ends it would have caught there,
  and the median time those turns would have ended sooner: the turn's real end, less the
  pause and the judge's answer time.

A judge that never gets under the cut-off limit shows `-` for its threshold.

When the `prosody` judge answered too, it is also scored paired with each other judge
(`jev+prosody`): such a pair calls the end only when both judges do, each at its own
threshold, and the row shows the pair of thresholds that catches the most real ends under
the cut-off limit. The voice check is meant to back up a check on the words, not stand alone.

    uv run python scripts/shadow_report.py                      # logs/*.jsonl in the repo root
    uv run python scripts/shadow_report.py logs/fish-voice-*.jsonl --max-cut 0.05
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parent.parent
HEADER = (
    "judge",
    "pauses",
    "real ends",
    "errors",
    "answer p50",
    "threshold",
    "ends caught",
    "cut-offs",
    "sooner p50",
)
# The thresholds tried, from loose to strict.
THRESHOLDS = (*tuple(round(step / 100, 2) for step in range(100)), 0.995, 1.0)
# The judge every other one is paired with.
PAIRED = "prosody"


@dataclass(frozen=True, slots=True)
class Answer:
    """One judge's answer at one pause."""

    judge: str
    pause: tuple[str, str]
    p_done: float
    judge_ms: float
    silence_ms: float


@dataclass(frozen=True, slots=True)
class Outcome:
    """How a pause turned out: the real end or not, and how long the turn took to end from it."""

    done: bool
    voice_to_end_ms: float


def read_logs(
    paths: Iterable[Path],
) -> tuple[list[Answer], dict[tuple[str, str], Outcome], dict[str, int]]:
    """Read the shadow lines of every log.

    Parameters
    ----------
    paths : iterable of Path
        The ``.jsonl`` logs. A line that is not JSON is skipped.

    Returns
    -------
    tuple
        The answers, each pause's outcome by its run's session and its id (pause ids are
        only unique within a run), and each judge's error count.
    """
    answers: list[Answer] = []
    outcomes: dict[tuple[str, str], Outcome] = {}
    errors: dict[str, int] = defaultdict(int)
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue
            entry = cast("dict[str, Any]", record)
            raw = entry.get("fields")
            fields = cast("dict[str, Any]", raw) if isinstance(raw, dict) else {}
            pause = (str(entry.get("session", "")), str(fields.get("pause", "")))
            judge = str(fields.get("judge", ""))
            match entry.get("event"):
                case "shadow.judge" if "error" in fields:
                    errors[judge] += 1
                case "shadow.judge":
                    answers.append(
                        Answer(
                            judge,
                            pause,
                            float(fields["p_done"]),
                            float(fields["judge_ms"]),
                            float(fields["silence_ms"]),
                        )
                    )
                case "shadow.pause":
                    outcomes[pause] = Outcome(
                        fields.get("done") is True, float(fields["voice_to_end_ms"])
                    )
                case _:
                    pass
    return answers, outcomes, errors


def _seconds(values: Sequence[float]) -> str:
    return f"{statistics.median(values) / 1000:.2f}s" if values else "-"


def score(
    judge: str,
    answers: Sequence[Answer],
    outcomes: dict[tuple[str, str], Outcome],
    max_cut: float,
    errors: int,
) -> list[str]:
    """Return one judge's row.

    Parameters
    ----------
    judge : str
        Its name.
    answers : sequence of Answer
        Its answers. Those at pauses with no outcome (a turn that was stopped) are left out.
    outcomes : dict
        Each pause's outcome by session and id.
    max_cut : float
        The largest share of not-the-end pauses it may call the end.
    errors : int
        Its failed answers.

    Returns
    -------
    list of str
        The row, in ``HEADER`` order.
    """
    scored = [(a, outcomes[a.pause]) for a in answers if a.pause in outcomes]
    ends = [(a, o) for a, o in scored if o.done]
    not_ends = [a for a, o in scored if not o.done]
    row = [
        judge,
        str(len(scored)),
        str(len(ends)),
        str(errors),
        _seconds([a.judge_ms for a, _ in scored]),
    ]
    if not scored:
        return [*row, "-", "-", "-", "-"]
    for threshold in THRESHOLDS:
        cuts = sum(a.p_done >= threshold for a in not_ends)
        if not_ends and cuts / len(not_ends) > max_cut:
            continue
        caught = [(a, o) for a, o in ends if a.p_done >= threshold]
        sooner = [max(0.0, o.voice_to_end_ms - a.silence_ms - a.judge_ms) for a, o in caught]
        return [
            *row,
            f"{threshold:g}",
            f"{len(caught)}/{len(ends)}",
            f"{cuts}/{len(not_ends)}",
            _seconds(sooner),
        ]
    return [*row, "-", "-", "-", "-"]


def score_pair(
    first: str,
    second: str,
    answers: Mapping[str, Sequence[Answer]],
    outcomes: dict[tuple[str, str], Outcome],
    max_cut: float,
    *,
    errors: int,
) -> list[str]:
    """Return the row of two judges that call the end only when both do.

    Parameters
    ----------
    first, second : str
        The judges' names.
    answers : dict
        Every judge's answers, by name.
    outcomes : dict
        Each pause's outcome by session and id.
    max_cut : float
        The largest share of not-the-end pauses the pair may call the end.
    errors : int
        Both judges' failed answers, added together.

    Returns
    -------
    list of str
        The row, in ``HEADER`` order, named ``first+second``. Only pauses both answered
        count; the pair answers when the slower of the two does.
    """
    theirs = {a.pause: a for a in answers.get(second, [])}
    both = [
        (a, theirs[a.pause], outcomes[a.pause])
        for a in answers.get(first, [])
        if a.pause in theirs and a.pause in outcomes
    ]
    ends = [b for b in both if b[2].done]
    not_ends = [b for b in both if not b[2].done]
    row = [
        f"{first}+{second}",
        str(len(both)),
        str(len(ends)),
        str(errors),
        _seconds([max(a.judge_ms, b.judge_ms) for a, b, _ in both]),
    ]
    best: tuple[int, float, float] | None = None
    seconds = sorted({1.0, *(b.p_done for _, b, _ in both)})
    for low in THRESHOLDS:
        for high in seconds:
            cuts = sum(a.p_done >= low and b.p_done >= high for a, b, _ in not_ends)
            if not_ends and cuts / len(not_ends) > max_cut:
                continue
            caught = sum(a.p_done >= low and b.p_done >= high for a, b, _ in ends)
            if best is None or caught > best[0]:
                best = (caught, low, high)
    if best is None or not both:
        return [*row, "-", "-", "-", "-"]
    _, low, high = best
    caught = [(a, b, o) for a, b, o in ends if a.p_done >= low and b.p_done >= high]
    cuts = sum(a.p_done >= low and b.p_done >= high for a, b, _ in not_ends)
    sooner = [
        max(0.0, o.voice_to_end_ms - a.silence_ms - max(a.judge_ms, b.judge_ms))
        for a, b, o in caught
    ]
    return [
        *row,
        f"{low:g}+{high:g}",
        f"{len(caught)}/{len(ends)}",
        f"{cuts}/{len(not_ends)}",
        _seconds(sooner),
    ]


def table(rows: Sequence[Sequence[str]]) -> str:
    """Render rows under ``HEADER`` as a Markdown table."""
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
        0, or 2 when no shadow answer or judge error was found.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("logs", nargs="*", type=Path, help="default: logs/*.jsonl")
    parser.add_argument(
        "--max-cut", type=float, default=0.02, help="largest cut-off share allowed (0.02)"
    )
    args = parser.parse_args(argv)
    paths = args.logs or sorted((ROOT / "logs").glob("*.jsonl"))
    answers, outcomes, errors = read_logs(paths)
    if not answers and not errors:
        print(
            "No shadow answers found. Set FISH_VOICE_LOG_DIR and FISH_VOICE_SHADOW_JUDGES "
            "and run a session.",
            file=sys.stderr,
        )
        return 2
    by_judge: dict[str, list[Answer]] = defaultdict(list)
    for answer in answers:
        by_judge[answer.judge].append(answer)
    rows = [
        score(judge, by_judge.get(judge, []), outcomes, args.max_cut, errors.get(judge, 0))
        for judge in sorted(by_judge.keys() | errors.keys())
    ]
    if PAIRED in by_judge:
        rows += [
            score_pair(
                judge,
                PAIRED,
                by_judge,
                outcomes,
                args.max_cut,
                errors=errors.get(judge, 0) + errors.get(PAIRED, 0),
            )
            for judge in sorted(by_judge)
            if judge != PAIRED
        ]
    print(table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
