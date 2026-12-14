from __future__ import annotations

import json
from pathlib import Path

import pytest
from shadow_report import main, read_logs, score


def _judge(pause: str, judge: str, p: float, ms: int = 100) -> dict[str, object]:
    fields = {"pause": pause, "judge": judge, "p_done": p, "judge_ms": ms, "silence_ms": 250}
    return {"event": "shadow.judge", "fields": fields}


def _pause(pause: str, *, done: bool, to_end: int) -> dict[str, object]:
    fields = {"pause": pause, "done": done, "voice_to_end_ms": to_end, "ended_by": "fish"}
    return {"event": "shadow.pause", "fields": fields}


def _log(path: Path, *records: dict[str, object]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\nnot json\n", encoding="utf-8")
    return path


def test_a_judge_is_scored_at_the_loosest_threshold_that_keeps_cut_offs_under_the_limit(
    tmp_path: Path,
) -> None:
    log = _log(
        tmp_path / "a.jsonl",
        _judge("t1.1", "jev", 0.7),
        _pause("t1.1", done=False, to_end=2000),
        _judge("t1.2", "jev", 0.95),
        _pause("t1.2", done=True, to_end=850),
        _judge("t2.1", "jev", 0.9),
        _pause("t2.1", done=True, to_end=1250),
        _judge("t3.1", "jev", 0.5),  # its turn was stopped: no outcome, left out
        {
            "event": "shadow.judge",
            "fields": {"pause": "t1.1", "judge": "jev", "error": "TimeoutError"},
        },
    )
    answers, outcomes, errors = read_logs([log])
    assert errors == {"jev": 1}
    row = score("jev", answers, outcomes, 0.0, errors["jev"])
    # At 0.71 the not-end pause (0.7) is no longer called the end, and both ends are caught.
    assert row == ["jev", "3", "2", "1", "0.10s", "0.71", "2/2", "0/1", "0.70s"]


def test_a_judge_that_always_cuts_off_gets_no_threshold(tmp_path: Path) -> None:
    log = _log(
        tmp_path / "a.jsonl", _judge("t1.1", "words", 1.0), _pause("t1.1", done=False, to_end=900)
    )
    answers, outcomes, _errors = read_logs([log])
    assert score("words", answers, outcomes, 0.02, 0)[5:] == ["-", "-", "-", "-"]


def test_the_command_prints_a_row_per_judge_and_fails_with_no_answers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = _log(
        tmp_path / "a.jsonl",
        _judge("t1.1", "words", 1.0),
        _judge("t1.1", "jev", 0.9),
        _pause("t1.1", done=True, to_end=900),
    )
    assert main([str(log)]) == 0
    out = capsys.readouterr().out
    assert "| jev |" in out
    assert "| words |" in out
    assert main([str(_log(tmp_path / "b.jsonl"))]) == 2
