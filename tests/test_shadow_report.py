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


def test_pauses_are_matched_within_their_own_run(tmp_path: Path) -> None:
    first = _log(
        tmp_path / "a.jsonl",
        {**_judge("t1.1", "jev", 0.9), "session": "run1"},
        {**_pause("t1.1", done=True, to_end=900), "session": "run1"},
    )
    second = _log(
        tmp_path / "b.jsonl",
        {**_judge("t1.1", "jev", 0.9), "session": "run2"},
        {**_pause("t1.1", done=False, to_end=2000), "session": "run2"},
    )
    answers, outcomes, _errors = read_logs([first, second])
    # The same pause id in two runs is two pauses: one real end and one not.
    assert score("jev", answers, outcomes, 0.0, 0)[1:3] == ["2", "1"]


def test_a_judge_with_no_scored_pause_shows_dashes() -> None:
    assert score("clef", [], {}, 0.02, 0)[1:] == ["0", "0", "0", "-", "-", "-", "-", "-"]


def test_a_judge_that_only_failed_still_gets_a_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    error: dict[str, object] = {
        "event": "shadow.judge",
        "fields": {"pause": "t1.1", "judge": "d1.2", "error": "X"},
    }
    assert main([str(_log(tmp_path / "a.jsonl", error))]) == 0
    assert "| d1.2 | 0 | 0 | 1 |" in capsys.readouterr().out


def test_a_judge_paired_with_prosody_calls_the_end_only_when_both_do(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = _log(
        tmp_path / "a.jsonl",
        # A pause mid-turn the words judge is sure of, but the voice is not.
        _judge("t1.1", "jev", 0.9),
        _judge("t1.1", "prosody", 0.25, ms=1),
        _pause("t1.1", done=False, to_end=2000),
        _judge("t1.2", "jev", 0.9),
        _judge("t1.2", "prosody", 0.75, ms=1),
        _pause("t1.2", done=True, to_end=850),
    )
    assert main([str(log), "--max-cut", "0"]) == 0
    out = capsys.readouterr().out
    # Alone, jev cannot catch the end without the cut-off; with the voice it can.
    assert "| jev | 2 | 1 | 0 | 0.10s | 0.91 | 0/1 | 0/1 | - |" in out
    assert "| jev+prosody | 2 | 1 | 0 | 0.10s | 0+0.75 | 1/1 | 0/1 | 0.50s |" in out
