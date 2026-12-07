from __future__ import annotations

import json
from pathlib import Path

import pytest
from turn_report import main, read_session


def _log(path: Path, *records: dict[str, object]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in records) + "\nnot json\n", encoding="utf-8")
    return path


def _settings(stt: str, cooldown: float) -> dict[str, object]:
    return {
        "event": "session.settings",
        "fields": {
            "stt": stt,
            "eager_threshold": 0.5,
            "aec": True,
            "cooldown_s": cooldown,
            "bleed_delay_s": 0.9,
            "aec_bleed_delay_s": 0.3,
            "barge_judge": "fish",
        },
    }


def _turn(e2e: int, eou: int, ttft: int) -> dict[str, object]:
    return {
        "event": "turn.metrics",
        "fields": {"e2e_ms": e2e, "eou_delay_ms": eou, "llm_ttft_ms": ttft},
    }


def test_a_session_log_is_read_into_its_settings_turns_and_barge_ins(tmp_path: Path) -> None:
    log = _log(
        tmp_path / "a.jsonl",
        _settings("fish-realtime", 0.3),
        _turn(1200, 900, 10),
        _turn(1400, 950, 20),
        {"event": "barge.interrupt"},
        {"event": "barge.go_on"},
        {"event": "barge.interrupt"},
        {"event": "barge.judged"},
    )
    session = read_session(log)
    assert session.settings["stt"] == "fish-realtime"
    assert session.e2e == [1200.0, 1400.0]
    assert (session.trips, session.judged_turn, session.went_on) == (2, 1, 1)
    assert "cooldown_s=0.3" in session.key


def test_sessions_under_the_same_settings_share_a_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a = _log(tmp_path / "a.jsonl", _settings("fish-realtime", 0.3), _turn(1000, 800, 5))
    b = _log(tmp_path / "b.jsonl", _settings("fish-realtime", 0.3), _turn(1400, 900, 15))
    c = _log(tmp_path / "c.jsonl", _settings("fish", 0.8), _turn(2300, 1600, 400))
    old = _log(tmp_path / "old.jsonl", _turn(1500, 900, 30))  # before session.settings existed
    assert main([str(a), str(b), str(c), str(old)]) == 0
    out = capsys.readouterr().out
    realtime = next(line for line in out.splitlines() if "stt=fish-realtime" in line)
    assert "| 2 | 2 |" in realtime  # two sessions, two turns
    assert "| 1.40s |" in realtime  # p90 of the two
    assert any(line.startswith("| unknown |") for line in out.splitlines())
    assert any("stt=fish " in line for line in out.splitlines())


def test_turn_gap_is_the_median_and_the_nearest_rank_p90(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    turns = [_turn(ms, 800, 5) for ms in (1000, 2000, 3000, 4000, 5000, 6000)]
    log = _log(tmp_path / "six.jsonl", _settings("fish-realtime", 0.3), *turns)
    assert main([str(log)]) == 0
    row = next(line for line in capsys.readouterr().out.splitlines() if "stt=" in line)
    assert "| 6 | 3.50s | 6.00s | 1.00-6.00s |" in row  # median, p90 (the slowest of six), range


def test_no_logs_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import turn_report  # noqa: PLC0415

    monkeypatch.setattr(turn_report, "ROOT", tmp_path)
    assert main([]) == 2
