"""The JSON log, turn ids, per-turn metrics, stalls, start-up phases and the hang watchdog."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from fish_audio_suite_voice.logutil.boot import boot_phase
from fish_audio_suite_voice.logutil.debug import debug
from fish_audio_suite_voice.logutil.file import close_log_file
from fish_audio_suite_voice.logutil.format import set_turn_trace, start_turn_clock, stop_turn_clock
from fish_audio_suite_voice.logutil.jsonlog import line_fields
from fish_audio_suite_voice.logutil.resources import watched_process
from fish_audio_suite_voice.logutil.setup import configure_voice_logging
from fish_audio_suite_voice.session.latency import LatencySnapshot
from fish_audio_suite_voice.tts import live_socket
from fish_audio_suite_voice.tts.playback import _underrun_reason


@pytest.fixture(autouse=True)
def _fresh_log_file() -> Iterator[None]:
    close_log_file()
    yield
    stop_turn_clock()
    close_log_file()
    configure_voice_logging(debug=False)


def _records(folder: Path) -> list[dict[str, object]]:
    (path,) = folder.glob("fish-voice-*.jsonl")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_every_line_is_also_a_json_object_with_its_turn_trace_and_numbers(tmp_path: Path) -> None:
    configure_voice_logging(debug=False, log_dir=str(tmp_path))
    debug("llm.request before any turn")
    start_turn_clock()
    set_turn_trace("4bf92f3577b34da6a3ce929d0e0e4736")
    debug("turn.timing [timing asr=833ms first_chunk=98chars]")
    records = _records(tmp_path)
    before, timing = records[-2], records[-1]
    assert before["turn"] is None
    assert timing["event"] == "turn.timing"
    assert isinstance(timing["turn"], int)
    assert timing["turn"] >= 1
    assert timing["trace"] == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert timing["fields"] == {"asr_ms": 833, "first_chunk_chars": 98}
    assert timing["session"] == before["session"]
    assert len(str(timing["session"])) == 8


def test_numbers_keep_their_unit_in_the_key_and_words_stay_text() -> None:
    fields = line_fields("cpu=12% window=5.0s rss=210MB reason=eot interrupted=False")
    assert fields == {
        "cpu_pct": 12,
        "window_s": 5.0,
        "rss_mb": 210,
        "reason": "eot",
        "interrupted": False,
    }


def test_a_number_in_exponent_form_is_still_a_number() -> None:
    assert line_fields("cooldown=1e-05s bleed_delay=0.9s") == {
        "cooldown_s": 1e-05,
        "bleed_delay_s": 0.9,
    }


def test_turn_metrics_use_the_names_voice_frameworks_use() -> None:
    snapshot = LatencySnapshot(
        asr_ms=800,
        end_wait_ms=0,
        llm_first_token_ms=12,
        tts_first_audio_ms=250,
        first_audio_ms=1100,
        interrupted=True,
        tts_chars=52,
        audio_s=3.4,
    )
    assert snapshot.metrics_line() == (
        "eou_delay=800ms llm_ttft=12ms tts_ttfb=250ms e2e=1100ms interrupted=True"
        " tts_chars=52 audio_duration=3.40s"
    )


@pytest.mark.parametrize(
    ("chunk_wait", "in_python", "played", "reason"),
    [
        (300.0, 0.0, 4096, "audio_starved"),
        (5.0, 80.0, 4096, "python_stall"),
        (5.0, 5.0, 4096, "device"),
        (300.0, 80.0, 0, "start_gap"),  # nothing played yet: the device starting up
    ],
)
def test_an_underrun_is_given_its_cause(
    chunk_wait: float, in_python: float, played: int, reason: str
) -> None:
    assert _underrun_reason(chunk_wait, in_python, played) == reason


def test_words_heard_over_a_reply_get_no_end_of_turn_delay() -> None:
    # Such a turn has no timed end of speech (end_wait_ms None), so 0 would be a lie.
    snapshot = LatencySnapshot(asr_ms=0, llm_first_token_ms=400, interrupted=True)
    assert snapshot.metrics_line() == "llm_ttft=400ms interrupted=True"


def test_a_fish_stall_is_logged_when_it_starts_and_when_it_ends(tmp_path: Path) -> None:
    configure_voice_logging(debug=False, log_dir=str(tmp_path))
    gaps = live_socket._ChunkGaps()
    gaps.note(100)
    assert gaps.stall_check_s() == pytest.approx(1.0)
    gaps.waited_ms = 1000.0
    gaps.stall_started()
    assert gaps.stall_check_s() is None  # said once
    gaps.waited_ms = 1500.0
    gaps.note(100)
    events = [str(r["text"]) for r in _records(tmp_path) if r["tag"] == "tts"]
    assert events[0].startswith("stall started: no audio from Fish for 1000ms after 1 chunks")
    assert events[1] == "stall ended after 1500ms"
    assert "long_waits=1" in gaps.brief()


def test_each_start_up_phase_is_logged_once(tmp_path: Path) -> None:
    configure_voice_logging(debug=False, log_dir=str(tmp_path))
    boot_phase("test_phase")
    boot_phase("test_phase")
    phases = [r for r in _records(tmp_path) if r["event"] == "boot.test_phase"]
    assert len(phases) == 1
    assert {"since_start_ms", "step_ms"} <= set(phases[0]["fields"])  # type: ignore[arg-type]


def test_a_stuck_loop_dumps_every_stack_beside_the_log(tmp_path: Path) -> None:
    log = configure_voice_logging(debug=False, log_dir=str(tmp_path))
    assert log is not None

    async def run() -> None:
        async with watched_process(0, hang_s=0.2, asyncio_debug=True):
            assert asyncio.get_running_loop().get_debug()
            await asyncio.sleep(0.05)
            time.sleep(0.6)  # noqa: ASYNC251 - holds the loop on purpose

    asyncio.run(run())
    stacks = log.with_suffix(".stacks.txt").read_text(encoding="utf-8")
    assert "Timeout" in stacks
    assert "test_a_stuck_loop_dumps_every_stack_beside_the_log" in stacks


def test_a_stream_is_described_with_its_device_host_and_real_buffer(tmp_path: Path) -> None:
    from fish_audio_suite_voice.capture.portaudio import describe_stream

    configure_voice_logging(debug=False, log_dir=str(tmp_path))

    class _Sd:
        @staticmethod
        def query_devices(_index: int) -> dict[str, object]:
            return {"name": "pipewire", "hostapi": 0}

        @staticmethod
        def query_hostapis(_index: int) -> dict[str, object]:
            return {"name": "ALSA"}

    class _Stream:
        device = 7
        samplerate = 44100.0
        latency = 0.0853
        blocksize = 0

    describe_stream(_Sd(), _Stream(), "speaker")
    (record,) = [r for r in _records(tmp_path) if r["event"] == "audio.speaker"]
    assert record["fields"] == {
        "device": "pipewire",
        "hostapi": "ALSA",
        "rate": 44100.0,
        "latency_ms": 85,
        "blocksize": 0,
    }
