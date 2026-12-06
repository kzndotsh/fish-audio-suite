"""The process's CPU, memory, loop lag and GC, logged while a session runs."""

from __future__ import annotations

import asyncio
import gc
import re
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from loguru import logger

from fish_audio_suite_voice.logutil.resources import logged_resources, machine_cpu_ticks, memory_mb
from fish_audio_suite_voice.session.events import EVENTS, TurnEnded
from fish_audio_suite_voice.session.latency import LatencySnapshot


@pytest.fixture
def debug_log(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    monkeypatch.setenv("FISH_VOICE_DEBUG", "1")
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(message.record["message"]), level="DEBUG")
    try:
        yield lines
    finally:
        logger.remove(sink)


def test_a_session_logs_samples_a_line_per_turn_and_a_last_line(debug_log: list[str]) -> None:
    async def run() -> None:
        async with logged_resources(0.1):
            await asyncio.sleep(0.25)
            EVENTS.emit(TurnEnded(LatencySnapshot()))
            gc.collect()

    asyncio.run(run())
    kinds = [line.split()[0] for line in debug_log if line.startswith("proc.")]
    assert kinds[0] == "proc.start"
    assert "proc.sample" in kinds
    assert "proc.turn" in kinds
    assert kinds[-1] == "proc.end"
    last = debug_log[-1]
    assert "cpu=" in last
    assert "threads=" in last
    # The collection after the turn is counted. The collector may also run on its own.
    runs = re.search(r"gc_runs=(\d+) ", last)
    assert runs is not None
    assert int(runs.group(1)) >= 1
    (sample, *_) = [line for line in debug_log if line.startswith("proc.sample")]
    assert "loop_lag_avg=" in sample


def test_a_blocked_loop_shows_as_lag(debug_log: list[str]) -> None:
    async def run() -> None:
        async with logged_resources(10):
            await asyncio.sleep(0.06)
            time.sleep(0.2)  # noqa: ASYNC251 - blocks the loop on purpose, as a stray call would
            await asyncio.sleep(0.06)

    asyncio.run(run())
    (end,) = [line for line in debug_log if line.startswith("proc.end")]
    max_ms = int(end.split("loop_lag_max=")[1].split("ms")[0])
    assert max_ms >= 100


def test_zero_logs_nothing(debug_log: list[str]) -> None:
    async def run() -> None:
        async with logged_resources(0):
            await asyncio.sleep(0)

    asyncio.run(run())
    assert not [line for line in debug_log if line.startswith("proc.")]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_memory_is_read_in_megabytes() -> None:
    status = Path("/proc/self/status").read_text(encoding="ascii")
    (line,) = [row for row in status.splitlines() if row.startswith("VmRSS:")]
    expected = int(line.split()[1]) / 1024  # the kernel's own figure, in kB
    memory = memory_mb()
    assert memory is not None
    label, rss = memory
    assert label == "rss"
    assert abs(rss - expected) < max(5.0, expected * 0.2)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_each_line_says_how_busy_the_whole_machine_was(debug_log: list[str]) -> None:
    ticks = machine_cpu_ticks()
    assert ticks is not None
    busy, total = ticks
    assert 0 < busy < total

    async def run() -> None:
        async with logged_resources(0.1):
            await asyncio.sleep(0.25)

    asyncio.run(run())
    (sample, *_) = [line for line in debug_log if line.startswith("proc.sample")]
    share = re.search(r"machine_cpu=(\d+)% load1=[\d.]+ cores=\d+", sample)
    assert share is not None
    assert 0 <= int(share.group(1)) <= 100
