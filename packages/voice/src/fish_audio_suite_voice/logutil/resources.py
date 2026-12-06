"""What the process costs while a session runs: CPU, memory, threads, loop lag and GC.

Each line also says how busy the whole machine was (``machine_cpu``, ``load1``), so a
glitch while another program loads the CPU can be told from one this app caused.

``ResourceLog`` writes a ``proc.sample`` line every few seconds and a ``proc.turn`` line at
the end of each turn, so a slow turn can be checked against a busy machine or a blocked
loop. It uses the standard library only: CPU from ``os.times``, memory from
``/proc/self/statm`` on Linux and the peak from ``resource`` elsewhere, none on Windows.
"""

from __future__ import annotations

import asyncio
import contextlib
import faulthandler
import gc
import os
import sys
import threading
import time
from collections.abc import AsyncGenerator, Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from fish_audio_suite_voice.logutil.debug import debug
from fish_audio_suite_voice.logutil.file import log_file_path
from fish_audio_suite_voice.session.events import EVENTS, Event, TurnEnded

__all__ = [
    "ResourceLog",
    "logged_resources",
    "machine_cpu_ticks",
    "memory_mb",
    "watched_process",
]

# How often the loop is checked for lag. Short enough to catch a blocking call of a few
# tens of milliseconds, cheap enough to be free.
_PROBE_S: Final = 0.05
_MB: Final = 1024 * 1024
# A sleep that wakes this late means something blocked the loop long enough to hear.
_STALL_MS: Final = 100.0
# The wake probe's sleep, about one audio callback period.
_WAKE_S: Final = 0.005
# A window shorter than this gives a meaningless CPU share (the start line's is near 0 s).
_CPU_WINDOW_S: Final = 0.5


def memory_mb() -> tuple[str, float] | None:
    """Return the process's memory in MB, named for what it is.

    Returns
    -------
    tuple of str and float, or None
        ``("rss", mb)``, the memory in use now, where ``/proc`` can be read (Linux).
        ``("peak_rss", mb)``, the most it has used, from ``resource`` elsewhere. None where
        neither can be read (Windows).
    """
    try:
        pages = int(Path("/proc/self/statm").read_text(encoding="ascii").split()[1])
        return "rss", pages * os.sysconf("SC_PAGE_SIZE") / _MB
    except (OSError, ValueError, IndexError, AttributeError):
        pass
    try:
        import resource  # noqa: PLC0415 - not on Windows
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, the other Unixes kilobytes.
    return "peak_rss", peak / _MB if sys.platform == "darwin" else peak / 1024


def machine_cpu_ticks() -> tuple[int, int] | None:
    """Return the whole machine's busy and total CPU time, in ticks, from ``/proc/stat``.

    Returns
    -------
    tuple of int, or None
        ``(busy, total)`` since boot, every core added up. None where ``/proc`` cannot be
        read (not Linux). Two readings give the machine's CPU use between them.
    """
    try:
        first = Path("/proc/stat").read_text(encoding="ascii").split("\n", 1)[0]
        ticks = [int(value) for value in first.split()[1:]]
    except (OSError, ValueError):
        return None
    idle = ticks[3] + (ticks[4] if len(ticks) > 4 else 0)  # idle and iowait
    total = sum(ticks[:8])  # leave out guest time, already in user
    return total - idle, total


def _load_1m() -> float | None:
    try:
        return os.getloadavg()[0]
    except (AttributeError, OSError):  # not on Windows
        return None


def _machine(before: tuple[int, int] | None, after: tuple[int, int] | None) -> str:
    """Say how busy the whole machine was, so a glitch can be told from other programs."""
    parts = []
    if before is not None and after is not None and after[1] > before[1]:
        busy = (after[0] - before[0]) / (after[1] - before[1]) * 100
        parts.append(f"machine_cpu={busy:.0f}%")
    if (load := _load_1m()) is not None:
        parts.append(f"load1={load:.2f} cores={os.cpu_count() or 0}")
    return " ".join(parts) or "machine_cpu=-"


def _cpu_s() -> float:
    times = os.times()
    return times.user + times.system


@dataclass(slots=True)
class _Window:
    """What has been seen since the last line was written."""

    wall: float
    cpu: float
    machine: tuple[int, int] | None = None
    lag_max_ms: float = 0.0
    lag_sum_ms: float = 0.0
    probes: int = 0
    gc_runs: int = 0
    gc_ms: float = 0.0
    gc_max_ms: float = 0.0
    wake_max_ms: float = 0.0


class ResourceLog:
    """Log the process's CPU, memory, threads, GC and loop lag while a session runs.

    Parameters
    ----------
    every_s : float
        Seconds between ``proc.sample`` lines. Each turn's end writes a ``proc.turn`` line
        as well.

    Notes
    -----
    CPU is a percentage of one core, so a busy process on several cores can pass 100.
    Loop lag is how late a short sleep on the session's loop wakes up: a few
    milliseconds is normal, tens mean something blocked the loop.
    """

    def __init__(self, every_s: float) -> None:
        self._every_s = every_s
        # Re-entrant: a collection can start, and its callback take the lock, on a
        # thread that already holds it.
        self._lock = threading.RLock()
        self._window = _Window(wall=time.perf_counter(), cpu=_cpu_s(), machine=machine_cpu_ticks())
        self._task: asyncio.Task[None] | None = None
        self._stop_events = lambda: None
        self._probe_stop = threading.Event()
        self._probe: threading.Thread | None = None
        self._gc_began = 0.0

    def start(self) -> None:
        """Start sampling on the running loop, and writing a line at each turn's end."""
        self._task = asyncio.create_task(self._run(), name="resource-log")
        self._stop_events = EVENTS.subscribe(self._on_event)
        gc.callbacks.append(self._on_gc)
        self._probe = threading.Thread(target=self._wake_probe, name="wake-probe", daemon=True)
        self._probe.start()
        self._write("start")

    async def close(self) -> None:
        """Stop, and write the last line."""
        self._stop_events()
        self._probe_stop.set()
        if self._on_gc in gc.callbacks:
            gc.callbacks.remove(self._on_gc)
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        self._write("end")

    def _wake_probe(self) -> None:
        # A thread that asks to sleep a few ms and notes how late it woke: what PortAudio's
        # callback thread sees too. Late wakes with the machine idle mean another thread
        # held the GIL; the audio callback cannot run any sooner than this probe.
        while not self._probe_stop.wait(_WAKE_S):
            asked = time.perf_counter()
            time.sleep(_WAKE_S)
            late_ms = (time.perf_counter() - asked - _WAKE_S) * 1000
            with self._lock:
                self._window.wake_max_ms = max(self._window.wake_max_ms, late_ms)

    def _on_gc(self, phase: str, _info: dict[str, int]) -> None:
        # Called by the collector, on whichever thread triggered it. A collection holds
        # every thread, so its length is a pause the audio threads felt too.
        if phase == "start":
            self._gc_began = time.perf_counter()
            return
        pause_ms = (time.perf_counter() - self._gc_began) * 1000
        with self._lock:
            w = self._window
            w.gc_runs += 1
            w.gc_ms += pause_ms
            w.gc_max_ms = max(w.gc_max_ms, pause_ms)

    def _on_event(self, event: Event) -> None:
        if isinstance(event, TurnEnded):
            self._write("turn")

    async def _run(self) -> None:
        next_line = time.perf_counter() + self._every_s
        while True:
            asked = time.perf_counter()
            await asyncio.sleep(_PROBE_S)
            lag_ms = max(0.0, (time.perf_counter() - asked - _PROBE_S) * 1000)
            if lag_ms >= _STALL_MS:  # logged as it ends, with how long it held the loop
                debug("proc.loop_stall ended after {:.0f}ms", lag_ms)
            with self._lock:
                w = self._window
                w.lag_max_ms = max(w.lag_max_ms, lag_ms)
                w.lag_sum_ms += lag_ms
                w.probes += 1
            if time.perf_counter() >= next_line:
                self._write("sample")
                next_line = time.perf_counter() + self._every_s

    def _write(self, kind: str) -> None:
        with self._lock:  # measured and swapped together, so two writers cannot cross
            now, cpu, machine = time.perf_counter(), _cpu_s(), machine_cpu_ticks()
            w, self._window = self._window, _Window(wall=now, cpu=cpu, machine=machine)
        span = max(now - w.wall, 1e-6)
        memory = memory_mb()
        lag = (
            f"loop_lag_avg={w.lag_sum_ms / w.probes:.1f}ms loop_lag_max={w.lag_max_ms:.0f}ms"
            if w.probes
            else "loop_lag_avg=- loop_lag_max=-"
        )
        debug(
            "proc.{} cpu={} {} window={:.1f}s {}={} threads={} {} wake_late_max={:.0f}ms"
            " gc_runs={} gc={:.1f}ms gc_max={:.1f}ms",
            kind,
            f"{(cpu - w.cpu) / span * 100:.0f}%" if span >= _CPU_WINDOW_S else "-",
            _machine(w.machine, machine),
            span,
            "rss" if memory is None else memory[0],
            "-" if memory is None else f"{memory[1]:.0f}MB",
            threading.active_count(),
            lag,
            w.wake_max_ms,
            w.gc_runs,
            w.gc_ms,
            w.gc_max_ms,
        )


@contextlib.asynccontextmanager
async def logged_resources(every_s: float) -> AsyncGenerator[None]:
    """Log the process's resources while the block runs, every ``every_s``. 0 is off.

    Parameters
    ----------
    every_s : float
        Seconds between ``proc.sample`` lines.

    Yields
    ------
    None
    """
    if every_s <= 0:
        yield
        return
    log = ResourceLog(every_s)
    log.start()
    try:
        yield
    finally:
        await log.close()


# asyncio's own report of a callback that held the loop this long, with debug on.
_SLOW_CALLBACK_S: Final = 0.05
# How often the loop re-arms the hang watchdog. Far below any useful hang time.
_PET_S: Final = 1.0


@contextlib.asynccontextmanager
async def watched_process(
    every_s: float, *, hang_s: float = 0.0, asyncio_debug: bool = False
) -> AsyncGenerator[None]:
    """Log resources, and dump every thread's stack if the loop hangs, while the block runs.

    Parameters
    ----------
    every_s : float
        Seconds between ``proc.sample`` lines. 0 is off.
    hang_s : float, optional
        When the loop has not run for this long, every thread's stack goes to
        ``<log>.stacks.txt`` beside the log file. A crash in native code (a segfault in
        PortAudio, say) is written there as well. 0, or no log file, is off.
    asyncio_debug : bool, optional
        Turn on asyncio's debug mode: a callback that holds the loop over 50 ms is logged
        with what it was. It slows the loop down, so it is for looking into a problem.

    Yields
    ------
    None
    """
    loop = asyncio.get_running_loop()
    if asyncio_debug:
        loop.set_debug(True)
        loop.slow_callback_duration = _SLOW_CALLBACK_S
        debug("proc.asyncio_debug on, callbacks over {:.0f}ms are logged", _SLOW_CALLBACK_S * 1000)
    async with contextlib.AsyncExitStack() as stack:
        await stack.enter_async_context(logged_resources(every_s))
        log = log_file_path()
        if hang_s > 0 and log is not None:
            stack.enter_context(_hang_dumps(log.with_suffix(".stacks.txt"), hang_s))
        yield


@contextlib.contextmanager
def _hang_dumps(path: Path, hang_s: float) -> Generator[None]:
    """Arm faulthandler's watchdog, re-armed from the loop so only a stuck loop fires it."""
    with path.open("a", encoding="utf-8") as stacks:
        faulthandler.enable(file=stacks, all_threads=True)

        async def pet() -> None:
            while True:
                # A C thread counts down; if the loop cannot get back here in time, it
                # writes every thread's stack, even while Python itself is blocked.
                faulthandler.dump_traceback_later(hang_s, repeat=False, file=stacks)
                await asyncio.sleep(_PET_S)

        task = asyncio.create_task(pet(), name="hang-watchdog")
        debug("proc.watchdog on, a loop stuck {:.0f}s dumps every stack to {}", hang_s, path.name)
        try:
            yield
        finally:
            task.cancel()
            faulthandler.cancel_dump_traceback_later()
            faulthandler.disable()
