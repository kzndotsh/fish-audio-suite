"""The daemon's log stays under its cap, whatever writes to it."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import pytest

from fish_audio_suite_daemon.log_cap import cap_log, rotate_old_log, watch_log_size


def _appending(path: Path, size: int) -> int:
    path.write_bytes(b"x" * size)
    # Binary, so Windows writes "\n" as it is, not as "\r\n".
    return os.open(path, os.O_WRONLY | os.O_APPEND | getattr(os, "O_BINARY", 0))


def test_a_log_past_the_cap_is_emptied_and_writers_carry_on_at_its_new_end(
    tmp_path: Path,
) -> None:
    log = tmp_path / "daemon.log"
    fd = _appending(log, 2_000)
    try:
        assert cap_log(1_000, [fd, fd]) == 2_000  # the same file twice is emptied once
        os.write(fd, b"next line\n")
        assert log.read_bytes() == b"next line\n"
        assert cap_log(1_000, [fd]) == 0  # under the cap now
    finally:
        os.close(fd)


@pytest.mark.skipif(sys.platform == "win32", reason="no fcntl on Windows")
def test_a_log_opened_without_append_also_carries_on_at_its_new_end(tmp_path: Path) -> None:
    # A foreground `serve > daemon.log` opens the log at an offset, not for appending.
    log = tmp_path / "daemon.log"
    fd = os.open(log, os.O_WRONLY | os.O_CREAT)
    try:
        os.write(fd, b"x" * 2_000)
        assert cap_log(1_000, [fd]) == 2_000
        os.write(fd, b"next line\n")
        assert log.read_bytes() == b"next line\n"
    finally:
        os.close(fd)


@pytest.mark.skipif(sys.platform == "win32", reason="no fcntl on Windows")
def test_two_separate_opens_of_one_log_both_carry_on_at_its_new_end(tmp_path: Path) -> None:
    # `serve > daemon.log 2> daemon.log` opens the file twice, each at its own offset.
    log = tmp_path / "daemon.log"
    out = os.open(log, os.O_WRONLY | os.O_CREAT)
    err = os.open(log, os.O_WRONLY)
    try:
        os.write(err, b"x" * 2_000)
        assert cap_log(1_000, [out, err]) == 2_000
        os.write(err, b"err\n")
        os.write(out, b"out\n")
        assert log.read_bytes() == b"err\nout\n"
    finally:
        os.close(out)
        os.close(err)


def test_a_log_under_the_cap_or_not_a_file_is_left_alone(tmp_path: Path) -> None:
    log = tmp_path / "daemon.log"
    fd = _appending(log, 500)
    read, write = os.pipe()  # like the journal's socket under systemd
    try:
        assert cap_log(1_000, [fd, write, 999]) == 0  # 999 is not open
        assert log.stat().st_size == 500
    finally:
        for each in (fd, read, write):
            os.close(each)


def test_the_watch_caps_the_log_until_stopped(tmp_path: Path) -> None:
    log = tmp_path / "daemon.log"
    fd = _appending(log, 2_000)
    stop = threading.Event()
    thread = watch_log_size(stop, every_s=0.01, max_bytes=1_000, fds=[fd])
    try:
        deadline = time.monotonic() + 5
        while log.stat().st_size and time.monotonic() < deadline:
            time.sleep(0.01)
        assert log.stat().st_size == 0
    finally:
        # Stopped and joined before the close, so no check runs on a reused descriptor.
        stop.set()
        thread.join(timeout=5)
        os.close(fd)
    assert not thread.is_alive()


def test_an_oversized_old_log_moves_aside_and_a_small_one_stays(tmp_path: Path) -> None:
    log = tmp_path / "daemon.log"
    assert not rotate_old_log(log, 1_000)  # none yet
    log.write_bytes(b"x" * 500)
    assert not rotate_old_log(log, 1_000)
    log.write_bytes(b"y" * 2_000)
    assert rotate_old_log(log, 1_000)
    assert not log.exists()
    assert (tmp_path / "daemon.log.1").read_bytes() == b"y" * 2_000
