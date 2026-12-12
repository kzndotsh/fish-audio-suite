"""The ``fish-voice-daemon`` command."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from fish_audio_suite_daemon.client import DaemonClient, DaemonError
from fish_audio_suite_daemon.config import (
    ConfigError,
    DaemonConfig,
    load_daemon_config,
    state_dir,
)
from fish_audio_suite_daemon.doctor import run_checks
from fish_audio_suite_daemon.protocol import LISTEN_MODES
from fish_audio_suite_daemon.runner import find_running, serve
from fish_audio_suite_daemon.state import (
    StateFolderError,
    ensure_private_dir,
    folder_problem,
    read_state,
    remove_state,
)

__all__ = ["main"]

_START_WAIT_S = 20.0
_STOP_WAIT_S = 10.0
_NOTHING_HEARD = 3


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fish-voice-daemon",
        description="The per-user voice daemon: one mic and speaker for many Claude Code sessions.",
    )
    parser.add_argument(
        "--state-dir", type=Path, help="the state folder (default: per user, see the README)"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("serve", "run the daemon in the foreground"),
        ("start", "start the daemon in the background and print its port"),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("--listen-mode", choices=LISTEN_MODES, help="override daemon.toml")
        p.add_argument("--idle-exit", type=float, metavar="S", help="override idle_exit_s")
    sub.add_parser("stop", help="stop what it is doing, then shut the daemon down")
    status = sub.add_parser("status", help="show what the daemon is doing")
    status.add_argument("--json", action="store_true", help="print the raw status")
    say = sub.add_parser("say", help="speak text through the daemon")
    say.add_argument("text", nargs="+")
    listen = sub.add_parser("listen", help="print one thing the user says")
    listen.add_argument("--timeout", type=float, metavar="S", help="give up after S seconds")
    sub.add_parser("doctor", help="check this machine, with a fix for each problem")
    return parser


def _config(args: argparse.Namespace) -> DaemonConfig:
    config = load_daemon_config()
    if getattr(args, "listen_mode", None):
        config = replace(config, listen_mode=args.listen_mode)
    if getattr(args, "idle_exit", None) is not None:
        config = replace(config, idle_exit_s=max(0.0, args.idle_exit))
    return config


def _serve_flags(args: argparse.Namespace) -> list[str]:
    """Build the arguments of the ``serve`` that ``start`` spawns."""
    flags: list[str] = []
    if args.state_dir:
        flags += ["--state-dir", str(args.state_dir)]
    flags.append("serve")
    if args.listen_mode:
        flags += ["--listen-mode", args.listen_mode]
    if args.idle_exit is not None:
        flags += ["--idle-exit", str(args.idle_exit)]
    return flags


def _start(args: argparse.Namespace, directory: Path) -> int:
    # First, so a folder someone else owns or links is refused before its file is trusted.
    ensure_private_dir(directory)
    running = find_running(directory)
    if running is not None:
        print(f"already running on port {running.port} (pid {running.pid})")
        return 0
    log = directory / "daemon.log"
    command = [sys.executable, "-m", "fish_audio_suite_daemon", *_serve_flags(args)]
    detach: dict[str, object] = {"start_new_session": True}
    if sys.platform == "win32":
        detach = {"creationflags": getattr(subprocess, "DETACHED_PROCESS", 0) | 0x200}
    log.touch(mode=0o600)
    with log.open("ab") as out:
        proc = subprocess.Popen(  # noqa: S603 - our own interpreter and module
            command,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=out,
            **detach,  # pyright: ignore[reportCallIssue,reportArgumentType]
        )
    deadline = time.monotonic() + _START_WAIT_S
    while time.monotonic() < deadline:
        state = find_running(directory)
        if state is not None:
            print(f"started on port {state.port} (pid {state.pid})")
            return 0
        if proc.poll() is not None:
            break
        time.sleep(0.1)
    print(f"the daemon did not start; see {log}", file=sys.stderr)
    return 1


def _stop(directory: Path) -> int:
    problem = folder_problem(directory)
    if problem is not None:  # another user could have written the file: trust no port in it
        raise StateFolderError(f"refusing the state folder: {problem}")
    state = read_state(directory)
    if state is None:
        print("not running")
        return 0
    client = DaemonClient.from_file(state)
    try:
        client.stop()
        client.shutdown()
    except DaemonError as e:
        if e.code != "unreachable":
            raise
        print("not running (removed a stale state file)")
        remove_state(directory, pid=state.pid, token=state.token)
        return 0
    deadline = time.monotonic() + _STOP_WAIT_S
    while time.monotonic() < deadline:
        if read_state(directory) is None:
            print("stopped")
            return 0
        time.sleep(0.05)
    print("asked the daemon to stop; it is still shutting down", file=sys.stderr)
    return 1


def _status(client: DaemonClient, *, raw: bool) -> int:
    status = client.status()
    if raw:
        print(json.dumps(status, indent=2))
        return 0
    print(
        f"{status['state']}  pid {status['pid']}  mode {status['listen_mode']}"
        f"  armed {'yes' if status['armed'] else 'no'}  voice {status['voice_id'] or '-'}"
        f"  floor {status['floor'] or '-'}  protocol {status['protocol']}"
    )
    return 0


def _doctor(directory: Path) -> int:
    failed = 0
    for check in run_checks(directory):
        print(f"{'ok  ' if check.ok else 'FAIL'}  {check.name}: {check.detail}")
        if not check.ok:
            failed += 1
            print(f"      fix: {check.fix}")
    return 1 if failed else 0


def _run(args: argparse.Namespace, directory: Path) -> int:
    command: str = args.command
    if command == "serve":
        return serve(_config(args), directory)
    if command == "start":
        return _start(args, directory)
    if command == "stop":
        return _stop(directory)
    if command == "doctor":
        return _doctor(directory)
    client = DaemonClient.from_state(directory)
    if command == "status":
        return _status(client, raw=args.json)
    if command == "say":
        result = client.speak(" ".join(args.text))
        if result["error"]:
            print(result["error"], file=sys.stderr)
            return 1
        return 0 if result["completed"] else 2
    heard = client.listen(timeout_s=args.timeout)
    if heard["text"] is None:
        print("nothing heard", file=sys.stderr)
        return _NOTHING_HEARD
    print(heard["text"])
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line.

    Parameters
    ----------
    argv : Sequence of str or None, optional
        The arguments after the program name. ``sys.argv`` when None.

    Returns
    -------
    int
        The exit status: 0 on success, 1 on a failure, 2 when ``say`` was cut off, 3 when
        ``listen`` heard nothing.
    """
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        return _run(args, args.state_dir or state_dir())
    except (DaemonError, ConfigError, OSError) as e:
        print(f"fish-voice-daemon: {e}", file=sys.stderr)
        return 1
