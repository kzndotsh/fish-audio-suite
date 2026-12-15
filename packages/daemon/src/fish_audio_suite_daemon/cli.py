"""The ``fish-voice-daemon`` command."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TextIO, cast

from fish_audio_suite_daemon import user_service
from fish_audio_suite_daemon.client import DaemonClient, DaemonError
from fish_audio_suite_daemon.config import (
    ConfigError,
    DaemonConfig,
    env_file_path,
    env_file_problem,
    load_daemon_config,
    state_dir,
)
from fish_audio_suite_daemon.doctor import run_checks
from fish_audio_suite_daemon.earcons import EARCONS
from fish_audio_suite_daemon.holding import tool_input_summary
from fish_audio_suite_daemon.launch import start_background
from fish_audio_suite_daemon.protocol import LISTEN_MODES
from fish_audio_suite_daemon.state import (
    StateFolderError,
    folder_problem,
    read_state,
    remove_state,
)
from fish_audio_suite_daemon.tail import follow

__all__ = ["main"]

_STOP_WAIT_S = 10.0
_HOOK_TIMEOUT_S = 0.3
"""The connect and reply timeout of ``play`` and ``hush``, which hooks run."""
_HOOK_STDIN_S = 1.0
"""How long ``hush --hook-stdin`` waits for the hook's JSON before it hushes everything."""
_HOOK_STDIN_BYTES = 1 << 20
"""The most hook JSON ``hush --hook-stdin`` reads; longer input hushes everything."""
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
        p.add_argument(
            "--env-file",
            type=Path,
            metavar="FILE",
            help="load FISH_* values from this user-only dotenv file (overrides env_file)",
        )
    sub.add_parser("stop", help="stop what it is doing, then shut the daemon down")
    hush = sub.add_parser(
        "hush", help="stop the speech and the listen in progress; the daemon keeps running"
    )
    hush.add_argument(
        "--session",
        help="stop only this Claude Code session's calls (default or blank: everything)",
    )
    hush.add_argument(
        "--hook-stdin",
        action="store_true",
        help="read the session from a Claude Code hook's JSON on stdin (session_id); "
        "everything when it has none",
    )
    sub.add_parser(
        "working",
        help="for a Claude Code hook: read its JSON on stdin and tell the daemon which tool "
        "runs (PreToolUse) or that the turn is over (Stop), for the holding phrases",
    )
    play = sub.add_parser("play", help="play an earcon through the daemon, silently if none runs")
    play.add_argument("sound", choices=sorted(EARCONS))
    status = sub.add_parser("status", help="show what the daemon is doing")
    status.add_argument("--json", action="store_true", help="print the raw status")
    say = sub.add_parser("say", help="speak text through the daemon")
    say.add_argument("--session", help="the Claude Code session that speaks")
    say.add_argument(
        "--final",
        action="store_true",
        help="the end of the session's turn: skip it when the session spoke during the turn",
    )
    say.add_argument("text", nargs="+")
    listen = sub.add_parser("listen", help="print one thing the user says")
    listen.add_argument("--timeout", type=float, metavar="S", help="give up after S seconds")
    service = sub.add_parser(
        "service", help="run the daemon as a user service (systemd on Linux, launchd on macOS)"
    )
    actions = service.add_subparsers(dest="action", required=True)
    install = actions.add_parser("install", help="write the unit or plist, enable it and start it")
    install.add_argument(
        "--print", action="store_true", help="show the unit or plist, and install nothing"
    )
    install.add_argument(
        "--env-file",
        type=Path,
        metavar="FILE",
        help="the user-only dotenv file the service loads (default: env_file in daemon.toml, "
        "else daemon.env in the config folder)",
    )
    actions.add_parser("uninstall", help="stop the service and remove its file")
    actions.add_parser("status", help="say whether the service is installed and running")
    tail = sub.add_parser(
        "tail", help="print each thing the user says as 'heard: <text>', one line each, forever"
    )
    tail.add_argument("--session", help="only utterances addressed to this session")
    tail.add_argument(
        "--unless-mod",
        action="store_true",
        help="print nothing for a session that has the hands-free mod attached",
    )
    sub.add_parser("doctor", help="check this machine, with a fix for each problem")
    return parser


def _config(args: argparse.Namespace) -> DaemonConfig:
    config = load_daemon_config()
    if getattr(args, "listen_mode", None):
        config = replace(config, listen_mode=args.listen_mode)
    if getattr(args, "idle_exit", None) is not None:
        config = replace(config, idle_exit_s=max(0.0, args.idle_exit))
    if getattr(args, "env_file", None) is not None:
        config = replace(config, env_file=args.env_file.expanduser().absolute())
    return config


def _start(args: argparse.Namespace, directory: Path) -> int:
    config = _config(args)
    env_file = env_file_path(config)
    if env_file is not None:  # say so here: the detached daemon would only log it
        problem = env_file_problem(env_file)
        if problem is not None:
            raise ConfigError(problem)
    state, started = start_background(
        directory,
        listen_mode=args.listen_mode,
        idle_exit_s=args.idle_exit,
        env_file=config.env_file if args.env_file is not None else None,
    )
    if started:
        print(f"started on port {state.port} (pid {state.pid})")
    else:
        print(f"already running on port {state.port} (pid {state.pid})")
    return 0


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


def _hook_event(stream: TextIO | None) -> dict[str, object] | None:
    """Return a hook's JSON input as a dict, or None for anything else.

    The read runs on a daemon thread with a deadline, so a hook whose stdin never closes does
    not wait. Input that is not a JSON object, or is too long, is None: a hook must never fail.
    """
    box: list[bytes] = []

    def read() -> None:
        if stream is None:  # no stdin at all
            return
        with contextlib.suppress(Exception):
            box.append(stream.buffer.read(_HOOK_STDIN_BYTES + 1))

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    reader.join(_HOOK_STDIN_S)
    if not box or len(box[0]) > _HOOK_STDIN_BYTES:
        return None
    try:
        event: object = json.loads(box[0])
    except (ValueError, RecursionError):  # RecursionError: arrays or objects nested too deep
        return None
    if not isinstance(event, dict):
        return None
    return cast("dict[str, object]", event)


def _hook_session(stream: TextIO | None) -> str | None:
    """Return ``session_id`` from a hook's JSON input, or None for anything else.

    A hook whose stdin never closes still hushes (everything) at once, and input with no
    usable ``session_id`` is None too.
    """
    return _event_session(_hook_event(stream))


def _event_session(event: dict[str, object] | None) -> str | None:
    found = None if event is None else event.get("session_id")
    if not isinstance(found, str):
        return None
    return found.strip() or None


def _working(directory: Path, event: dict[str, object] | None, at: float) -> int:
    """Pass a tool or turn hook (``PreToolUse``, ``PostToolUse``, ``Stop``...) on to the daemon: quick, silent, and 0 always."""
    session = _event_session(event)
    if event is None or session is None:
        return 0
    name = event.get("hook_event_name")
    tool = event.get("tool_name")
    try:
        client = DaemonClient.from_state(directory, timeout_s=_HOOK_TIMEOUT_S)
        tool_id = event.get("tool_use_id")
        tool_id = tool_id if isinstance(tool_id, str) else None
        if name == "PreToolUse" and isinstance(tool, str) and tool.strip():
            client.working(
                session,
                tool=tool,
                tool_input=tool_input_summary(event.get("tool_input")),
                at=at,
                tool_id=tool_id,
            )
        elif name in ("PostToolUse", "PostToolUseFailure") and isinstance(tool, str):
            client.working(session, tool=tool, at=at, tool_id=tool_id, finished=True)
        elif name in ("Stop", "StopFailure", "SessionEnd"):
            client.working(session, done=True, at=at)
    except (DaemonError, OSError, ValueError):
        pass  # no daemon, an unsafe folder, a slow or garbled reply: a hook must never fail or wait
    return 0


def _hook(directory: Path, command: str, sound: str | None, session: str | None = None) -> int:
    """Run ``hush`` or ``play`` for a hook: quick, silent, and 0 whatever happens."""
    try:
        client = DaemonClient.from_state(directory, timeout_s=_HOOK_TIMEOUT_S)
        if command == "play" and sound is not None:
            client.play(sound)
        else:
            client.stop(session=session)
    except (DaemonError, OSError, ValueError):
        pass  # no daemon, an unsafe folder, a slow or garbled reply: a hook must never fail or wait
    return 0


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


def _tail(args: argparse.Namespace, directory: Path) -> int:
    with contextlib.suppress(KeyboardInterrupt):
        follow(directory, session=args.session, unless_mod=args.unless_mod)
    return 0


def _service(args: argparse.Namespace) -> int:
    action: str = args.action
    env_file: Path | None = getattr(args, "env_file", None)
    if action == "install" and env_file is None:
        env_file = load_daemon_config().env_file  # the file a hand-started daemon would read
    service = user_service.plan(env_file=env_file, state_dir=args.state_dir)
    if service.kind == "unsupported":
        print(
            "fish-voice-daemon: a user service is not supported on this platform yet "
            "(Linux uses systemd, macOS launchd)",
            file=sys.stderr,
        )
        return 1
    if action == "status":
        found = user_service.status(service)
        print(found.detail)
        return 0 if found.installed else 1
    if action == "uninstall":
        print(user_service.uninstall(service))
        return 0
    if args.print:
        print(f"would write {service.path}", file=sys.stderr)
        print(user_service.render(service), end="")
        return 0
    print(user_service.install(service))
    return 0


def _run(args: argparse.Namespace, directory: Path) -> int:
    command: str = args.command
    if command == "service":
        return _service(args)
    if command == "tail":
        return _tail(args, directory)
    if command == "serve":
        from fish_audio_suite_daemon.runner import serve  # noqa: PLC0415 - heavy: audio libraries

        return serve(_config(args), directory)
    if command in ("hush", "play"):
        session = (getattr(args, "session", None) or "").strip() or None  # blank: everything
        if session is None and getattr(args, "hook_stdin", False):
            session = _hook_session(sys.stdin)
        return _hook(directory, command, getattr(args, "sound", None), session)
    if command == "working":
        started = time.time()  # before the read: hooks run in the background, out of order
        return _working(directory, _hook_event(sys.stdin), started)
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
        result = client.speak(" ".join(args.text), session=args.session, final=args.final)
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
        ``listen`` heard nothing. ``play`` and ``hush`` are 0 whether or not a daemon runs.
    """
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        return _run(args, args.state_dir or state_dir())
    except (DaemonError, ConfigError, user_service.ServiceError, OSError) as e:
        print(f"fish-voice-daemon: {e}", file=sys.stderr)
        return 1
