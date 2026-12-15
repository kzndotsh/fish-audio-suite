"""The HTTP layer: bearer auth, host and origin checks, JSON routes and the event stream."""

from __future__ import annotations

import contextlib
import hmac
import json
import logging
import math
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Final, cast
from urllib.parse import parse_qs

from fish_audio_suite_daemon.protocol import KEEPALIVE_S, MAX_BODY_BYTES, PROTOCOL
from fish_audio_suite_daemon.service import DaemonService, ServiceError

__all__ = ["DaemonHttpServer"]

_log = logging.getLogger(__name__)

type Body = dict[str, Any]
type Route = Callable[[DaemonService, Body], tuple[int, Body]]


def _text(body: Body, name: str) -> str:
    value = body.get(name)
    if not isinstance(value, str):
        raise ServiceError(400, "bad_request", f"{name} must be a string")
    return value


def _opt_text(body: Body, name: str) -> str | None:
    return None if body.get(name) is None else _text(body, name)


def _flag(body: Body, name: str, *, default: bool) -> bool:
    value = body.get(name, default)
    if not isinstance(value, bool):
        raise ServiceError(400, "bad_request", f"{name} must be true or false")
    return value


def _seconds(body: Body, name: str) -> float | None:
    value = body.get(name)
    if value is None:
        return None
    seconds = None
    if not isinstance(value, bool) and isinstance(value, int | float):
        with contextlib.suppress(OverflowError):  # an integer too large for a float
            seconds = float(value)
    # NaN and infinity come through json.loads, and NaN would compare as no timeout at all.
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        raise ServiceError(400, "bad_request", f"{name} must be a number of seconds, 0 or more")
    return seconds


def _status(service: DaemonService, _body: Body) -> tuple[int, Body]:
    return 200, service.status()


def _speak(service: DaemonService, body: Body) -> tuple[int, Body]:
    wait = _flag(body, "wait", default=True)
    result = service.speak(
        _text(body, "text"),
        session=_opt_text(body, "session"),
        wait=wait,
        final=_flag(body, "final", default=False),
        unless_mod=_flag(body, "unless_mod", default=False),
    )
    return (200 if wait else 202), result


def _listen(service: DaemonService, body: Body) -> tuple[int, Body]:
    timeout_s = _seconds(body, "timeout_s")
    return 200, service.listen(session=_opt_text(body, "session"), timeout_s=timeout_s)


def _converse(service: DaemonService, body: Body) -> tuple[int, Body]:
    return 200, service.converse(
        _text(body, "text"),
        session=_opt_text(body, "session"),
        listen=_flag(body, "listen", default=True),
        timeout_s=_seconds(body, "timeout_s"),
    )


def _mute(service: DaemonService, body: Body) -> tuple[int, Body]:
    if "muted" not in body:
        raise ServiceError(400, "bad_request", "muted must be true or false")
    return 200, service.set_muted(_flag(body, "muted", default=False))


def _speak_stream(service: DaemonService, body: Body) -> tuple[int, Body]:
    return 202, service.speak_stream(
        session=_text(body, "session"),
        stream=_text(body, "stream"),
        text=_opt_text(body, "text") or "",
        end=_flag(body, "end", default=False),
    )


def _working(service: DaemonService, body: Body) -> tuple[int, Body]:
    found = body.get("input")
    if found is not None and not isinstance(found, dict):
        raise ServiceError(400, "bad_request", "input must be an object")
    tool_input = cast("dict[str, object] | None", found)
    return 200, service.working(
        _text(body, "session"),
        tool=_opt_text(body, "tool"),
        tool_input=tool_input,
        done=_flag(body, "done", default=False),
        at=_seconds(body, "at"),
        tool_id=_opt_text(body, "tool_id"),
        finished=_flag(body, "finished", default=False),
    )


def _mod(service: DaemonService, body: Body) -> tuple[int, Body]:
    if "attached" not in body:
        raise ServiceError(400, "bad_request", "attached must be true or false")
    mode = _opt_text(body, "speak_mode")  # only a missing mode means the default
    mode = "all" if mode is None else mode
    raw = body.get("aliases", [])
    if not isinstance(raw, list) or not all(isinstance(a, str) for a in cast("list[object]", raw)):
        raise ServiceError(400, "bad_request", "aliases must be a list of strings")
    return 200, service.set_mod(
        _text(body, "session"),
        attached=_flag(body, "attached", default=False),
        speak_mode=mode,
        aliases=cast("list[str]", raw),
    )


ROUTES: Final[dict[tuple[str, str], Route]] = {
    ("GET", "/v1/status"): _status,
    ("POST", "/v1/speak"): _speak,
    ("POST", "/v1/listen"): _listen,
    ("POST", "/v1/converse"): _converse,
    ("POST", "/v1/speak/stream"): _speak_stream,
    ("POST", "/v1/mod"): _mod,
    ("POST", "/v1/working"): _working,
    ("POST", "/v1/play"): lambda s, b: (202, s.play(_text(b, "sound"))),
    ("POST", "/v1/stop"): lambda s, b: (200, s.stop(session=_opt_text(b, "session"))),
    ("POST", "/v1/mute"): _mute,
    ("POST", "/v1/voice"): lambda s, b: (200, s.set_voice(_text(b, "voice_id"))),
    ("POST", "/v1/listen-mode"): lambda s, b: (200, s.set_listen_mode(_text(b, "mode"))),
    ("POST", "/v1/floor"): lambda s, b: (200, s.claim_floor(_text(b, "session"))),
    ("POST", "/v1/arm"): lambda s, b: (200, s.arm(timeout_s=_seconds(b, "timeout_s"))),
    ("POST", "/v1/disarm"): lambda s, _b: (200, s.disarm()),
    ("POST", "/v1/shutdown"): lambda s, _b: (200, s.request_shutdown()),
}
EVENTS_PATH: Final = "/v1/events"
POLL_PATH: Final = "/v1/events/poll"
MAX_POLL_S: Final = 25.0
"""The longest one ``/v1/events/poll`` waits, so it ends before a client's own 30 s timeout."""
DEFAULT_POLL_S: Final = 20.0
IO_TIMEOUT_S: Final = 30.0
"""How long one socket read or write may block before the connection is dropped."""


class _Handler(BaseHTTPRequestHandler):
    server_version = "fish-voice-daemon"
    _body_read = True  # set per request by _handle; read or drained before a reply

    def version_string(self) -> str:
        """Name the daemon and nothing else: no Python version in the ``Server`` header."""
        return self.server_version

    def setup(self) -> None:
        """Bound every socket read and write, so a stalled client cannot hold a thread forever."""
        super().setup()
        self.connection.settimeout(self._daemon.io_timeout_s)

    @property
    def _daemon(self) -> DaemonHttpServer:
        server = self.server
        if not isinstance(server, DaemonHttpServer):
            raise TypeError("the handler belongs to a DaemonHttpServer")
        return server

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - the base signature
        _log.debug(format, *args)

    def do_GET(self) -> None:
        """Answer a GET."""
        self._handle("GET")

    def do_POST(self) -> None:
        """Answer a POST."""
        self._handle("POST")

    def do_PUT(self) -> None:
        """Refuse a PUT, after the same checks."""
        self._handle("PUT")

    def do_DELETE(self) -> None:
        """Refuse a DELETE, after the same checks."""
        self._handle("DELETE")

    def do_PATCH(self) -> None:
        """Refuse a PATCH, after the same checks."""
        self._handle("PATCH")

    def do_OPTIONS(self) -> None:
        """Refuse an OPTIONS, after the same checks."""
        self._handle("OPTIONS")

    # -- plumbing ------------------------------------------------------------------------

    def _send(self, status: int, body: Body, headers: dict[str, str] | None = None) -> None:
        payload = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(payload)

    def _fail(self, status: int, code: str, message: str, *, fatal: bool = False) -> None:
        self._drain()
        extra = {"WWW-Authenticate": "Bearer"} if status == 401 else None
        self._send(status, {"error": code, "message": message, "fatal": fatal}, extra)

    def _guard(self) -> bool:
        """Apply the origin, host and token checks. Send the refusal and say False on failure."""
        if self.headers.get("Origin") is not None:
            self._fail(403, "forbidden_origin", "browser requests are not accepted")
            return False
        if self.headers.get("Host", "") not in self._daemon.allowed_hosts:
            self._fail(403, "forbidden_host", "the Host header must be 127.0.0.1 or localhost")
            return False
        header = self.headers.get("Authorization", "")
        scheme, _, given = header.partition(" ")
        expected = self._daemon.token.encode("utf-8")
        if scheme.lower() != "bearer" or not hmac.compare_digest(
            given.strip().encode("utf-8"), expected
        ):
            self._fail(401, "unauthorized", "a valid bearer token is required")
            return False
        return True

    def _drain(self) -> None:
        """Read a request body nobody read, so closing the socket does not reset it.

        A refusal sent before the body is read leaves it unread. Windows answers a close
        with unread bytes with a reset, and the client can lose the refusal to it.
        """
        if self._body_read:
            return
        self._body_read = True
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
        except ValueError:
            return
        if 0 < length <= MAX_BODY_BYTES:
            self.rfile.read(length)

    def _read_body(self) -> Body | None:
        """Read a JSON object body. Send the refusal and return None when it is not one."""
        self._body_read = True
        raw_length = self.headers.get("Content-Length", "0") or "0"
        try:
            length = int(raw_length)
        except ValueError:
            length = -1
        if length < 0:
            self._fail(400, "bad_request", "Content-Length must be a number")
            return None
        if length > MAX_BODY_BYTES:
            self._fail(413, "too_large", f"the body may be at most {MAX_BODY_BYTES} bytes")
            return None
        if length == 0:
            return {}
        try:
            body = json.loads(self.rfile.read(length))
        except (ValueError, RecursionError):  # RecursionError: nested past the parser's limit
            self._fail(400, "bad_json", "the body is not valid JSON")
            return None
        if not isinstance(body, dict):
            self._fail(400, "bad_json", "the body must be a JSON object")
            return None
        return body  # pyright: ignore[reportUnknownVariableType]

    def _handle(self, method: str) -> None:
        self._body_read = False
        if not self._guard():
            return
        path, _, query = self.path.partition("?")
        service = self._daemon.service
        if service.shutdown_requested.is_set():
            # A start that sees this daemon still answering would leave it to exit and start
            # nothing. Refused, it counts as gone, and the start runs a new daemon at once.
            self._fail(503, "shutting_down", "the daemon is shutting down")
            return
        service.touch()
        if method == "GET" and path == EVENTS_PATH:
            self._stream()
            return
        if method == "GET" and path == POLL_PATH:
            self._poll(query)
            return
        route = ROUTES.get((method, path))
        if route is None:
            known = path in {EVENTS_PATH, POLL_PATH} or any(p == path for _, p in ROUTES)
            if known:
                self._fail(405, "method_not_allowed", f"{method} is not allowed on {path}")
            else:
                self._fail(404, "not_found", f"no route {path}")
            return
        body = self._read_body() if method == "POST" else {}
        if body is None:
            return
        try:
            status, result = route(service, body)
        except ServiceError as e:
            self._fail(e.status, e.code, str(e), fatal=e.fatal)
        except Exception:  # noqa: BLE001 - one bad request must not end the daemon
            _log.exception("unhandled error on %s %s", method, path)
            self._fail(500, "internal", "the daemon failed on this request")
        else:
            self._send(status, result)

    def _poll(self, query: str) -> None:
        """Answer ``GET /v1/events/poll``: the events after ``after``, waiting for one if none."""
        params = parse_qs(query)
        hub = self._daemon.service.hub
        try:
            after = int(params["after"][0]) if "after" in params else None
            wait = float(params["timeout_s"][0]) if "timeout_s" in params else DEFAULT_POLL_S
        except ValueError:
            after, wait = -1, -1.0
        if (after is not None and after < 0) or not 0 <= wait < math.inf:
            self._fail(400, "bad_request", "after and timeout_s must be numbers, 0 or more")
            return
        if after is None:  # no cursor yet: say where the stream is now, and wait for nothing
            self._send(200, {"events": [], "seq": hub.seq, "lost": 0})
            return
        events, seq, lost = hub.poll(after, min(wait, MAX_POLL_S))
        self._send(200, {"events": events, "seq": seq, "lost": lost})

    def _stream(self) -> None:
        subscription = self._daemon.service.hub.subscribe()
        try:
            with contextlib.suppress(OSError):  # the client went away
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(self._frame({"type": "hello", "protocol": PROTOCOL}))
                self.wfile.flush()
                while not subscription.closed:
                    event = subscription.get(self._daemon.keepalive_s)
                    self.wfile.write(self._frame(event) if event else b": keepalive\n\n")
                    self.wfile.flush()
        finally:
            subscription.close()
            self.close_connection = True

    @staticmethod
    def _frame(event: Body) -> bytes:
        return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()


class DaemonHttpServer(ThreadingHTTPServer):
    """A loopback HTTP server for one ``DaemonService``.

    Parameters
    ----------
    service : DaemonService
        What the routes call.
    token : str
        The bearer token every request must carry.
    port : int, optional
        The port to bind on 127.0.0.1. 0 picks a free one.
    keepalive_s : float, optional
        How often an idle event stream sends a comment line.
    io_timeout_s : float, optional
        How long one socket read or write may block. A client that sends its request too
        slowly, or stops reading the event stream, is dropped after it.

    Attributes
    ----------
    service : DaemonService
        As the parameter.
    token : str
        As the parameter.
    keepalive_s : float
        As the parameter.
    io_timeout_s : float
        As the parameter.
    allowed_hosts : frozenset of str
        The ``Host`` header values that are accepted, which block DNS rebinding.
    """

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        service: DaemonService,
        token: str,
        *,
        port: int = 0,
        keepalive_s: float = KEEPALIVE_S,
        io_timeout_s: float = IO_TIMEOUT_S,
    ) -> None:
        super().__init__(("127.0.0.1", port), _Handler)
        self.service: DaemonService = service
        self.token: str = token
        self.keepalive_s: float = keepalive_s
        self.io_timeout_s: float = io_timeout_s
        bound = self.server_address[1]
        self.allowed_hosts: frozenset[str] = frozenset({f"127.0.0.1:{bound}", f"localhost:{bound}"})

    @property
    def port(self) -> int:
        """The port the server is bound to."""
        return int(self.server_address[1])
