"""The HTTP layer: auth, host and origin checks, routing and body handling."""

from __future__ import annotations

import socket

import pytest
from daemon_helpers import Running

from fish_audio_suite_daemon import PROTOCOL


def test_status_needs_the_bearer_token(running: Running) -> None:
    status, body, headers = running.raw("GET", "/v1/status", token=None)
    assert status == 401
    assert body["error"] == "unauthorized"
    assert headers["WWW-Authenticate"] == "Bearer"
    status, _, _ = running.raw("GET", "/v1/status", token="not-the-token")
    assert status == 401
    status, body, _ = running.raw("GET", "/v1/status")
    assert status == 200
    assert body["protocol"] == PROTOCOL


def test_a_token_of_another_scheme_or_length_is_refused(running: Running) -> None:
    for header in (
        "Basic " + running.token,
        running.token,
        "Bearer ",
        "Bearer " + running.token + "x",
    ):
        status, _, _ = running.raw(
            "GET", "/v1/status", token=None, headers={"Authorization": header}
        )
        assert status == 401, header


def test_every_route_is_behind_the_token(running: Running) -> None:
    for method, path in (("POST", "/v1/speak"), ("POST", "/v1/shutdown"), ("GET", "/v1/events")):
        status, _, _ = running.raw(method, path, {} if method == "POST" else None, token=None)
        assert status == 401, path
    # Even an unknown path asks for the token first, so the API cannot be mapped without it.
    assert running.raw("GET", "/nope", token=None)[0] == 401


def test_a_request_with_an_origin_header_is_refused_even_with_the_token(running: Running) -> None:
    status, body, _ = running.raw("GET", "/v1/status", headers={"Origin": "http://evil.example"})
    assert status == 403
    assert body["error"] == "forbidden_origin"


@pytest.mark.parametrize(
    "host", ["evil.example", "127.0.0.1", "localhost", "127.0.0.1:1", "[::1]:80"]
)
def test_a_host_that_is_not_loopback_with_this_port_is_refused(running: Running, host: str) -> None:
    status, body, _ = running.raw("GET", "/v1/status", host=host)
    assert status == 403
    assert body["error"] == "forbidden_host"


def test_both_loopback_host_names_are_accepted(running: Running) -> None:
    assert running.raw("GET", "/v1/status", host=f"127.0.0.1:{running.port}")[0] == 200
    assert running.raw("GET", "/v1/status", host=f"localhost:{running.port}")[0] == 200


def test_a_request_without_a_host_header_is_refused(running: Running) -> None:
    with socket.create_connection(("127.0.0.1", running.port), timeout=5) as sock:
        sock.sendall(
            f"GET /v1/status HTTP/1.0\r\nAuthorization: Bearer {running.token}\r\n\r\n".encode()
        )
        assert sock.recv(64).startswith(b"HTTP/1.0 403")


def test_unknown_routes_are_404_and_wrong_methods_405(running: Running) -> None:
    status, body, _ = running.raw("GET", "/v1/nothing")
    assert (status, body["error"]) == (404, "not_found")
    assert running.raw("GET", "/")[0] == 404
    status, body, _ = running.raw("POST", "/v1/status", {})
    assert (status, body["error"]) == (405, "method_not_allowed")
    assert running.raw("GET", "/v1/speak")[0] == 405
    assert running.raw("PUT", "/v1/speak", {})[0] == 405
    assert running.raw("DELETE", "/v1/status")[0] == 405
    assert running.raw("POST", "/v1/events", {})[0] == 405
    assert running.raw("PATCH", "/v1/speak", {})[0] == 405
    assert running.raw("OPTIONS", "/v1/status")[0] == 405
    # The other verbs pass the same checks before their 405.
    assert running.raw("PATCH", "/v1/speak", {}, token="wrong")[0] == 401


def test_a_query_string_does_not_change_the_route(running: Running) -> None:
    assert running.raw("GET", "/v1/status?x=1")[0] == 200


def test_bad_json_is_a_400(running: Running) -> None:
    deep = b"[" * 100_000  # past the parser's recursion limit
    for payload in (b"{not json", b"\xff\xfe", b"[1, 2]", b'"text"', b"null", deep):
        status, body, _ = running.raw("POST", "/v1/speak", payload)
        assert (status, body["error"]) == (400, "bad_json"), payload


def test_an_empty_body_is_an_empty_object(running: Running) -> None:
    status, body, _ = running.raw("POST", "/v1/disarm")
    assert (status, body) == (200, {"armed": False})


def test_a_body_over_the_limit_is_refused_unread(running: Running) -> None:
    with socket.create_connection(("127.0.0.1", running.port), timeout=5) as sock:
        sock.sendall(
            (
                f"POST /v1/speak HTTP/1.0\r\nHost: 127.0.0.1:{running.port}\r\n"
                f"Authorization: Bearer {running.token}\r\nContent-Length: 99999999\r\n\r\n"
            ).encode()
        )
        assert sock.recv(64).startswith(b"HTTP/1.0 413")


def test_a_bad_content_length_is_a_400(running: Running) -> None:
    status, body, _ = running.raw("POST", "/v1/speak", {}, headers={"Content-Length": "abc"})
    assert (status, body["error"]) == (400, "bad_request")
    status, body, _ = running.raw("POST", "/v1/speak", {}, headers={"Content-Length": "-5"})
    assert status == 400


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/speak", {}),
        ("/v1/speak", {"text": 5}),
        ("/v1/speak", {"text": "hi", "wait": "yes"}),
        ("/v1/speak", {"text": "hi", "session": 7}),
        ("/v1/speak", {"text": "   "}),
        ("/v1/listen", {"timeout_s": -1}),
        ("/v1/listen", {"timeout_s": "soon"}),
        ("/v1/listen", {"timeout_s": True}),
        ("/v1/listen", {"timeout_s": float("nan")}),
        ("/v1/listen", {"timeout_s": float("inf")}),
        ("/v1/listen", {"timeout_s": 10**400}),
        ("/v1/arm", {"timeout_s": float("nan")}),
        ("/v1/converse", {"text": "hi", "listen": "no"}),
        ("/v1/mute", {}),
        ("/v1/mute", {"muted": "yes"}),
        ("/v1/voice", {"voice_id": "  "}),
        ("/v1/voice", {}),
        ("/v1/listen-mode", {}),
        ("/v1/listen-mode", {"mode": 3}),
        ("/v1/listen-mode", {"mode": "push"}),
        ("/v1/floor", {"session": ""}),
        ("/v1/floor", {"session": "x" * 201}),
        ("/v1/arm", {"timeout_s": -2}),
        ("/v1/play", {}),
        ("/v1/play", {"sound": 3}),
        ("/v1/play", {"sound": "kazoo"}),
    ],
)
def test_a_bad_field_is_a_400(running: Running, path: str, body: dict[str, object]) -> None:
    status, data = running.post(path, body)
    assert status == 400, data
    assert data["error"] == "bad_request"
    assert data["fatal"] is False


def test_the_listen_mode_route_switches_the_mode(running: Running) -> None:
    status, body, _ = running.raw("POST", "/v1/listen-mode", {"mode": "always-on"})
    assert (status, body) == (200, {"listen_mode": "always-on", "armed": False})


def test_a_failure_inside_a_route_is_a_500_and_the_daemon_carries_on(
    running: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom() -> dict[str, object]:
        raise ZeroDivisionError

    monkeypatch.setattr(running.daemon.service, "status", boom)
    status, body, _ = running.raw("GET", "/v1/status")
    assert (status, body["error"]) == (500, "internal")
    monkeypatch.undo()
    assert running.raw("GET", "/v1/status")[0] == 200


def test_the_server_names_nothing_about_python(running: Running) -> None:
    _, _, headers = running.raw("GET", "/v1/status")
    assert headers["Server"] == "fish-voice-daemon"


def test_a_refused_request_with_a_body_still_gets_its_refusal(running: Running) -> None:
    # The body is read before the refusal, so the close does not reset the client's read.
    big = {"text": "x" * 900_000}  # more than the socket buffers hold
    for _ in range(5):
        status, body, _ = running.raw("POST", "/v1/status", big)
        assert (status, body["error"]) == (405, "method_not_allowed")
        status, body, _ = running.raw("POST", "/v1/nothing", big)
        assert (status, body["error"]) == (404, "not_found")
        status, body, _ = running.raw("POST", "/v1/speak", big, token="wrong")
        assert status == 401


def test_a_daemon_shutting_down_refuses_so_a_start_does_not_count_it(running: Running) -> None:
    import threading

    from fish_audio_suite_daemon.client import answers

    service = running.daemon.service
    # Answered first, so the daemon's watcher already holds the real event before the swap.
    assert running.raw("GET", "/v1/status")[0] == 200
    kept = service.shutdown_requested
    # A set event of its own: the server sees a shutdown, the watcher keeps serving.
    stopping = threading.Event()
    stopping.set()
    service.shutdown_requested = stopping
    try:
        status, body, _ = running.raw("GET", "/v1/status")
        assert (status, body["error"]) == (503, "shutting_down")
        assert not answers(running.daemon.state)
    finally:
        service.shutdown_requested = kept
    assert answers(running.daemon.state)
