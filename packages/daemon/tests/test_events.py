"""The event hub and the ``/v1/events`` stream."""

from __future__ import annotations

import socket
import threading
import time
from typing import Any

from daemon_helpers import Running, eventually

from fish_audio_suite_daemon.hub import EventHub
from fish_audio_suite_voice.session.events import BargedIn, Dropped, Interim, Listening, Speaking


def test_the_hub_numbers_and_stamps_events() -> None:
    hub = EventHub()
    sub = hub.subscribe()
    first = hub.publish("a", x=1)
    second = hub.publish("b")
    assert (first["seq"], second["seq"]) == (1, 2)
    assert first["x"] == 1
    assert first["at"] <= second["at"]
    assert sub.get(0) == first
    assert sub.get(0) == second
    assert sub.get(0) is None


def test_a_slow_client_loses_the_oldest_events_and_is_told() -> None:
    hub = EventHub()
    slow = hub.subscribe(size=3)
    fast = hub.subscribe(size=100)
    for n in range(10):
        hub.publish("tick", n=n)
    marker = slow.get(0)
    assert marker is not None
    assert (marker["type"], marker["dropped"]) == ("overflow", 7)
    kept: list[int] = []
    while (event := slow.get(0)) is not None:
        kept.append(event["n"])
    assert kept == [7, 8, 9]
    assert len(list(iter(lambda: fast.get(0), None))) == 10


def test_the_overflow_marker_comes_first_and_only_once() -> None:
    hub = EventHub()
    sub = hub.subscribe(size=2)
    for n in range(5):
        hub.publish("tick", n=n)
    marker = sub.get(0)
    assert marker is not None
    assert (marker["type"], marker["dropped"]) == ("overflow", 3)
    kept = [sub.get(0), sub.get(0)]
    assert [e["n"] for e in kept if e] == [3, 4]
    assert sub.get(0) is None


def test_get_waits_for_an_event_and_close_wakes_it() -> None:
    hub = EventHub()
    sub = hub.subscribe()
    results: list[Any] = []
    thread = threading.Thread(target=lambda: results.append(sub.get(5)))
    thread.start()
    time.sleep(0.02)
    hub.publish("late")
    thread.join(timeout=2)
    assert results[0]["type"] == "late"
    waiting = threading.Thread(target=lambda: results.append(sub.get(5)))
    waiting.start()
    time.sleep(0.02)
    sub.close()
    waiting.join(timeout=2)
    assert results[1] is None
    assert sub.closed
    sub.put({"type": "ignored"})
    assert sub.get(0) is None
    sub.close()  # twice is harmless
    assert hub.clients == 0


def test_closing_the_hub_closes_every_subscription() -> None:
    hub = EventHub()
    subs = [hub.subscribe(), hub.subscribe()]
    assert hub.clients == 2
    hub.close()
    assert all(sub.closed for sub in subs)
    assert hub.clients == 0
    late = hub.subscribe()  # a client that connects during shutdown
    assert late.closed
    assert hub.clients == 0
    assert late.get(5.0) is None  # returns at once instead of waiting


def test_the_stream_starts_with_hello_then_delivers_events_in_order(running: Running) -> None:
    stream = running.client.events(idle_timeout_s=5)
    assert next(stream) == {"type": "hello", "protocol": 1}
    running.client.speak("hi", session="repo-a")
    seen = [next(stream) for _ in range(5)]
    stream.close()
    assert [e["type"] for e in seen] == ["floor", "state", "speaking", "speak_done", "state"]
    assert [e["seq"] for e in seen] == sorted(e["seq"] for e in seen)
    assert seen[0]["session"] == "repo-a"
    assert (seen[3]["session"], seen[3]["completed"]) == ("repo-a", True)
    assert [seen[1]["state"], seen[4]["state"]] == ["speaking", "idle"]


def test_state_changes_are_events(running: Running) -> None:
    stream = running.client.events(idle_timeout_s=5)
    next(stream)
    running.client.speak("hi")
    states: list[str] = []
    for event in stream:
        if event["type"] == "state":
            states.append(event["state"])
            if event["state"] == "idle":
                break
    stream.close()
    assert states == ["speaking", "idle"]


def test_voice_engine_events_are_forwarded_as_plain_json(running: Running) -> None:
    stream = running.client.events(idle_timeout_s=5)
    next(stream)
    engine = running.engine
    engine.emit(Interim("run the te"))
    engine.emit(Dropped("filler", 2))
    engine.emit(BargedIn())
    engine.emit(Listening())
    seen = {}
    for event in stream:
        seen[event["type"]] = event
        if event["type"] == "listening":
            break
    stream.close()
    assert seen["interim"]["text"] == "run the te"
    assert (seen["dropped"]["reason"], seen["dropped"]["chars"]) == ("filler", 2)
    assert "barged_in" not in seen  # the daemon reports barge-ins from the speak result instead


def test_an_idle_stream_sends_keepalive_comments(running: Running) -> None:
    with socket.create_connection(("127.0.0.1", running.port), timeout=5) as sock:
        sock.sendall(
            (
                f"GET /v1/events HTTP/1.0\r\nHost: 127.0.0.1:{running.port}\r\n"
                f"Authorization: Bearer {running.token}\r\n\r\n"
            ).encode()
        )
        seen = b""
        while seen.count(b": keepalive") < 2:
            chunk = sock.recv(4096)
            assert chunk
            seen += chunk
    head = seen.split(b"\r\n\r\n")[0].lower()
    assert b"200" in head.split(b"\r\n")[0]
    assert b"content-type: text/event-stream" in head


def test_a_client_that_leaves_is_forgotten(running: Running) -> None:
    hub = running.daemon.service.hub
    stream = running.client.events(idle_timeout_s=5)
    next(stream)
    assert hub.clients == 1
    stream.close()
    # The next write to the closed socket fails, which ends the handler.
    eventually(lambda: (hub.publish("poke"), hub.clients == 0)[1])


def test_shutdown_ends_open_streams(running: Running) -> None:
    stream = running.client.events(idle_timeout_s=5)
    next(stream)
    running.client.shutdown()
    list(stream)  # the server ends the stream, so this returns instead of timing out
    running.thread.join(timeout=3)
    assert not running.thread.is_alive()


def test_the_speaking_event_comes_from_the_engine(running: Running) -> None:
    stream = running.client.events(idle_timeout_s=5)
    next(stream)
    running.engine.emit(Speaking())
    assert next(e for e in stream if e["type"] == "speaking")["type"] == "speaking"
    stream.close()


def test_a_client_that_stops_reading_the_stream_is_dropped(running: Running) -> None:
    server = running.daemon._server  # pyright: ignore[reportPrivateUsage]
    assert server is not None
    server.io_timeout_s = 0.2
    hub = running.daemon.service.hub
    stalled = socket.socket()
    stalled.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    stalled.connect(("127.0.0.1", running.port))
    stalled.sendall(
        f"GET /v1/events HTTP/1.1\r\nHost: 127.0.0.1:{running.port}\r\n"
        f"Authorization: Bearer {running.token}\r\n\r\n".encode()
    )
    try:
        eventually(lambda: hub.clients == 1)
        big = "x" * 65536
        deadline = time.monotonic() + 5
        while hub.clients and time.monotonic() < deadline:  # fill every buffer, never read
            hub.publish("interim", text=big)
            time.sleep(0.001)
        eventually(lambda: hub.clients == 0)
    finally:
        stalled.close()
