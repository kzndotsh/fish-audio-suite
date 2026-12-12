"""``DaemonService`` without HTTP: the idle exit and its edges."""

from __future__ import annotations

from typing import Any

import pytest
from daemon_helpers import FakeEngine, eventually

from fish_audio_suite_daemon import DaemonConfig, ListenMode
from fish_audio_suite_daemon.service import DaemonService, ServiceError


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _service(
    idle: float, clock: Clock, engine: FakeEngine | None = None, mode: ListenMode = "toggle"
) -> DaemonService:
    config = DaemonConfig(listen_mode=mode, idle_exit_s=idle)
    return DaemonService(engine or FakeEngine(), config, clock=clock)


def test_idle_exit_is_off_by_default() -> None:
    clock = Clock()
    service = _service(0, clock)
    clock.now += 10_000
    assert service.idle_expired() is False


def test_the_daemon_expires_after_idle_exit_seconds_without_a_request() -> None:
    clock = Clock()
    service = _service(60, clock)
    clock.now += 59
    assert service.idle_expired() is False
    service.touch()
    clock.now += 59
    assert service.idle_expired() is False
    clock.now += 2
    assert service.idle_expired() is True


def test_a_client_an_armed_listen_or_a_busy_engine_keeps_it_alive() -> None:
    clock = Clock()
    engine = FakeEngine()
    service = _service(60, clock, engine, "always-on")
    clock.now += 600
    sub = service.hub.subscribe()
    assert service.idle_expired() is False
    sub.close()
    assert service.idle_expired() is True
    service.arm()
    eventually(lambda: engine.state == "listening")
    assert service.idle_expired() is False
    service.disarm()
    assert service.idle_expired() is True
    service.close()


@pytest.mark.parametrize(
    ("method", "args", "kwargs"),
    [
        ("speak", (" ",), {}),
        ("converse", ("",), {}),
        ("claim_floor", ("  ",), {}),
        ("speak", ("hi",), {"session": "x" * 500}),
    ],
)
def test_a_blank_text_or_session_is_a_400(
    method: str, args: tuple[str, ...], kwargs: dict[str, str]
) -> None:
    service = _service(0, Clock())
    with pytest.raises(ServiceError) as raised:
        getattr(service, method)(*args, **kwargs)
    assert (raised.value.status, raised.value.code, raised.value.fatal) == (
        400,
        "bad_request",
        False,
    )


def test_a_closed_engine_is_a_503() -> None:
    class Closed(FakeEngine):
        def listen(self, timeout_s: float | None = None, *, call: object = None) -> None:
            raise RuntimeError("the voice engine is closed")

    service = DaemonService(Closed(), DaemonConfig())
    with pytest.raises(ServiceError) as raised:
        service.listen()
    assert (raised.value.status, raised.value.code) == (503, "engine_closed")


def test_a_background_listen_that_crashes_ends_and_says_so() -> None:
    class Broken(FakeEngine):
        def listen(self, timeout_s: float | None = None, *, call: object = None) -> None:
            raise KeyError("boom")

    service = DaemonService(Broken(), DaemonConfig())
    sub = service.hub.subscribe()
    service.arm()
    eventually(lambda: service.status()["armed"] is False)
    types: list[Any] = []
    while (event := sub.get(0)) is not None:
        types.append((event["type"], event.get("code")))
    assert ("error", "internal") in types
