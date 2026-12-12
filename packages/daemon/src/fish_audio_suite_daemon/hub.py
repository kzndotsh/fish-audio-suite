"""Fan-out of daemon events to the clients of ``/v1/events``, each with a bounded queue."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Final

__all__ = ["EventHub", "Subscription"]

type Payload = dict[str, Any]

DEFAULT_QUEUE: Final = 256
REPLAY: Final = 512
"""How many recent events the hub keeps for ``poll``, which clients without a stream use."""


class Subscription:
    """One client's queue of events.

    Parameters
    ----------
    hub : EventHub
        The hub that feeds it.
    size : int
        How many events it holds. When it is full the oldest is dropped.

    Notes
    -----
    After a drop, the next ``get`` returns an ``overflow`` event first, saying how many were
    lost, so a client knows its view has a gap.
    """

    def __init__(self, hub: EventHub, size: int) -> None:
        self._hub = hub
        self._queue: deque[Payload] = deque(maxlen=size)
        self._cond = threading.Condition()
        self._dropped = 0
        self._closed = False

    @property
    def closed(self) -> bool:
        """Whether the subscription has ended."""
        return self._closed

    def put(self, event: Payload) -> None:
        """Queue an event, dropping the oldest one when the queue is full.

        Parameters
        ----------
        event : dict
            The event to deliver.
        """
        with self._cond:
            if self._closed:
                return
            if len(self._queue) == self._queue.maxlen:
                self._dropped += 1
            self._queue.append(event)
            self._cond.notify()

    def get(self, timeout: float) -> Payload | None:
        """Wait for the next event.

        Parameters
        ----------
        timeout : float
            How long to wait, in seconds.

        Returns
        -------
        dict or None
            The next event, an ``overflow`` event after a drop, or None when nothing came in
            time or the subscription is closed and empty.
        """
        with self._cond:
            if not self._queue and not self._closed:
                self._cond.wait(timeout)
            if self._dropped:
                lost, self._dropped = self._dropped, 0
                return {"type": "overflow", "dropped": lost, "at": time.time()}
            return self._queue.popleft() if self._queue else None

    def close(self) -> None:
        """End the subscription and wake a waiting ``get``. Harmless when called twice."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._hub.discard(self)


class EventHub:
    """Numbers each event, stamps it and hands it to every subscription.

    Notes
    -----
    It also keeps the last ``REPLAY`` events, so ``poll`` can serve a client that cannot hold a
    stream open and asks for what came after the last event it saw.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._news = threading.Condition(self._lock)
        self._subscriptions: list[Subscription] = []
        self._recent: deque[Payload] = deque(maxlen=REPLAY)
        self._seq = 0
        self._closed = False

    @property
    def seq(self) -> int:
        """The number of the latest event, 0 before the first."""
        with self._lock:
            return self._seq

    @property
    def clients(self) -> int:
        """How many subscriptions are open."""
        with self._lock:
            return len(self._subscriptions)

    def subscribe(self, size: int = DEFAULT_QUEUE) -> Subscription:
        """Open a subscription.

        Parameters
        ----------
        size : int, optional
            Its queue length.

        Returns
        -------
        Subscription
            It receives the events published from now on. After ``close`` it is closed
            already, so a client that connects during shutdown returns at once.
        """
        subscription = Subscription(self, size)
        with self._lock:
            if not self._closed:
                self._subscriptions.append(subscription)
                return subscription
        subscription.close()
        return subscription

    def discard(self, subscription: Subscription) -> None:
        """Forget a subscription.

        Parameters
        ----------
        subscription : Subscription
            The one to remove. Not an error when it is gone already.
        """
        with self._lock:
            if subscription in self._subscriptions:
                self._subscriptions.remove(subscription)

    def publish(self, type_: str, **fields: Any) -> Payload:
        """Send an event to every subscription.

        Parameters
        ----------
        type_ : str
            The event name, such as ``utterance``.
        **fields : Any
            The event's JSON-ready fields.

        Returns
        -------
        dict
            The event as sent, with ``type``, ``seq`` and ``at`` (epoch seconds) added.
        """
        with self._lock:
            self._seq += 1
            event: Payload = {"type": type_, "seq": self._seq, "at": time.time(), **fields}
            self._recent.append(event)
            targets = tuple(self._subscriptions)
            self._news.notify_all()
        for subscription in targets:
            subscription.put(event)
        return event

    def poll(self, after: int, timeout: float) -> tuple[list[Payload], int, int]:
        """Wait for events newer than ``after``.

        Parameters
        ----------
        after : int
            The ``seq`` of the last event the caller saw.
        timeout : float
            How long to wait when there is nothing newer yet, in seconds.

        Returns
        -------
        tuple
            The events with a ``seq`` above ``after`` (oldest first), the latest ``seq``, and
            how many events the caller missed because they fell out of the replay window (0
            when none). Returns at once when the hub is closed, and when ``after`` is past the
            latest ``seq`` (a cursor from an earlier daemon), so the caller can start again.
        """
        with self._news:
            if not self._closed and self._seq == after:
                self._news.wait(timeout)
            events = [e for e in self._recent if e["seq"] > after]
            first = self._recent[0]["seq"] if self._recent else self._seq + 1
            lost = max(0, first - after - 1) if self._seq > after else 0
            return events, self._seq, lost

    def close(self) -> None:
        """Close every subscription, so each waiting client returns, and refuse new ones."""
        with self._lock:
            self._closed = True
            targets = tuple(self._subscriptions)
            self._news.notify_all()
        for subscription in targets:
            subscription.close()
