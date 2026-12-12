"""Fan-out of daemon events to the clients of ``/v1/events``, each with a bounded queue."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Final

__all__ = ["EventHub", "Subscription"]

type Payload = dict[str, Any]

DEFAULT_QUEUE: Final = 256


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
    """Numbers each event, stamps it and hands it to every subscription."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscriptions: list[Subscription] = []
        self._seq = 0
        self._closed = False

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
            targets = tuple(self._subscriptions)
        for subscription in targets:
            subscription.put(event)
        return event

    def close(self) -> None:
        """Close every subscription, so each waiting client returns, and refuse new ones."""
        with self._lock:
            self._closed = True
            targets = tuple(self._subscriptions)
        for subscription in targets:
            subscription.close()
