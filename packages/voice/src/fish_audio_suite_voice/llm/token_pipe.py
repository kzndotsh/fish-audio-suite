"""Hand model tokens from one thread's event loop to another's."""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import AsyncIterator

__all__ = [
    "TokenPipe",
]


class TokenPipe:
    """Hand LLM tokens to the TTS thread's event loop.

    The two sides run on different loops and threads. ``push`` appends under a
    lock and wakes the reader's loop with ``call_soon_threadsafe``, so a token
    is read as soon as it arrives and nothing polls while the model is quiet.
    Tokens pushed before the reader starts wait in the buffer.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: list[str | None] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None

    def push(self, token: str) -> None:
        """Add one token."""
        self._put(token)

    def close(self) -> None:
        """Mark the end of the reply."""
        self._put(None)

    def _put(self, item: str | None) -> None:
        with self._lock:
            self._pending.append(item)
            loop, wake = self._loop, self._wake
        if loop is not None and wake is not None:
            # The reader's loop is gone once the turn has ended.
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(wake.set)

    def __aiter__(self) -> AsyncIterator[str]:
        """Read the tokens on the running loop until the pipe is closed."""
        return self._drain()

    async def _drain(self) -> AsyncIterator[str]:
        wake = asyncio.Event()
        with self._lock:
            self._loop = asyncio.get_running_loop()
            self._wake = wake
        while True:
            with self._lock:
                items, self._pending = self._pending, []
                if not items:
                    # Cleared under the lock, so a push after this sets it again.
                    wake.clear()
            if not items:
                await wake.wait()
                continue
            for item in items:
                if item is None:
                    return
                yield item
