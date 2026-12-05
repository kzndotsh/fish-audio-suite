"""Whether a reply's own voice is playing, marked by the sink as it writes the reply.

Barge-in asks whether the bot is talking to decide how loud speech over it must be. That
used to come from activity on the echo canceller's far-end tap, which sees everything sent
to the speaker. A sound that plays all the time, such as room tone, would hold that on
forever. The sink marks only the reply's slices here, so the answer stays about the reply.
"""

from __future__ import annotations

import threading
import time
from typing import Final

__all__ = [
    "ReplyMark",
]

# How long after the last reply slice the reply still counts as playing: the tail that is
# still in the device buffer and the room, as the far-end tap allowed.
RECENT_S: Final = 0.4


class ReplyMark:
    """When the reply's audio stops playing, as the sink writes it.

    Notes
    -----
    Written from the playback thread and read from the barge-in thread, so every access
    holds a lock. Times are ``time.monotonic()``.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._until = 0.0

    def note(self, duration_s: float) -> None:
        """Extend the mark by one slice of reply audio about to play.

        Parameters
        ----------
        duration_s : float
            Seconds of reply audio in the slice. Negative counts as none.
        """
        end = time.monotonic() + max(0.0, duration_s)
        with self._lock:
            self._until = max(self._until, end)

    def clear(self) -> None:
        """Forget the reply, as at the start of a new one."""
        with self._lock:
            self._until = 0.0

    def playing(self, window_s: float = RECENT_S) -> bool:
        """Say whether reply audio was still playing within ``window_s``.

        Parameters
        ----------
        window_s : float, optional
            How long after the last slice ends the reply still counts as playing.

        Returns
        -------
        bool
            True while the last noted slice, plus ``window_s``, has not run out.

        Examples
        --------
        >>> mark = ReplyMark()
        >>> mark.playing()
        False
        >>> mark.note(1.0)
        >>> mark.playing()
        True
        """
        with self._lock:
            return time.monotonic() < self._until + window_s
