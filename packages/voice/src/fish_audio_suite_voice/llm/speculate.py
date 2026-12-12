"""Start writing the reply while the user may still be finishing, and keep it only if they were.

With ``FISH_VOICE_EAGER_EOT_THRESHOLD`` set, the streaming recogniser says when a turn is
*probably* over a little before it is sure. The model is asked for its reply then, in the
background, and nothing is shown or spoken. If the recogniser then confirms the same words, the reply that is already
under way is used, which saves the time between the two signals. If the user carried on, or
the confirmed words differ, it is thrown away and the reply is asked for as usual.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from typing import Protocol

from fish_audio_suite_kit import (
    is_same_utterance,
)
from fish_audio_suite_voice.llm.client import ChatBackend
from fish_audio_suite_voice.llm.messages import ChatMessage
from fish_audio_suite_voice.logutil.debug import debug
from fish_audio_suite_voice.session.cancel import reap

__all__ = ["EarlyVoice", "Speculation"]

type _Item = tuple[str | None, BaseException | None]


class EarlyVoice(Protocol):
    """The reply being spoken ahead of time, which is dropped with the reply it speaks."""

    def drop(self) -> None:
        """Throw the voice away, unless the reply has already taken it."""
        ...


class Speculation:
    """A reply being written ahead of time for ``text``.

    Parameters
    ----------
    backend : ChatBackend
        The model.
    messages : list of ChatMessage
        The chat so far, with ``text`` already added as the user's last line.
    text : str
        The words the reply answers.
    tone : tuple of str, optional
        How the voice sounded, which the request was built with.
    on_token : Callable or None, optional
        Also given each token as it arrives, such as to speak the reply early.
    on_end : Callable or None, optional
        Called once when the reply ends, whichever way it ends.

    Attributes
    ----------
    started : float
        ``time.perf_counter()`` when the reply was asked for.
    voice : EarlyVoice or None
        The reply being spoken early, dropped with it.
    """

    def __init__(
        self,
        backend: ChatBackend,
        messages: list[ChatMessage],
        text: str,
        *,
        on_token: Callable[[str], None] | None = None,
        on_end: Callable[[], None] | None = None,
        tone: tuple[str, ...] = (),
    ) -> None:
        self.text: str = text
        self.tone: tuple[str, ...] = tone
        self.started: float = time.perf_counter()
        self.voice: EarlyVoice | None = None
        self._on_token = on_token
        self._on_end = on_end
        self._stop = asyncio.Event()
        self._queue: asyncio.Queue[_Item] = asyncio.Queue()
        self._task = asyncio.create_task(self._fill(backend, messages))
        debug("llm.speculate start for {!r}", text)

    async def _fill(self, backend: ChatBackend, messages: list[ChatMessage]) -> None:
        try:
            async for token in backend.stream(messages, cancel=self._stop):
                self._queue.put_nowait((token, None))
                if self._on_token is not None:
                    self._on_token(token)
        except asyncio.CancelledError:
            pass  # thrown away, or stopped by its own flag: the end of the stream either way
        except (Exception, BaseExceptionGroup) as exc:  # noqa: BLE001 - handed to whoever reads it
            self._queue.put_nowait((None, exc))
            return
        finally:
            if self._on_end is not None:
                self._on_end()
        self._queue.put_nowait((None, None))

    def cancel(self) -> None:
        """Throw the reply away, and its early voice, and stop asking the model for more."""
        self._stop.set()
        self._task.cancel()
        if self.voice is not None:
            self.voice.drop()

    def matches(self, text: str, tone: tuple[str, ...]) -> bool:
        """Say whether this reply answers ``text`` heard with ``tone``.

        The same words, whatever the case or stops, and the same tone: a reply written
        without a laugh it should have heard is asked for again.
        """
        return tone == self.tone and is_same_utterance(text, self.text)

    async def replay(self, cancel: asyncio.Event) -> AsyncIterator[str]:
        """Hand over the tokens written so far, then the rest as they arrive.

        Parameters
        ----------
        cancel : asyncio.Event
            Set to stop reading, as when the user interrupts.

        Yields
        ------
        str
            One piece of the reply.
        """
        try:
            while True:
                getter = asyncio.ensure_future(self._queue.get())
                stopper = asyncio.ensure_future(cancel.wait())
                done, pending = await asyncio.wait(
                    {getter, stopper}, return_when=asyncio.FIRST_COMPLETED
                )
                for task in pending:
                    task.cancel()
                    await reap(task)
                if getter not in done:
                    return
                token, error = getter.result()
                if error is not None:
                    raise error
                if token is None:
                    return
                yield token
        finally:
            self.cancel()
