"""The slice of ``VoiceEngine`` the daemon uses, as a Protocol, so a test can inject a fake."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:  # the voice package is heavy to import, and the annotations are lazy
    from fish_audio_suite_voice import CallHandle, SpeakResult, Utterance
    from fish_audio_suite_voice.session.events import Event

__all__ = ["EnginePort"]


class EnginePort(Protocol):
    """What the daemon needs from a voice engine.

    Notes
    -----
    ``fish_audio_suite_voice.VoiceEngine`` satisfies it. ``listen`` and ``speak`` block and are
    serialized by the engine. ``stop`` may be called from any thread, for one ``CallHandle`` or
    for every call. ``listen`` raises
    ``RecognitionError`` when recognising recorded speech failed.
    """

    @property
    def state(self) -> Literal["idle", "listening", "speaking"]:
        """What the engine is doing now."""
        ...

    @property
    def voice_id(self) -> str:
        """The Fish voice replies are spoken in."""
        ...

    def set_voice(self, voice_id: str) -> None:
        """Speak in another voice from the next ``speak`` on."""
        ...

    def subscribe(self, callback: Callable[[Event], None]) -> Callable[[], None]:
        """Send the engine's events to ``callback``. Call the result to stop."""
        ...

    def listen(
        self, timeout_s: float | None = None, *, call: CallHandle | None = None
    ) -> Utterance | None:
        """Wait for one utterance, or None on a timeout, a stop or dropped words."""
        ...

    def speak(
        self,
        text: str | Iterable[str],
        *,
        barge_in: bool = True,
        call: CallHandle | None = None,
        then_listen: bool = False,
    ) -> SpeakResult:
        """Speak ``text``, or a stream of pieces of it, and wait until it is over."""
        ...

    def play(
        self,
        pcm: bytes,
        *,
        sample_rate: int,
        wait_s: float = ...,
        call: CallHandle | None = None,
    ) -> bool:
        """Play a short mono 16-bit PCM sound; False when it was dropped or cut off."""
        ...

    def stop(self, *, call: CallHandle | None = None) -> None:
        """End the calls given ``call``, or every call when None."""
        ...

    def close(self) -> None:
        """Release the mic and the recogniser."""
        ...
