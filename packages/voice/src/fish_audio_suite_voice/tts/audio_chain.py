"""What is done to a reply's PCM between Fish and the sink: fade, call character, then level."""

from __future__ import annotations

from fish_audio_suite_voice.tts.call_character import CallCharacter
from fish_audio_suite_voice.tts.declick import EdgeFade
from fish_audio_suite_voice.tts.loudness import LoudnessMatch
from fish_audio_suite_voice.tts.tune import CallCharacterAmount

__all__ = [
    "AudioChain",
]


class AudioChain:
    """Fade the edges of each sentence, give it the call character, then level it.

    Fish can start or stop a sentence on a loud sample next to silence, which clicks. The
    call character comes after the fade, so its room hears a voice that starts cleanly, and
    before the level, so a loudness target still holds. The level goes last and before the
    sink, so the far-end tap sees what the speaker plays.

    Parameters
    ----------
    pcm : bool
        Whether the audio is raw 16-bit PCM. Encoded audio passes through unchanged.
    sample_rate : int
        Samples per second of the PCM.
    fade_ms : float
        Fade length at each edge. 0 turns the fade off.
    loudness_db : float or None
        Target level in dB below full scale, or None to leave the level alone.
    call_character : {"off", "light", "medium", "strong"}, optional
        How much the reply is made to sound like a VoIP call. Off by default.
    """

    def __init__(
        self,
        *,
        pcm: bool,
        sample_rate: int,
        fade_ms: float,
        loudness_db: float | None,
        call_character: CallCharacterAmount = "off",
    ) -> None:
        self._fade = EdgeFade(sample_rate, fade_ms) if pcm and fade_ms > 0 else None
        self._call = (
            CallCharacter(sample_rate, call_character) if pcm and call_character != "off" else None
        )
        self._level = (
            LoudnessMatch(sample_rate, loudness_db) if pcm and loudness_db is not None else None
        )

    def _after_fade(self, shaped: bytes) -> bytes:
        voiced = shaped if self._call is None or not shaped else self._call.process(shaped)
        return voiced if self._level is None or not voiced else self._level.process(voiced)

    def process(self, chunk: bytes) -> bytes:
        """Return the part of ``chunk`` that is ready to play, faded, shaped and levelled."""
        return self._after_fade(chunk if self._fade is None else self._fade.process(chunk))

    def finish(self) -> bytes:
        """Return what the fade still held at the end of the reply, and the room's tail."""
        tail = self._after_fade(b"" if self._fade is None else self._fade.finish())
        if self._call is None:
            return tail
        room = self._call.finish()
        return tail + (room if self._level is None or not room else self._level.process(room))
