"""One turn's timings, and the lines a display prints about one turn or a whole session."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "LatencySnapshot",
    "percentile",
    "session_summary",
    "turn_summary",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class LatencySnapshot:
    """One cascade turn. Times are milliseconds. Never store utterance text.

    Attributes
    ----------
    asr_ms : float or None
        From the start of recognition until the final transcript is back. With
        Fish ASR that starts when the finished utterance is sent. With a
        streaming recogniser (Fish realtime) it starts at the last voiced audio.
    llm_first_token_ms : float or None
        From the LLM request until its first token.
    tts_first_text_ms : float or None
        From the start of the TTS turn until the first text is sent to Fish. When
        the reply streams, this includes waiting for the model's first piece.
    tts_first_audio_ms : float or None
        From the start of the TTS turn until the first audio chunk arrives from Fish.
    voice_to_voice_ms : float or None
        From the start of ``asr_ms`` until the TTS turn ends, after playback
        finishes or is cut off.
    trace_id : str or None
        W3C trace id of the turn, when one was made.
    first_audio_ms : float or None
        From the start of ``asr_ms`` until the first Fish audio chunk goes to
        the speaker. It does not count the silence the listener waited out first.
    end_wait_ms : float or None
        The silence the listener waited out after the last word before it sent the
        utterance. 0 for every streamed turn (Fish realtime): its wait is inside
        ``asr_ms``, which starts at the last voiced audio. None when no clip's end silence
        was timed, such as a typed line or words heard over a reply.
    output_ms : float
        The speaker's device buffer: how long the first audio waited after it was
        written before it could be heard.
    first_chunk_chars : int or None
        Characters of text Fish had been sent when its first audio arrived: what it had
        to speak before it could start.
    speculation_lead_ms : float or None
        How long before the confirmed transcript a reply written ahead of time
        (``FISH_VOICE_EAGER_EOT_THRESHOLD``) had started. None when no such reply was used.
    interrupted : bool or None
        Whether the reply's voice was cut before it ended (a barge-in, typing, Esc).
    tts_chars : int or None
        Characters Fish spoke.
    audio_s : float or None
        Seconds of reply audio played. None when the sink's bytes are encoded (mpv).
    """

    asr_ms: float | None = None
    llm_first_token_ms: float | None = None
    tts_first_text_ms: float | None = None
    tts_first_audio_ms: float | None = None
    voice_to_voice_ms: float | None = None
    trace_id: str | None = None
    first_audio_ms: float | None = None
    end_wait_ms: float | None = None
    output_ms: float = 0.0
    first_chunk_chars: int | None = None
    speculation_lead_ms: float | None = None
    interrupted: bool | None = None
    tts_chars: int | None = None
    audio_s: float | None = None

    @property
    def since_stop_ms(self) -> float | None:
        """The turn gap: from the user's last word until the first sound is heard.

        Returns
        -------
        float or None
            ``end_wait_ms + first_audio_ms + output_ms``, or None when either of the
            first two is unknown.

        Examples
        --------
        >>> LatencySnapshot(first_audio_ms=900, end_wait_ms=600, output_ms=40).since_stop_ms
        1540
        >>> LatencySnapshot(first_audio_ms=900).since_stop_ms is None
        True
        """
        if self.end_wait_ms is None or self.first_audio_ms is None:
            return None
        return self.end_wait_ms + self.first_audio_ms + self.output_ms

    def log_line(self) -> str:
        """One timing line for the log. Missing times are omitted. No utterance text.

        Returns
        -------
        str
            ``[timing asr=…ms … trace=…]``. Each key is its field name without
            ``_ms``. ``trace`` appears only when set.

        Examples
        --------
        >>> LatencySnapshot(asr_ms=40, tts_first_audio_ms=12.4).log_line()
        '[timing asr=40ms tts_first_audio=12ms]'
        """
        parts = [
            _timing_field("asr", self.asr_ms),
            _timing_field("llm_first_token", self.llm_first_token_ms),
            _timing_field("tts_first_text", self.tts_first_text_ms),
            _timing_field("tts_first_audio", self.tts_first_audio_ms),
            _timing_field("end_wait", self.end_wait_ms),
            _timing_field("first_audio", self.first_audio_ms),
            _timing_field("voice_to_voice", self.voice_to_voice_ms),
            _timing_field("since_stop", self.since_stop_ms),
            _timing_field("speculation_lead", self.speculation_lead_ms),
        ]
        if self.first_chunk_chars is not None:
            parts.append(f"first_chunk={self.first_chunk_chars}chars")
        if self.trace_id:
            parts.append(f"trace={self.trace_id}")
        shown = [part for part in parts if part]
        return "[timing " + " ".join(shown) + "]"

    def metrics_line(self) -> str:
        """Return the turn's metrics under the names voice-agent frameworks use.

        Returns
        -------
        str
            ``eou_delay`` (from your last word until the turn was confirmed, as LiveKit's
            ``end_of_utterance_delay``; left out for words heard over a reply or typed, whose
            end of speech was not timed), ``llm_ttft``, ``tts_ttfb`` (Fish's time to first
            audio), ``e2e`` (from your last word until the voice is heard), then
            ``interrupted``, ``tts_chars``, ``audio_duration`` and ``speculation_lead``.
            A field not known for the turn is left out.

        Examples
        --------
        >>> LatencySnapshot(
        ...     asr_ms=800,
        ...     end_wait_ms=0,
        ...     llm_first_token_ms=5,
        ...     first_audio_ms=1100,
        ...     interrupted=False,
        ... ).metrics_line()
        'eou_delay=800ms llm_ttft=5ms e2e=1100ms interrupted=False'
        """
        # Words heard over a reply, or typed, have no timed end of speech: no eou_delay.
        eou = None
        if self.asr_ms is not None and self.end_wait_ms is not None:
            eou = self.asr_ms + self.end_wait_ms
        parts = [
            _timing_field("eou_delay", eou),
            _timing_field("llm_ttft", self.llm_first_token_ms),
            _timing_field("tts_ttfb", self.tts_first_audio_ms),
            _timing_field("e2e", self.since_stop_ms),
            "" if self.interrupted is None else f"interrupted={self.interrupted}",
            "" if self.tts_chars is None else f"tts_chars={self.tts_chars}",
            "" if self.audio_s is None else f"audio_duration={self.audio_s:.2f}s",
            _timing_field("speculation_lead", self.speculation_lead_ms),
        ]
        return " ".join(part for part in parts if part)


def _timing_field(name: str, value: float | None) -> str:
    if value is None:
        return ""
    return f"{name}={value:.0f}ms"


def percentile(values: Sequence[float], fraction: float, *, nearest_rank: bool = False) -> float:
    """Return the value that ``fraction`` of ``values`` fall at or below.

    Parameters
    ----------
    values : Sequence[float]
        Any numbers. Must not be empty.
    fraction : float
        From 0 (the smallest) to 1 (the largest).
    nearest_rank : bool, optional
        True takes the smallest value with at least ``fraction`` of the values at or below
        it, the usual reading of "p90 of the turns". False takes the value at the rounded
        position ``fraction * (len - 1)``, which is what a level meter uses.

    Returns
    -------
    float
        A value from ``values``.

    Examples
    --------
    >>> percentile([4.0, 1.0, 3.0, 2.0], 0.5)
    3.0
    >>> percentile([4.0, 1.0, 3.0, 2.0], 0.5, nearest_rank=True)
    2.0
    """
    ordered = sorted(values)
    if nearest_rank:
        return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]
    return ordered[min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))]


def _seconds(ms: float) -> str:
    return f"{ms / 1000:.2f}s"


def session_summary(snapshots: Sequence[LatencySnapshot]) -> str:
    """One human line for a whole session: the typical and the slow turn.

    Parameters
    ----------
    snapshots : Sequence of LatencySnapshot
        One per answered turn, in any order.

    Returns
    -------
    str
        ``N turns · since you stopped p50 … p90 …`` and the same for first audio, the
        LLM's first token and the total, for each one any turn recorded. Empty when there
        were no turns. A display adds its own label.
    """
    if not snapshots:
        return ""
    fields = [
        ("since you stopped", [s.since_stop_ms for s in snapshots]),
        ("first audio", [s.first_audio_ms for s in snapshots]),
        ("ttft", [s.llm_first_token_ms for s in snapshots]),
        ("total", [s.voice_to_voice_ms for s in snapshots]),
    ]
    parts = [f"{len(snapshots)} turns"]
    for name, values in fields:
        known = [value for value in values if value is not None]
        if known:
            parts.append(
                f"{name} p50 {_seconds(percentile(known, 0.5, nearest_rank=True))}"
                f" p90 {_seconds(percentile(known, 0.9, nearest_rank=True))}"
            )
    return " · ".join(parts)


def turn_summary(snapshot: LatencySnapshot) -> str:
    """One human line for a finished turn. The first number is the wait that matters.

    Parameters
    ----------
    snapshot : LatencySnapshot
        The finished turn.

    Returns
    -------
    str
        ``since you stopped … · first audio … · …`` for each time the turn recorded, or
        empty when it recorded none. A display adds its own indent or marker.
    """
    fields = [
        ("since you stopped", snapshot.since_stop_ms),
        ("first audio", snapshot.first_audio_ms),
        ("asr", snapshot.asr_ms),
        ("ttft", snapshot.llm_first_token_ms),
        ("tts first audio", snapshot.tts_first_audio_ms),
        ("total", snapshot.voice_to_voice_ms),
    ]
    shown = [f"{name} {_seconds(value)}" for name, value in fields if value is not None]
    return " · ".join(shown)
