"""A headless voice engine: listen for one utterance, speak text, stop. No LLM, no screen.

``VoiceEngine`` is the library's small public surface for a host that owns the conversation
(a daemon driven by Claude Code, say) and only needs ears and a mouth. It wires the same
parts the duplex loop does: one session mic with its echo canceller, VAD endpointing
(``capture.listen.record_utterance``), Fish batch speech to text, the same judging of what was
heard, ``FishSpeaker``, and the barge-in gate with the text-heard tracking behind it.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import math
import threading
import wave
from collections.abc import Callable, Generator, Iterable
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Final, Literal, Self

import httpx

from fish_audio_suite_kit import FishAuthError, FishHttpError, is_tts_junk, strip_cue_tags
from fish_audio_suite_voice.asr.outcome import classify_transcript
from fish_audio_suite_voice.asr.result import BargeIn, NoTurn, Transcript
from fish_audio_suite_voice.asr.transcribe import asr_client, hear_clip
from fish_audio_suite_voice.capture.aec import EchoCanceller
from fish_audio_suite_voice.capture.barge_in import BargeGate
from fish_audio_suite_voice.capture.listen import record_utterance
from fish_audio_suite_voice.capture.mic import Mic, SessionMic
from fish_audio_suite_voice.capture.pcm import FRAME_MS
from fish_audio_suite_voice.config.settings import VoiceCliConfig, sink_latency
from fish_audio_suite_voice.logutil.debug import debug
from fish_audio_suite_voice.session.events import (
    EVENTS,
    Event,
    Heard,
    Listening,
    Speaking,
    dropped,
)
from fish_audio_suite_voice.session.state import session_speaker
from fish_audio_suite_voice.tts.playback import make_sink, sink_format
from fish_audio_suite_voice.tts.reply_mark import ReplyMark
from fish_audio_suite_voice.tts.speaker import FishSpeaker
from fish_audio_suite_voice.tts.websocket import TtsResult

__all__ = [
    "EngineState",
    "FishTranscriber",
    "RecognitionError",
    "SpeakResult",
    "Transcriber",
    "Utterance",
    "VoiceEngine",
]

type EngineState = Literal["idle", "listening", "speaking"]
"""What the engine is doing: nothing, waiting for or hearing an utterance, or speaking."""

type Transcriber = Callable[[bytes, threading.Event], Transcript | NoTurn]
"""Turns one recorded clip (a mono WAV) into words, or says why there are none.

The second argument is set when the engine is stopped, so a slow recogniser can give up and
return ``NoTurn("stopped")``. A failed recognition raises ``RecognitionError``, or returns
``NoTurn("fatal")`` or ``NoTurn("again")``, which ``listen`` raises as one. A streaming
recogniser can replace the batch one behind this seam.
"""

_BARGE_JOIN_S: Final = 1.0
_WAV_HEADER_BYTES: Final = 44


class RecognitionError(Exception):
    """Speech was heard, but recognising it failed, so ``listen`` has no words to return.

    Parameters
    ----------
    message : str
        What failed, fit to show the user (Fish's error, or the network failure).
    fatal : bool, optional
        True when Fish refused the API key: listening again will fail the same way until the
        key is fixed. False for a failure worth another try, such as the network.

    Attributes
    ----------
    fatal : bool
        As the parameter.

    Notes
    -----
    The Fish error or network failure behind it, when there is one, is ``__cause__``.
    """

    def __init__(self, message: str, *, fatal: bool = False) -> None:
        super().__init__(message)
        self.fatal = fatal


async def _fish_hear(
    wav: bytes, config: VoiceCliConfig, cancel: threading.Event, client: httpx.AsyncClient
) -> Transcript | NoTurn:
    try:
        return await hear_clip(wav, config, cancel=cancel, client=client)
    except FishHttpError as e:
        if cancel.is_set():
            return NoTurn("stopped")
        message = f"Fish speech recognition failed: {e.status} {e.message}"
        raise RecognitionError(message, fatal=isinstance(e, FishAuthError)) from e
    except (httpx.HTTPError, OSError) as e:
        if cancel.is_set():
            return NoTurn("stopped")
        raise RecognitionError(f"Fish speech recognition failed: {e}") from e


@dataclass(frozen=True, slots=True)
class Utterance:
    """One thing the user said.

    Attributes
    ----------
    text : str
        The transcript, cleaned the way the duplex loop cleans it.
    duration_s : float
        Length of the recorded clip, in seconds.
    asr_ms : float
        How long speech recognition took after the speech ended.
    over_reply : bool
        Whether it began as a barge-in over a reply, so it started before ``listen`` was called.
    tone : tuple of str
        How the voice sounded (``laughter``, ``tired``). Empty unless ``hear_tone`` is on.
    """

    text: str
    duration_s: float
    asr_ms: float
    over_reply: bool = False
    tone: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SpeakResult:
    """How one ``speak`` call ended.

    Attributes
    ----------
    completed : bool
        True when all of the text was spoken.
    heard : str
        The text the listener heard, without cues: all of it when completed, else the part
        played before the interruption.
    interrupted_by : {"barge_in", "stop"} or None
        What cut the speech off. None when it was not cut off.
    interruption : BargeIn or None
        The speech that tripped barge-in. The engine's next ``listen`` starts from it, so the
        words that interrupted are not lost. None unless ``interrupted_by`` is ``"barge_in"``.
    error : str or None
        Why speech failed (Fish refused or the socket dropped). None otherwise.
    """

    completed: bool
    heard: str
    interrupted_by: Literal["barge_in", "stop"] | None = None
    interruption: BargeIn | None = None
    error: str | None = None


class FishTranscriber:
    """Fish batch speech to text, over one HTTP client kept open on a private event loop.

    Parameters
    ----------
    config : VoiceCliConfig
        The Fish key, base, ASR model and language hint.

    Notes
    -----
    Calling it with a clip and a stop event matches ``Transcriber``. The loop starts on the
    first call and ``close`` ends it; a later call starts it again.
    """

    def __init__(self, config: VoiceCliConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._client: httpx.AsyncClient | None = None

    def _ensure(self) -> tuple[asyncio.AbstractEventLoop, httpx.AsyncClient]:
        with self._lock:
            if self._loop is None or self._client is None:
                loop = asyncio.new_event_loop()
                thread = threading.Thread(target=loop.run_forever, name="voice-asr", daemon=True)
                thread.start()
                self._loop, self._thread, self._client = loop, thread, asr_client()
            return self._loop, self._client

    def __call__(self, wav: bytes, cancel: threading.Event) -> Transcript | NoTurn:
        """Hear one clip with Fish ASR.

        Parameters
        ----------
        wav : bytes
            One utterance as a mono WAV.
        cancel : threading.Event
            Once set, stop waiting and give up.

        Returns
        -------
        Transcript or NoTurn
            The words, or ``NoTurn("stopped")`` once ``cancel`` is set.

        Raises
        ------
        RecognitionError
            Fish refused the request (``fatal`` for the key) or could not be reached.
        """
        loop, client = self._ensure()
        future = asyncio.run_coroutine_threadsafe(
            _fish_hear(wav, self._config, cancel, client), loop
        )
        while True:
            try:
                return future.result(timeout=0.05)
            except TimeoutError:
                if cancel.is_set():  # a request in flight is not cut short, but we stop waiting
                    future.cancel()
                    return NoTurn("stopped")

    def close(self) -> None:
        """End the private loop and close the HTTP client. Harmless when already closed."""
        with self._lock:
            loop, thread, client = self._loop, self._thread, self._client
            self._loop = self._thread = self._client = None
        if loop is None or thread is None or client is None:
            return
        with contextlib.suppress(Exception):
            asyncio.run_coroutine_threadsafe(client.aclose(), loop).result(timeout=5)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        loop.close()


@dataclass(slots=True, eq=False)
class _Call:
    """One ``listen`` or ``speak`` from the moment it is called until it returns."""

    cancel: threading.Event = field(default_factory=threading.Event)
    stopped: bool = False


def _clip_seconds(wav: bytes) -> float:
    try:
        with wave.open(io.BytesIO(wav)) as clip:
            return clip.getnframes() / clip.getframerate()
    except (wave.Error, EOFError):
        return max(0, len(wav) - _WAV_HEADER_BYTES) / 32_000


class VoiceEngine:
    """Listen and speak without an LLM, a history or a screen.

    Parameters
    ----------
    config : VoiceCliConfig
        The settings, usually ``config.settings.load_config()``. The Fish key, voice, TTS and
        ASR models, ``listen``, ``barge``, ``aec`` and ``tts`` tunes, and ``playback`` are used.
    device : str or int or None, optional
        PortAudio device for the speaker, and for the mic when ``mic`` is not given. The host
        default when None.
    mic : Mic or None, optional
        The input to hear through. A ``SessionMic`` (with echo cancellation from ``config.aec``)
        opens on first use when omitted. An injected mic is not closed by ``close``.
    speaker : FishSpeaker or None, optional
        The speaker. Built from ``config`` when omitted.
    transcriber : Transcriber or None, optional
        Turns a clip into words. Fish batch ASR when omitted.

    Notes
    -----
    ``listen`` and ``speak`` are serialized: a second call waits for the first. ``stop`` is the
    exception, and may be called from any thread at any time. Events go to the process-wide
    ``session.events.EVENTS`` bus as in the duplex loop, so one process runs one engine; use
    ``subscribe`` to receive them. The engine is a context manager, and ``close`` releases the
    mic and the speech recogniser.

    Examples
    --------
    >>> from fish_audio_suite_voice import VoiceEngine  # doctest: +SKIP
    >>> from fish_audio_suite_voice.config.settings import load_config  # doctest: +SKIP
    >>> with VoiceEngine(load_config()) as engine:  # doctest: +SKIP
    ...     said = engine.listen(timeout_s=10)
    ...     if said is not None:
    ...         engine.speak(f"You said {said.text}")
    """

    def __init__(
        self,
        config: VoiceCliConfig,
        *,
        device: str | int | None = None,
        mic: Mic | None = None,
        speaker: FishSpeaker | None = None,
        transcriber: Transcriber | None = None,
    ) -> None:
        self._config = config
        self._device = device
        self._stack = ExitStack()
        self._mic: Mic = mic or self._stack.enter_context(
            SessionMic(device, EchoCanceller(config.aec))
        )
        self._speaker = speaker or session_speaker(config)
        if transcriber is None:
            fish = FishTranscriber(config)
            self._stack.callback(fish.close)
            transcriber = fish
        self._transcribe: Transcriber = transcriber
        self._latency = sink_latency(config.output_latency, full_screen=False)
        self._busy = threading.Lock()  # one listen or speak at a time
        self._signal = threading.Lock()  # guards the fields stop() reads, never held long
        self._state: EngineState = "idle"
        self._calls: set[_Call] = set()  # every listen and speak called and not yet returned
        self._closed = False
        self._carry: BargeIn | None = None

    def __enter__(self) -> Self:
        """Return the engine."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Close the engine."""
        self.close()

    @property
    def state(self) -> EngineState:
        """What the engine is doing now: ``idle``, ``listening`` or ``speaking``."""
        return self._state

    @property
    def voice_id(self) -> str:
        """The Fish voice replies are spoken in."""
        return self._speaker.voice_id

    def set_voice(self, voice_id: str) -> None:
        """Speak in another Fish voice, from the next ``speak`` on.

        Parameters
        ----------
        voice_id : str
            A Fish voice (reference model) id.

        Raises
        ------
        ValueError
            If ``voice_id`` is blank.
        """
        if not voice_id.strip():
            raise ValueError("voice_id must not be blank")
        self._speaker.voice_id = voice_id.strip()

    def subscribe(self, callback: Callable[[Event], None]) -> Callable[[], None]:
        """Send the session's events to ``callback``.

        Parameters
        ----------
        callback : Callable
            Called with each event, on the thread that raised it, so it must return quickly.

        Returns
        -------
        Callable
            Call it to stop.
        """
        return EVENTS.subscribe(callback)

    def stop(self) -> None:
        """End the speech or the listen in progress at once. Safe from any thread.

        Notes
        -----
        It never waits for the engine's lock. It ends every ``listen`` and ``speak`` that was
        called before it, the one running and any waiting for it, even one that has not
        reached the mic or the speaker yet. Does nothing when the engine is idle. A
        ``listen`` that was stopped returns None, and a ``speak`` returns with
        ``interrupted_by="stop"``.
        """
        with self._signal:
            calls = list(self._calls)
            for call in calls:
                call.stopped = True
        for call in calls:
            call.cancel.set()

    def close(self) -> None:
        """Stop what is running and release the mic (if the engine opened it) and the recogniser.

        Notes
        -----
        Calling it twice is harmless. Afterwards ``listen`` and ``speak`` raise ``RuntimeError``.
        """
        with self._signal:
            self._closed = True
        self.stop()
        with self._busy:
            self._stack.close()

    @contextlib.contextmanager
    def _turn(self, state: EngineState, wait_s: float | None = None) -> Generator[_Call]:
        # The call is registered before it waits for the lock, so a stop() that comes while it
        # waits, or before it has set anything up, still reaches it. ``wait_s`` bounds the wait.
        call = _Call()
        with self._signal:
            if self._closed:
                raise RuntimeError("the voice engine is closed")
            self._calls.add(call)
        try:
            if not self._busy.acquire(timeout=-1 if wait_s is None else wait_s):
                raise TimeoutError("the voice engine is busy")
            try:
                if self._closed:  # closed while this call waited for the lock
                    raise RuntimeError("the voice engine is closed")
                with self._signal:
                    self._state = state
                try:
                    yield call
                finally:
                    with self._signal:
                        self._state = "idle"
            finally:
                self._busy.release()
        finally:
            with self._signal:
                self._calls.discard(call)

    def listen(self, timeout_s: float | None = None) -> Utterance | None:
        """Wait for the user to say something and return it.

        Parameters
        ----------
        timeout_s : float or None, optional
            Give up if speech has not started after this many seconds (rounded up to whole
            30 ms frames). None waits as long as it takes, until ``stop``. Does not limit an
            utterance once it has started, nor a speech that began over the last reply.

        Returns
        -------
        Utterance or None
            What was said, with its timing. None on timeout, ``stop``, a clip too short to be
            speech, or words that are dropped as a hallucination, a filler or (after a
            barge-in) a lone "yeah".

        Raises
        ------
        RecognitionError
            If speech was recorded but recognising it failed: ``fatal`` when Fish refused the
            API key, otherwise a failure worth another listen (the network, a Fish outage).
        ValueError
            If ``timeout_s`` is negative.
        RuntimeError
            If the engine is closed.
        PortAudioMissingError
            If PortAudio cannot be loaded for the mic.

        Notes
        -----
        After a ``speak`` that was barged in on, this starts from the speech that interrupted
        it. Quit words such as "bye" are returned as text: ending a session is the host's call.
        """
        if timeout_s is not None and timeout_s < 0:
            raise ValueError("timeout_s must not be negative")
        with self._turn("listening") as call:
            return self._listen(call.cancel, timeout_s)

    def _listen(self, cancel: threading.Event, timeout_s: float | None) -> Utterance | None:
        carried, self._carry = self._carry, None
        give_up = None if timeout_s is None else math.ceil(timeout_s * 1000 / FRAME_MS)
        EVENTS.emit(Listening())
        wav = record_utterance(
            self._mic,
            cancel,
            carried=carried,
            tune=self._config.listen,
            give_up_frames=None if carried is not None else give_up,
        )
        if wav is None or cancel.is_set():
            debug("engine.listen no utterance (timeout, stop or too short)")
            return None
        try:
            heard = self._transcribe(wav, cancel)
        except RecognitionError:
            if cancel.is_set():
                return None  # a stop during recognition wins over its failure
            raise
        if cancel.is_set():
            # A stop while Fish was still recognising drops whatever came back.
            debug("engine.listen stopped during recognition")
            return None
        if not isinstance(heard, Transcript):
            if heard.reason in ("again", "fatal") and not cancel.is_set():
                raise RecognitionError(
                    f"speech recognition failed ({heard.reason})", fatal=heard.reason == "fatal"
                )
            return None
        over_reply = carried is not None
        verdict = classify_transcript(heard.text, "", stale=False, over_reply=over_reply)
        if verdict not in ("ok", "quit"):
            dropped(verdict, heard.text)
            return None
        EVENTS.emit(Heard(heard.text, heard.asr_ms))
        return Utterance(
            heard.text,
            duration_s=_clip_seconds(wav),
            asr_ms=heard.asr_ms,
            over_reply=over_reply,
            tone=heard.tone,
        )

    def speak(self, text: str | Iterable[str], *, barge_in: bool = True) -> SpeakResult:
        """Speak text, or a stream of text pieces, and wait until it is over.

        Parameters
        ----------
        text : str or Iterable of str
            What to say, or the pieces of a reply as they arrive (a streamed reply). A stream
            starts speaking after its first sentence. Cues such as ``[laughing]`` are shaped
            as for ``FishSpeaker``.
        barge_in : bool, optional
            Stop when the user talks over the speech. On by default.

        Returns
        -------
        SpeakResult
            Whether it finished, what was heard, and what cut it off.

        Raises
        ------
        RuntimeError
            If the engine is closed.
        PortAudioMissingError
            If PortAudio cannot be loaded for the speaker.
        OSError
            If the playback sink cannot open or write.

        Notes
        -----
        A barge-in keeps the speech that caused it, and the next ``listen`` starts from it,
        unless another ``speak`` comes first, which drops it.
        Text that is only narration or punctuation is skipped and counts as completed with
        nothing heard. An iterable is read on a worker thread, so it may block between pieces.
        """
        with self._turn("speaking") as call:
            return self._speak(text, call, barge_in=barge_in)

    def _speak(self, text: str | Iterable[str], call: _Call, *, barge_in: bool) -> SpeakResult:
        config = self._config
        cancel = call.cancel
        # A clip from an earlier barge-in points at mic audio this speech is about to bury.
        self._carry = None
        prepared = ""
        if isinstance(text, str):
            prepared = config.cue_style.shape(text)
            if cancel.is_set():
                return SpeakResult(completed=False, heard="", interrupted_by="stop")
            if is_tts_junk(prepared, drop_narration=config.drop_narration):
                debug("engine.speak skipped junk text")
                return SpeakResult(completed=True, heard="")
        mark = ReplyMark()
        sink = make_sink(
            config.playback,
            sample_rate=config.tts.sample_rate,
            device=self._device,
            cancel=cancel,
            aec=self._mic.aec,
            latency=self._latency,
            reply_mark=mark,
        )

        def first_audio() -> None:
            EVENTS.emit(Speaking())

        gate = (
            BargeGate(mic=self._mic, tune=config.barge, listen=config.listen, playing=mark.playing)
            if barge_in
            else None
        )
        thread: threading.Thread | None = None
        try:
            # Started inside the try, so the watch on the mic ends however the speech does.
            thread = gate.start_after_bleed(cancel) if gate is not None else None
            if isinstance(text, str):
                result = self._speaker.speak_shaped(
                    prepared, sink, cancel=cancel, on_first_audio=first_audio
                )
            else:
                # Handed over as is: the speaker reads a plain iterable on a worker thread.
                result = self._speaker.speak_stream(
                    text, sink, cancel=cancel, on_first_audio=first_audio
                )
        finally:
            # The barge watch reads the mic until this is set, and the next listen reads it too.
            cancel.set()
            if thread is not None:
                thread.join(timeout=_BARGE_JOIN_S)
        return self._outcome(result, gate, call)

    def play(self, pcm: bytes, *, sample_rate: int, wait_s: float = 1.5) -> bool:
        """Play a short sound through the speaker path, which the echo canceller hears.

        Parameters
        ----------
        pcm : bytes
            Mono 16-bit little-endian PCM, such as a tone for a notification.
        sample_rate : int
            Samples per second of ``pcm``.
        wait_s : float, optional
            How long to wait for a ``listen`` or ``speak`` in progress to end. A sound that
            would play late is not worth playing, so it is dropped after this.

        Returns
        -------
        bool
            True when it played to the end. False when the engine stayed busy for ``wait_s``,
            ``stop`` cut it off, or the playback sink does not take PCM (mpv).

        Raises
        ------
        ValueError
            If ``wait_s`` is negative.
        RuntimeError
            If the engine is closed.
        PortAudioMissingError
            If PortAudio cannot be loaded for the speaker.
        OSError
            If the playback sink cannot open or write.

        Notes
        -----
        It goes through the same sink as ``speak``, so the echo canceller knows what it
        heard, and it emits ``Speaking`` as the sound starts. It does not watch for barge-in, and it leaves the carried-over speech of an
        earlier barge-in alone.
        """
        if wait_s < 0:
            raise ValueError("wait_s must not be negative")
        try:
            with self._turn("speaking", wait_s) as call:
                sink = make_sink(
                    self._config.playback,
                    sample_rate=sample_rate,
                    device=self._device,
                    cancel=call.cancel,
                    aec=self._mic.aec,
                    latency=self._latency,
                )
                if sink_format(sink) != "pcm":
                    return False
                try:
                    # start() can open the device and then raise; finish() still closes it.
                    sink.start()
                    EVENTS.emit(Speaking())
                    sink.write(pcm)
                finally:
                    sink.finish(kill=call.cancel.is_set())
                with self._signal:
                    return not call.stopped
        except TimeoutError:
            return False

    def _outcome(self, result: TtsResult, gate: BargeGate | None, call: _Call) -> SpeakResult:
        clip = gate.clip() if gate is not None else None
        with self._signal:
            stopped = call.stopped
        heard = " ".join(strip_cue_tags(result.spoken_so_far).split())
        if result.cancelled and clip is not None and not stopped:
            self._carry = clip
            return SpeakResult(
                completed=False, heard=heard, interrupted_by="barge_in", interruption=clip
            )
        if result.cancelled or stopped:
            return SpeakResult(completed=False, heard=heard, interrupted_by="stop")
        if result.error_message is not None:
            return SpeakResult(completed=False, heard=heard, error=result.error_message)
        return SpeakResult(completed=True, heard=heard)
