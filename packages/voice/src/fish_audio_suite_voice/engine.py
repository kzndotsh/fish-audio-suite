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
import time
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
    "CallHandle",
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
_HOLD_S: Final = 10.0
"""How long a barge-in keeps the engine for its caller's next ``listen`` before others may use it."""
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


class CallHandle:
    """A name for one ``listen``, ``speak`` or ``play``, or a short run of them, to stop on its own.

    Pass the same handle to the calls that belong together (a ``speak`` and the ``listen`` for
    the answer) and ``VoiceEngine.stop(call=handle)`` ends only those, so one caller's stop does
    not cancel what another caller has queued.

    Notes
    -----
    A handle that has been stopped stays stopped: a call given it afterwards ends at once, as a
    ``stop`` would end it. Make a new handle for each unit of work. Handles are cheap, hold no
    resources, and need no cleanup.
    """

    __slots__ = ("_stopped",)

    def __init__(self) -> None:
        self._stopped = threading.Event()

    @property
    def stopped(self) -> bool:
        """Whether ``VoiceEngine.stop`` was called for this handle."""
        return self._stopped.is_set()


@dataclass(slots=True, eq=False)
class _Call:
    """One ``listen`` or ``speak`` from the moment it is called until it returns."""

    handle: CallHandle | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    stopped: bool = False
    admitted: bool = False  # False when it was stopped while still waiting for its turn


@dataclass(slots=True, eq=False)
class _Hold:
    """The engine kept for the next call of ``handle``, after a barge-in, until ``until``."""

    handle: CallHandle
    until: float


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
    exception, and may be called from any thread at any time. Each of ``listen``, ``speak`` and
    ``play`` takes an optional ``CallHandle``, so ``stop(call=...)`` ends one caller's calls
    and leaves the others queued. Events go to the process-wide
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
        # The engine shares its process with other work (a daemon's HTTP threads and its
        # clients), so ``auto`` takes the bigger buffer the busy full-screen app takes: the
        # small one underruns there and the speech crackles.
        self._latency = sink_latency(config.output_latency, full_screen=True)
        # Guards the fields below and wakes calls waiting for their turn. Never held long.
        self._signal = threading.Condition(threading.Lock())
        self._running = False  # a listen, speak or play holds the engine
        self._hold: _Hold | None = None  # the engine is kept for one handle's next call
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

    def stop(self, *, call: CallHandle | None = None) -> None:
        """End the speech or the listen in progress at once. Safe from any thread.

        Parameters
        ----------
        call : CallHandle or None, optional
            End only the calls given this handle. Every call when None.

        Notes
        -----
        It never waits for the engine's lock. Without ``call`` it ends every ``listen`` and
        ``speak`` that was called before it, the one running and any waiting for it, even one
        that has not reached the mic or the speaker yet. With ``call`` it ends the calls that
        carry that handle, and marks the handle stopped, so a later call given it ends at once.
        Either way it also releases the engine kept for a ``speak(then_listen=True)``, and drops
        the barge-in words kept for that listen (without ``call``, that speech's handle is
        marked stopped too, so its listen ends at once). On
        an idle engine that is all it does. A ``listen`` that was stopped returns None, and a
        ``speak`` returns with ``interrupted_by="stop"``.
        """
        with self._signal:
            if call is None:
                calls = list(self._calls)
                if self._hold is not None:
                    self._hold.handle._stopped.set()  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
                    self._release_hold()
            else:
                call._stopped.set()  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
                calls = [c for c in self._calls if c.handle is call]
                if self._hold is not None and self._hold.handle is call:
                    self._release_hold()
            for ended in calls:
                ended.stopped = True
            self._signal.notify_all()
        for ended in calls:
            ended.cancel.set()

    def close(self) -> None:
        """Stop what is running and release the mic (if the engine opened it) and the recogniser.

        Notes
        -----
        Calling it twice is harmless. Afterwards ``listen`` and ``speak`` raise ``RuntimeError``.
        """
        with self._signal:
            first = not self._closed
            self._closed = True
        self.stop()
        if not first:
            return
        with self._signal:
            self._signal.wait_for(lambda: not self._running)
            self._running = True  # nothing is admitted while the mic and recogniser close
        self._stack.close()

    def _release_hold(self) -> None:
        """Drop the hold and the barge-in clip kept for its listen. Holds ``_signal``.

        The clip is the held session's words, so no other caller's listen may start from it.
        """
        self._hold = None
        self._carry = None

    def _hold_for(self, handle: CallHandle | None) -> tuple[bool, bool, float | None]:
        """Say whether the engine is kept, whether for ``handle``, and when that ends.

        Expires a hold that ran out. Holds ``_signal``.
        """
        hold = self._hold
        if hold is not None and time.monotonic() >= hold.until:
            self._release_hold()
            hold = None
        if hold is None:
            return False, False, None
        return True, handle is not None and hold.handle is handle, hold.until

    def _wait_turn(self, call: _Call, wait_s: float | None) -> bool:
        # Admitted when nothing runs and the engine is not kept for another handle's listen.
        # A call stopped while it waits gives up its place at once, with nothing run.
        deadline = None if wait_s is None else time.monotonic() + wait_s
        with self._signal:
            while True:
                if self._closed:  # also: closed while this call waited
                    raise RuntimeError("the voice engine is closed")
                if call.stopped:
                    return False
                kept, mine, until = self._hold_for(call.handle)
                if not self._running and (not kept or mine):
                    if mine:
                        self._hold = None
                    self._running = True
                    return True
                limits = [] if until is None else [until]
                if deadline is not None:
                    limits.append(deadline)
                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    raise TimeoutError("the voice engine is busy")
                self._signal.wait(max(0.0, min(limits) - now) if limits else None)

    @contextlib.contextmanager
    def _turn(
        self, state: EngineState, wait_s: float | None = None, handle: CallHandle | None = None
    ) -> Generator[_Call]:
        # The call is registered before it waits for its turn, so a stop() that comes while it
        # waits, or before it has set anything up, still reaches it. ``wait_s`` bounds the wait.
        call = _Call(handle=handle)
        with self._signal:
            if self._closed:
                raise RuntimeError("the voice engine is closed")
            if handle is not None and handle.stopped:
                call.stopped = True
                call.cancel.set()
            self._calls.add(call)
        try:
            if not self._wait_turn(call, wait_s):
                yield call  # stopped before its turn: the caller returns without running
                return
            call.admitted = True
            try:
                with self._signal:
                    self._state = state
                yield call
            finally:
                with self._signal:
                    self._state = "idle"
                    self._running = False
                    self._signal.notify_all()
        finally:
            with self._signal:
                self._calls.discard(call)

    def listen(
        self, timeout_s: float | None = None, *, call: CallHandle | None = None
    ) -> Utterance | None:
        """Wait for the user to say something and return it.

        Parameters
        ----------
        timeout_s : float or None, optional
            Give up if speech has not started after this many seconds (rounded up to whole
            30 ms frames). None waits as long as it takes, until ``stop``. Does not limit an
            utterance once it has started, nor a speech that began over the last reply.
        call : CallHandle or None, optional
            Lets ``stop(call=...)`` end this listen alone. A listen given the handle of a
            ``speak(then_listen=True)`` that was barged in on takes the engine the speech kept
            for it.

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
        with self._turn("listening", handle=call) as turn:
            if not turn.admitted:  # stopped while it waited: the mic was never touched
                return None
            return self._listen(turn.cancel, timeout_s)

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

    def speak(
        self,
        text: str | Iterable[str],
        *,
        barge_in: bool = True,
        call: CallHandle | None = None,
        then_listen: bool = False,
    ) -> SpeakResult:
        """Speak text, or a stream of text pieces, and wait until it is over.

        Parameters
        ----------
        text : str or Iterable of str
            What to say, or the pieces of a reply as they arrive (a streamed reply). A stream
            starts speaking after its first sentence. Cues such as ``[laughing]`` are shaped
            as for ``FishSpeaker``.
        barge_in : bool, optional
            Stop when the user talks over the speech. On by default.
        call : CallHandle or None, optional
            Lets ``stop(call=...)`` end this speech alone.
        then_listen : bool, optional
            The caller will ``listen`` next, with the same ``call``. When the user barges in,
            the engine is kept for that listen for up to ten seconds, so another caller's
            ``speak``, ``listen`` or ``play`` cannot come in between and drop the words that
            cut this speech off. Needs ``call``.

        Returns
        -------
        SpeakResult
            Whether it finished, what was heard, and what cut it off.

        Raises
        ------
        ValueError
            If ``then_listen`` is set without ``call``.
        RuntimeError
            If the engine is closed.
        PortAudioMissingError
            If PortAudio cannot be loaded for the speaker.
        OSError
            If the playback sink cannot open or write.

        Notes
        -----
        A barge-in keeps the speech that caused it, and the next ``listen`` starts from it,
        unless another ``speak`` comes first, which drops it. ``then_listen`` rules that
        out for the caller's own listen. The hold ends when that listen starts, when the
        handle is stopped, or after ten seconds; the last two also drop the kept speech.
        Text that is only narration or punctuation is skipped and counts as completed with
        nothing heard. An iterable is read on a worker thread, so it may block between pieces.
        """
        if then_listen and call is None:
            raise ValueError("then_listen needs a call handle for the listen to share")
        with self._turn("speaking", handle=call) as turn:
            if not turn.admitted:  # stopped while it waited: nothing was said
                return SpeakResult(completed=False, heard="", interrupted_by="stop")
            return self._speak(text, turn, barge_in=barge_in, then_listen=then_listen)

    def _speak(
        self, text: str | Iterable[str], call: _Call, *, barge_in: bool, then_listen: bool
    ) -> SpeakResult:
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
        return self._outcome(result, gate, call, then_listen=then_listen)

    def play(
        self,
        pcm: bytes,
        *,
        sample_rate: int,
        wait_s: float = 1.5,
        call: CallHandle | None = None,
    ) -> bool:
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
        call : CallHandle or None, optional
            Lets ``stop(call=...)`` cut this sound off alone.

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
        heard, and it emits ``Speaking`` as the sound starts. It does not watch for barge-in,
        and it leaves the carried-over speech of an earlier barge-in alone.
        """
        if wait_s < 0:
            raise ValueError("wait_s must not be negative")
        try:
            with self._turn("speaking", wait_s, call) as turn:
                if not turn.admitted:
                    return False
                sink = make_sink(
                    self._config.playback,
                    sample_rate=sample_rate,
                    device=self._device,
                    cancel=turn.cancel,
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
                    sink.finish(kill=turn.cancel.is_set())
                with self._signal:
                    return not turn.stopped
        except TimeoutError:
            return False

    def _outcome(
        self, result: TtsResult, gate: BargeGate | None, call: _Call, *, then_listen: bool
    ) -> SpeakResult:
        clip = gate.clip() if gate is not None else None
        barged = False
        with self._signal:
            # One look under the lock: a stop that lands between reading ``stopped`` and
            # keeping the engine would otherwise leave it kept for a handle already stopped.
            stopped = call.stopped
            if result.cancelled and clip is not None and not stopped:
                barged = True
                self._carry = clip
                handle = call.handle
                if then_listen and handle is not None and not handle.stopped:
                    # Before the turn ends, so nothing comes in between.
                    self._hold = _Hold(handle, time.monotonic() + _HOLD_S)
        heard = " ".join(strip_cue_tags(result.spoken_so_far).split())
        if barged:
            return SpeakResult(
                completed=False, heard=heard, interrupted_by="barge_in", interruption=clip
            )
        if result.cancelled or stopped:
            return SpeakResult(completed=False, heard=heard, interrupted_by="stop")
        if result.error_message is not None:
            return SpeakResult(completed=False, heard=heard, error=result.error_message)
        return SpeakResult(completed=True, heard=heard)
