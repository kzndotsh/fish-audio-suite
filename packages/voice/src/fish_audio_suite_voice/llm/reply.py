"""Answer a heard line: the model writes it, then Fish speaks it, whole or streamed."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, replace
from typing import Final

from fish_audio_suite_kit import (
    elapsed_ms,
    is_tts_junk,
    make_traceparent,
    prosody_for,
    trailing_cue_run,
)
from fish_audio_suite_voice.asr.outcome import HeardLine
from fish_audio_suite_voice.asr.turn_stream import BargeJudge
from fish_audio_suite_voice.capture.barge_in import BargeGate
from fish_audio_suite_voice.capture.mic import KEPT_S
from fish_audio_suite_voice.capture.portaudio import PortAudioMissingError
from fish_audio_suite_voice.config.playback_kind import PlaybackKind, parse_playback
from fish_audio_suite_voice.llm.eager_voice import EagerVoice, PlayNow
from fish_audio_suite_voice.llm.speculate import Speculation
from fish_audio_suite_voice.llm.token_pipe import TokenPipe
from fish_audio_suite_voice.llm.transports import ChatEmptyReplyError, ChatUnusableError
from fish_audio_suite_voice.logutil.debug import debug, warn
from fish_audio_suite_voice.session.cancel import is_cancel_noise, is_own_cancel, reap
from fish_audio_suite_voice.session.events import (
    EVENTS,
    ExitCode,
    ReplyEnd,
    ReplyHeard,
    ReplyToken,
    Speaking,
    notice,
)
from fish_audio_suite_voice.session.latency import LatencySnapshot
from fish_audio_suite_voice.session.state import Chat, DuplexContext
from fish_audio_suite_voice.tts.duck import Duck
from fish_audio_suite_voice.tts.playback import PlaybackSink, SounddeviceSink, make_sink
from fish_audio_suite_voice.tts.played_text import (
    Unheard,
    as_recorded,
    heard_chars,
    heard_written,
    unheard,
)
from fish_audio_suite_voice.tts.reply_mark import ReplyMark
from fish_audio_suite_voice.tts.websocket import TtsResult

__all__ = [
    "collect_reply",
    "drop_speculation",
    "speak_reply",
    "start_reply_early",
    "start_speculation",
    "stream_turn",
]

# ReplyHeard is sent at most once per this much audio: a display redraws the reply on each.
_HEARD_EVERY_S: Final = 0.1
# The barge watch notices its stop flag within one mic poll (0.2 s). The join
# waits that out, so the watch has stopped reading before the next listen starts.
_BARGE_JOIN_S: Final = 1.0
# How long the model may go on writing after the user stopped the voice. Well under the
# mic's ``KEPT_S``, so the words said meanwhile are still there for the next listen.
_FINISH_AFTER_CUT_S: Final = KEPT_S - 10
# A reply that writes this many cues in a row with no word between them has stopped
# talking: a model can fall into writing nothing but silent cues until its token limit.
_CUE_LOOP_RUN: Final = 6
# The end of the reply that is checked for that run, long enough to hold it.
_CUE_LOOP_TAIL: Final = 2000


def start_speculation(
    chat: Chat,
    text: str,
    *,
    tone: tuple[str, ...] = (),
    on_token: Callable[[str], None] | None = None,
    on_end: Callable[[], None] | None = None,
) -> None:
    """Start writing the reply for ``text``, which the recogniser thinks is probably the whole turn.

    Parameters
    ----------
    chat : Chat
        The conversation. Its history is not touched: it only gains the line once the
        turn is confirmed.
    text : str
        The words so far.
    tone : tuple of str, optional
        How the voice sounded so far, given to the model as the confirmed turn's would be.
    on_token : Callable or None, optional
        Also given each token of the early reply, such as to speak it early.
    on_end : Callable or None, optional
        Called once when the early reply ends.

    Notes
    -----
    The request is built the way the reply's own is, from a copy of the conversation with
    the line added, and the tone hint when there is one. The turn's trace id does not
    exist yet. The reply is tagged with the user's whole last
    message, which joins ``text`` to an earlier line that got no reply, because that is
    what the confirmed turn is checked against.
    """
    drop_speculation(chat)
    asked = chat.history.copy()
    asked.add_user_line(text)
    chat.speculation = Speculation(
        chat.backend,
        chat.view.messages(asked, tone),
        asked.last_user(),
        on_token=on_token,
        on_end=on_end,
        tone=tone,
    )


def start_reply_early(ctx: DuplexContext, text: str, tone: tuple[str, ...] = ()) -> None:
    """Start the reply at the recogniser's early end of turn, and its voice with ``eager_tts``.

    Parameters
    ----------
    ctx : DuplexContext
        Session state.
    text : str
        The words so far.
    tone : tuple of str, optional
        How the voice sounded so far (``FISH_VOICE_HEAR_TONE``).

    Notes
    -----
    The voice is only spoken early for a reply that streams to Fish, since only
    ``stream_turn`` can take it over.
    """
    if not (ctx.config.stt.eager_tts and ctx.config.stream_tts):
        start_speculation(ctx.chat, text, tone=tone)
        return
    pipe = TokenPipe()
    start_speculation(ctx.chat, text, tone=tone, on_token=pipe.push, on_end=pipe.close)
    ahead = ctx.chat.speculation
    if ahead is None:
        return
    play = None
    if ctx.config.stt.eager_play:
        depth = ctx.config.barge.duck_db
        play = PlayNow(
            sink=lambda cancel, mark, duck: _reply_sink(ctx, cancel, duck, mark),
            duck=Duck(depth) if depth > 0 else None,
        )
    ahead.voice = EagerVoice(ctx.tts, _sink_shape(ctx), pipe, play=play)


def _sink_shape(ctx: DuplexContext) -> PlaybackSink:
    """Build a sink like the reply's, never started, to choose Fish's format and the tone."""
    c = ctx.config
    return make_sink(
        c.playback,
        sample_rate=c.tts.sample_rate,
        device=ctx.device,
        latency=ctx.sink_latency,
        line=ctx.speaker_line,
    )


async def _early_voice(ctx: DuplexContext, tone: tuple[str, ...]) -> EagerVoice | None:
    """Return the voice spoken early, if it answers the confirmed line. Drop it otherwise."""
    ahead = ctx.chat.speculation
    voice = ahead.voice if ahead is not None else None
    if ahead is None or not isinstance(voice, EagerVoice):
        return None
    if ahead.matches(ctx.chat.history.last_user(), tone):
        return voice
    voice.drop()
    await voice.settle()  # one Fish turn at a time: let it end before the reply's own
    return None


def drop_speculation(chat: Chat) -> None:
    """Throw away a reply that was being written ahead of time, if there is one.

    Parameters
    ----------
    chat : Chat
        The conversation.
    """
    if chat.speculation is not None:
        chat.speculation.cancel()
        chat.speculation = None
        debug("llm.speculate dropped")


def _tokens_for(
    chat: Chat,
    llm_cancel: asyncio.Event,
    trace_id: str | None,
    tone: tuple[str, ...] = (),
) -> AsyncIterator[str]:
    """Return the reply's tokens: the one already being written if it answers this line."""
    ahead, chat.speculation = chat.speculation, None
    chat.speculation_lead_ms = None
    if ahead is not None and ahead.matches(chat.history.last_user(), tone):
        chat.speculation_lead_ms = elapsed_ms(ahead.started)
        debug(
            "llm.speculate hit, the reply was already being written ({:.0f}ms ahead)",
            chat.speculation_lead_ms,
        )
        return ahead.replay(llm_cancel)
    if ahead is not None:
        debug("llm.speculate miss: the words changed, asking again")
        ahead.cancel()
    return chat.backend.stream(chat.messages(tone), cancel=llm_cancel, trace_id=trace_id)


async def collect_reply(
    chat: Chat,
    *,
    llm_cancel: asyncio.Event,
    trace_id: str | None,
    started: float,
    on_token: Callable[[str], None] | None = None,
    tone: tuple[str, ...] = (),
) -> tuple[str, float | None]:
    """Stream the model's reply into one string, timing its first token.

    A ``ChatUnusableError`` from the backend propagates to the caller. A reply that writes
    ``_CUE_LOOP_RUN`` cues in a row with no words is ended there by setting ``llm_cancel``,
    and what it wrote so far is the reply.
    """
    parts: list[str] = []
    tail = ""
    ttft_ms: float | None = None
    tokens = _tokens_for(chat, llm_cancel, trace_id, tone)
    try:
        async for tok in tokens:
            if ttft_ms is None:
                ttft_ms = elapsed_ms(started)
                debug("llm.first_token {:.0f}ms", ttft_ms)
            parts.append(tok)
            EVENTS.emit(ReplyToken(tok))
            if on_token is not None:
                on_token(tok)
            tail = (tail + tok)[-_CUE_LOOP_TAIL:]
            if "]" in tok and trailing_cue_run(tail) >= _CUE_LOOP_RUN:
                warn(f"[llm] {_CUE_LOOP_RUN} cues in a row with no words, ending the reply")
                llm_cancel.set()
    except asyncio.CancelledError:
        # Our own cancel flag ends the reply early. Any other cancellation
        # (asyncio.timeout, a task group, an outer cancel) must propagate.
        if not is_own_cancel(llm_cancel):
            raise
    except ChatEmptyReplyError as empty:
        # Only here, for the reply this turn uses: an early guess thrown away stays quiet.
        notice(f"  {empty}")
    except (BaseExceptionGroup, RuntimeError) as e:
        if not is_cancel_noise(e, cancelled=llm_cancel.is_set()):
            warn(f"[llm] {e}")
    reply = "".join(parts).strip()
    EVENTS.emit(ReplyEnd(reply))
    return reply, ttft_ms


def _first_audio(into: list[float], at: float | None = None) -> None:
    # ``at`` is when a voice spoken early started playing, before the turn was confirmed.
    into.append(time.perf_counter() if at is None else at)
    EVENTS.emit(Speaking())


def _after_speech(
    ctx: DuplexContext,
    snapshot: LatencySnapshot,
    result: TtsResult,
    *,
    written: str,
    started: float,
    first_audio_at: float | None = None,
    record: bool = True,
) -> tuple[LatencySnapshot, ExitCode | None]:
    """Record the reply and fold the TTS result into the timings.

    A reply whose voice the user stopped (a barge-in, typing, Esc) is recorded whole: the
    model wrote it all and the user can read it. A reply that failed, or was cut by quit,
    keeps only what was heard of ``written``. With ``record`` False nothing is recorded,
    for the rest of a reply that was recorded whole already.
    """
    c = ctx.config
    notes = ["cancelled" if result.cancelled else "", "no audio" if not result.got_audio else ""]
    if result.failed:
        notes.append(f"error={result.error_status} {result.error_message or ''}".strip())
    # mpv is sent MP3, so its bytes say nothing of the length. The others get 16-bit mono.
    audio_s = (
        None
        if parse_playback(c.playback) is PlaybackKind.MPV
        else result.bytes_played / (2 * c.tts.sample_rate)
    )
    debug(
        "tts.done spoken={} chars, played {} kB{} {}",
        len(result.spoken_so_far),
        result.bytes_played // 1000,
        "" if audio_s is None else f" ({audio_s:.1f}s of audio)",
        " ".join(note for note in notes if note),
    )
    stopped = (
        result.cancelled
        and not result.failed
        and not ctx.turn_input.session.quit_requested.is_set()
    )
    if record and stopped:
        ctx.chat.history.add_reply(as_recorded(written), interrupted=False)
    elif record and (result.got_audio or not result.cancelled):
        # Fish was sent cues the model never wrote: the mood carried into each sentence and
        # the default lead. Kept, they would teach the model to open every reply the same way.
        ctx.chat.history.add_reply(
            heard_written(written, result.spoken_so_far),
            interrupted=result.cancelled or result.failed,
        )
    if result.fatal:
        return snapshot, ExitCode.FATAL
    if not result.got_audio and result.cancelled:
        notice("  [tts cancelled before audio]")
    elif not result.got_audio and not result.failed:
        notice(f"  [tts silent] voice={c.fish_voice_id} model={c.tts_model}")
    return (
        replace(
            snapshot,
            tts_first_text_ms=result.tts_first_text_ms,
            tts_first_audio_ms=result.tts_first_audio_ms,
            # From the start of ASR, so it covers the whole wait after you stop talking.
            first_audio_ms=None if first_audio_at is None else (first_audio_at - started) * 1000,
            voice_to_voice_ms=elapsed_ms(started),
            output_ms=result.output_latency_ms,
            first_chunk_chars=result.first_chunk_chars,
            interrupted=result.cancelled,
            tts_chars=len(result.spoken_so_far),
            audio_s=audio_s,
        ),
        None,
    )


class _HeardReport:
    """Turn the seconds of a reply the sink has played into ``ReplyHeard`` events.

    Called on the playback thread each time the sink reports a level. It sends the count
    at most once per ``_HEARD_EVERY_S`` of audio, which plays in real time, and only when it
    has grown, so the audio path does no more than a comparison per level.
    """

    def __init__(self, speed: float) -> None:
        self._speed = speed
        self._chars = 0
        self._next_s = 0.0

    def __call__(self, heard_s: float) -> None:
        if heard_s < self._next_s:
            return
        chars = heard_chars(heard_s, self._speed)
        if chars > self._chars:
            self._chars, self._next_s = chars, heard_s + _HEARD_EVERY_S
            EVENTS.emit(ReplyHeard(chars))


def _reply_duck(ctx: DuplexContext, judge: BargeJudge | None) -> Duck | None:
    """Return the gain that quiets this reply while Fish judges speech over it, if any.

    None without a judge (the reply stops at a trip, so there is nothing to wait out) and
    with ``FISH_VOICE_BARGE_DUCK_DB=0``.
    """
    depth = ctx.config.barge.duck_db
    if judge is None or depth <= 0:
        return None
    return Duck(depth)


def _duck_and_mark(
    ctx: DuplexContext, early: EagerVoice | None, judge: BargeJudge | None
) -> tuple[Duck | None, ReplyMark]:
    """Return the reply's duck and mark. A voice already playing keeps its own sink's."""
    now = early.play if early is not None else None
    if now is not None:
        return now.duck, now.mark
    return _reply_duck(ctx, judge), ReplyMark()


def _duck_switch(duck: Duck | None) -> Callable[[bool], None] | None:
    """Turn ``duck`` into the barge-in gate's switch: True lowers the reply, False restores it."""
    if duck is None:
        return None

    def switch(lowered: bool) -> None:
        if lowered:
            debug("barge.duck the reply plays quieter while Fish decides")
            duck.lower()
        elif duck.lowered:
            debug("barge.duck the reply plays at full volume again")
            duck.restore()

    return switch


def _reply_sink(
    ctx: DuplexContext,
    cancel: threading.Event,
    duck: Duck | None = None,
    mark: ReplyMark | None = None,
) -> PlaybackSink:
    """Open the session's playback sink for one reply. It says which format Fish sends.

    A sink that plays on the sound card also says how much of the reply has been heard:
    ``ReplyHeard(0)`` now, then the count as it grows. ``duck`` lowers it while Fish
    judges speech over it. ``mark`` is marked with each reply slice it plays, for barge-in.
    """
    c = ctx.config
    sink = make_sink(
        c.playback,
        path=None,
        sample_rate=c.tts.sample_rate,
        device=ctx.device,
        cancel=cancel,
        aec=ctx.turn_input.mic.aec,
        latency=ctx.sink_latency,
        on_played=_HeardReport(prosody_for(c.tts_model, c.tts.speed, c.tts.volume)[0]),
        duck=duck,
        reply_mark=mark,
        line=ctx.speaker_line,
    )
    if isinstance(sink, SounddeviceSink):
        EVENTS.emit(ReplyHeard(0))
    return sink


def _trace(trace_id: str | None) -> dict[str, str]:
    """Return the trace header a reply's Fish turn shares with the turn it answers."""
    return {"traceparent": make_traceparent(trace_id=trace_id)}


def _keep_for_resume(ctx: DuplexContext, sent: str, result: TtsResult, barge: BargeGate) -> None:
    # A barge-in keeps the clip that tripped it. If that clip turns out to be
    # noise, the rest of the reply is spoken again.
    clip = barge.clip()
    if result.cancelled and clip is not None:
        ctx.turn_input.carry.keep(
            clip, unheard(sent, result.spoken_so_far) if result.got_audio else None
        )


def _barge_judge(ctx: DuplexContext) -> tuple[BargeJudge | None, asyncio.Task[None] | None]:
    """Start Fish judging speech over this reply, when it is asked to and can.

    Returns
    -------
    tuple of BargeJudge or None and asyncio.Task or None
        The judge for the barge-in gate, and the task telling Fish the reply plays, which
        ``_finish_judge`` ends. Both None with ``FISH_VOICE_BARGE_JUDGE=local``, without a
        connection kept across turns, or while muted, when nothing is heard.
    """
    shared = ctx.stt_turns
    if ctx.config.barge.judge != "fish" or shared is None or ctx.turn_input.muted():
        return None, None
    judge = shared.judge()
    return judge, asyncio.create_task(judge.start())


async def _finish_judge(judge: BargeJudge | None, starting: asyncio.Task[None] | None) -> None:
    """Tell Fish the reply is over, after the barge-in watch has stopped hearing."""
    if judge is None or starting is None:
        return
    if not starting.done():
        starting.cancel()  # the reply ended while it was still connecting
    await reap(starting)
    await judge.finish()


async def speak_reply(
    ctx: DuplexContext,
    reply: str | Unheard,
    cancel: threading.Event,
    snapshot: LatencySnapshot,
    *,
    started: float,
    trace_id: str | None,
) -> tuple[LatencySnapshot, ExitCode | None]:
    """Speak a finished reply through one TTS turn on the TTS loop.

    ``reply`` is the model's text, or the rest of a reply a false barge-in cut off. That
    rest is not recorded again: the reply it came from was recorded whole.
    """
    c = ctx.config
    resumed = isinstance(reply, Unheard)
    prepared = c.cue_style.shape(reply.sent if resumed else reply)
    if is_tts_junk(prepared, drop_narration=c.drop_narration):
        notice("  (skip junk TTS)")
        return snapshot, None
    judge, starting = _barge_judge(ctx)
    duck = _reply_duck(ctx, judge)
    mark = ReplyMark()
    barge = BargeGate(
        mic=ctx.turn_input.mic,
        tune=c.barge,
        listen=c.listen,
        muted=ctx.turn_input.muted,
        judge=judge,
        duck=_duck_switch(duck),
        playing=mark.playing,
    )
    thread = barge.start_after_bleed(cancel)
    sink = _reply_sink(ctx, cancel, duck, mark)
    try:
        try:
            first_audio: list[float] = []
            result = await asyncio.to_thread(
                ctx.tts.speak_shaped,
                prepared,
                sink,
                cancel=cancel,
                on_first_audio=lambda: _first_audio(first_audio),
                trace_headers=_trace(trace_id),
            )
        except PortAudioMissingError as exc:
            warn(str(exc))
            return snapshot, ExitCode.FATAL
        _keep_for_resume(ctx, prepared, result, barge)
        return _after_speech(
            ctx,
            snapshot,
            result,
            written=prepared,
            started=started,
            first_audio_at=first_audio[0] if first_audio else None,
            record=not resumed,
        )
    finally:
        # The barge watch reads the mic until this is set. The next listen
        # starts as soon as this function returns.
        cancel.set()
        thread.join(timeout=_BARGE_JOIN_S)
        await _finish_judge(judge, starting)


def _end_llm_when_tts_stops(task: asyncio.Future[TtsResult], llm_cancel: asyncio.Event) -> None:
    # A dead sink or a fatal Fish error ends the reply, so the model stops too. A
    # barge-in stops only the voice: the model writes the reply in full and it is
    # recorded whole (quit sets ``llm_cancel`` itself), but for no more than
    # ``_FINISH_AFTER_CUT_S``, because nothing reads the mic until the turn ends and the
    # mic keeps only ``KEPT_S`` of audio. A Fish failure before any audio leaves the
    # model running, and the finished reply is spoken afterwards on the whole-string path.
    if task.cancelled() or task.exception() is not None or task.result().fatal:
        llm_cancel.set()
    elif task.result().cancelled:
        asyncio.get_running_loop().call_later(_FINISH_AFTER_CUT_S, llm_cancel.set)


@dataclass(frozen=True, slots=True)
class _VoiceTo:
    """Where a streamed reply's voice comes from and goes."""

    pipe: TokenPipe
    sink: PlaybackSink
    cancel: threading.Event
    on_first_audio: Callable[[], None]
    heard: HeardLine


def _start_voice(
    ctx: DuplexContext, early: EagerVoice | None, to: _VoiceTo
) -> asyncio.Future[TtsResult]:
    """Start the reply's Fish turn, or take over the one already speaking it early."""
    if early is not None:
        # Fish is already speaking this reply: its tokens reach it from the early reply.
        return early.take(to.sink, to.cancel, to.on_first_audio)
    return asyncio.create_task(
        asyncio.to_thread(
            ctx.tts.speak_stream,
            to.pipe,
            to.sink,
            cancel=to.cancel,
            on_first_audio=to.on_first_audio,
            trace_headers=_trace(to.heard.trace_id),
        )
    )


async def stream_turn(
    ctx: DuplexContext,
    heard: HeardLine,
    cancel: threading.Event,
    llm_cancel: asyncio.Event,
) -> tuple[LatencySnapshot, ExitCode | None]:
    """Speak the reply while the model is still writing it.

    Parameters
    ----------
    ctx : DuplexContext
        Session state.
    heard : HeardLine
        The accepted user line.
    cancel : threading.Event
        Stops the TTS turn.
    llm_cancel : asyncio.Event
        Stops the model.

    Returns
    -------
    tuple of LatencySnapshot and int or None
        Timings and an exit code when the turn hit a fatal error.

    Notes
    -----
    Tokens go to the TTS thread as they arrive. The barge-in gate arms at the
    first audio chunk, not at the start, so it does not listen to a silent
    speaker. A Fish failure before any audio falls back to speaking the
    finished reply. A ``ChatUnusableError`` lets the Fish turn end, then
    returns ``ExitCode.FATAL``.
    """
    c = ctx.config
    pipe = TokenPipe()
    early = await _early_voice(ctx, heard.tone)
    judge, starting = _barge_judge(ctx)
    duck, mark = _duck_and_mark(ctx, early, judge)
    barge = BargeGate(
        mic=ctx.turn_input.mic,
        tune=c.barge,
        listen=c.listen,
        muted=ctx.turn_input.muted,
        judge=judge,
        duck=_duck_switch(duck),
        playing=mark.playing,
    )
    barge_threads: list[threading.Thread] = []
    first_audio: list[float] = []

    def on_first_audio() -> None:
        _first_audio(first_audio, early.first_audio_at if early is not None else None)
        barge_threads.append(barge.start_after_bleed(cancel))

    playing = early.played if early is not None else None
    sink = playing if playing is not None else _reply_sink(ctx, cancel, duck, mark)
    snapshot = LatencySnapshot(
        asr_ms=heard.asr_ms, trace_id=heard.trace_id, end_wait_ms=heard.end_wait_ms
    )
    # The streamed reply goes to Fish as the model writes it, so unlike ``speak_reply`` it
    # gets no junk check: that cannot be decided before the whole reply is known.
    tts_task = _start_voice(ctx, early, _VoiceTo(pipe, sink, cancel, on_first_audio, heard))
    tts_task.add_done_callback(lambda task: _end_llm_when_tts_stops(task, llm_cancel))
    reply = ""
    ttft_ms: float | None = None
    unusable = False
    try:
        try:
            reply, ttft_ms = await collect_reply(
                ctx.chat,
                llm_cancel=llm_cancel,
                trace_id=heard.trace_id,
                started=time.perf_counter(),
                on_token=pipe.push if early is None else None,
                tone=heard.tone,
            )
        except ChatUnusableError:
            # The Fish turn is already open, so it ends the usual way first.
            unusable = True
        finally:
            pipe.close()
        snapshot = replace(
            snapshot,
            llm_first_token_ms=ttft_ms,
            speculation_lead_ms=ctx.chat.speculation_lead_ms,
        )
        if not reply.strip():
            # Stop the turn before Fish is asked to flush nothing.
            cancel.set()
        try:
            result = await tts_task
        except PortAudioMissingError as exc:
            warn(str(exc))
            return snapshot, ExitCode.FATAL
        # Not the pieces the stream sent: the resumed rest and what the conversation records
        # are cut from the reply shaped whole, as it would have been spoken without streaming.
        written = c.cue_style.shape(reply)
        _keep_for_resume(ctx, written, result, barge)
    finally:
        cancel.set()
        for thread in barge_threads:
            thread.join(timeout=_BARGE_JOIN_S)
        await _finish_judge(judge, starting)
    if not reply.strip():
        # Nothing to say. The non-streaming path never opens a Fish turn for an
        # empty reply, so skip the "silent" report and the history entry too.
        debug("tts.stream empty reply, nothing to speak")
        return snapshot, ExitCode.FATAL if unusable else None
    failed_early = (
        not result.got_audio and not result.cancelled and result.failed and not result.fatal
    )
    if failed_early and reply and not ctx.turn_input.session.quit_requested.is_set():
        debug("tts.stream failed before audio, speaking the finished reply")
        retry_cancel = threading.Event()
        # A quit after this point sets the new flag too: ``TurnSignals`` keeps it.
        ctx.turn_input.session.turn.bind(retry_cancel, llm_cancel)
        return await speak_reply(
            ctx, reply, retry_cancel, snapshot, started=heard.started, trace_id=heard.trace_id
        )
    return _after_speech(
        ctx,
        snapshot,
        result,
        written=written,
        started=heard.started,
        first_audio_at=first_audio[0] if first_audio else None,
    )
