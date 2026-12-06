"""Listen for one turn, through Fish ASR or a streaming recogniser, and say what was heard.

This module only runs the listen: which recogniser hears the turn, the carried clip it starts
from, and the turn judges' loops over clips. Each recogniser returns a
``asr.result.Recognised`` and ``asr.outcome.heard_line`` judges it, whichever path it took.
"""

from __future__ import annotations

import asyncio
import functools
import io
import time
import wave
from dataclasses import replace
from typing import Final

from fish_audio_suite_kit import is_asr_hallucination, is_same_utterance, split_cues
from fish_audio_suite_voice.asr.backends import recogniser
from fish_audio_suite_voice.asr.outcome import Circumstances, HeardLine, heard_line
from fish_audio_suite_voice.asr.result import (
    BargeIn,
    CarriedClip,
    NoTurn,
    Recognised,
    StreamFallback,
    Transcript,
)
from fish_audio_suite_voice.asr.smart_turn import AudioTurnJudge, SmartTurn, shared_smart_turn
from fish_audio_suite_voice.asr.streaming import stream_turn
from fish_audio_suite_voice.asr.transcribe import transcribe_clip
from fish_audio_suite_voice.asr.turn_check import (
    OpenTurn,
    Reopened,
    continuation_tune,
    first_clip_tune,
    wait_frames,
)
from fish_audio_suite_voice.asr.turn_stream import ContextLine, RecogniserSettings, SharedTurns
from fish_audio_suite_voice.capture.listen import mic_failure, record_utterance
from fish_audio_suite_voice.capture.pcm import FRAME_MS, SAMPLE_RATE, write_mono_wav
from fish_audio_suite_voice.capture.portaudio import PortAudioMissingError
from fish_audio_suite_voice.config.tune import ListenTune, TurnTune
from fish_audio_suite_voice.llm.reply import drop_speculation, start_speculation
from fish_audio_suite_voice.logutil.debug import (
    clear_turn,
    debug,
    debug_enabled,
    mark_turn,
    trace,
)
from fish_audio_suite_voice.session.cancel import StopFlag, any_of
from fish_audio_suite_voice.session.conversation import Conversation
from fish_audio_suite_voice.session.events import EVENTS, Listening
from fish_audio_suite_voice.session.state import DuplexContext

__all__ = ["hear_line", "open_shared_turns", "spoken_lines"]


async def hear_line(
    ctx: DuplexContext,
    last_user: str,
    *,
    stop: StopFlag | None = None,
    wrap_up: StopFlag | None = None,
) -> HeardLine:
    """Listen for one turn and return what was heard.

    Parameters
    ----------
    ctx : DuplexContext
        The session.
    last_user : str
        The previous user line, to drop a stale copy of it.
    stop : StopFlag or None, optional
        Also ends the recording when set, such as a typed line. The session's quit flag
        always does.
    wrap_up : StopFlag or None, optional
        Ends the turn when set, such as a mute, keeping the words the streaming recogniser
        has heard so far. On the Fish ASR path it ends the recording like ``stop``.

    Returns
    -------
    HeardLine
        What the loop should do next.
    """
    if debug_enabled():
        debug("listen.waiting for you")
    EVENTS.emit(Listening())
    clear_turn()
    trace("listen.waiting device={}", ctx.device)
    quit_requested = ctx.turn_input.session.quit_requested
    stopper = quit_requested if stop is None else any_of(quit_requested, stop)
    barge = ctx.turn_input.carry.take_clip()
    carried: CarriedClip | None = barge
    opened = time.monotonic()
    outcome: Transcript | NoTurn | None = None
    ended = opened
    # Words the recogniser committed while no turn was open: said over the reply without
    # tripping barge-in, or going on as it ended. With nothing else to hear, they are the turn.
    unread = _take_unread(ctx)
    only_unread = bool(unread) and barge is None
    if only_unread:
        debug("listen.unread took {} words heard over the reply as the turn", len(unread.split()))
        outcome = Transcript(unread, started=time.perf_counter())
        if not quit_requested.is_set():
            mark_turn()
    elif recogniser(ctx.config.stt.provider) is not None:
        streamed = await _hear_streaming(ctx, barge, stopper, wrap_up)
        ended = time.monotonic()
        if isinstance(streamed, StreamFallback):
            # The streaming recogniser failed once speech had started. The batch recogniser
            # carries on from the speech captured so far, as one listen opened at ``opened``.
            carried = streamed
        else:
            outcome = streamed
            if isinstance(outcome, Transcript) and not quit_requested.is_set():
                mark_turn()
    if outcome is None:
        drop_speculation(ctx.chat)
        outcome, ended = await _hear_batch(
            ctx, carried, stopper if wrap_up is None else any_of(stopper, wrap_up)
        )
    if not only_unread:
        # Words kept before a barge-in, or committed while this listen waited for speech, go
        # first, so none is lost or answered on its own later.
        held = " ".join(words for words in (unread, _take_unread(ctx)) if words)
        outcome, only_unread = _with_unread(held, outcome)
    line = heard_line(
        outcome,
        Circumstances(
            last_user=last_user,
            carried=carried,
            opened=opened,
            ended=ended,
            repeat_window_s=ctx.config.repeat_window_s,
            unread=only_unread and barge is None,
        ),
        quit_requested=quit_requested,
    )
    if line.kind != "line":
        drop_speculation(ctx.chat)  # no turn to answer, so a reply started for one is no use
    return line


def _take_unread(ctx: DuplexContext) -> str:
    return ctx.stt_turns.take_unread() if ctx.stt_turns is not None else ""


def _with_unread(held: str, outcome: Transcript | NoTurn) -> tuple[Transcript | NoTurn, bool]:
    """Put words heard while no turn was open in front of what the listen heard.

    Returns
    -------
    tuple of (Transcript or NoTurn) and bool
        The outcome, and whether its words are only the held ones.
    """
    if not held:
        return outcome, False
    if isinstance(outcome, Transcript):
        if is_same_utterance(held, outcome.text):  # the same speech, heard twice
            return outcome, False
        debug("listen.unread put {} earlier words before the turn", len(held.split()))
        return replace(outcome, text=f"{held} {outcome.text}"), False
    if outcome.reason in ("noise", "again"):
        debug("listen.unread took {} words heard with no turn open", len(held.split()))
        return Transcript(held, started=time.perf_counter()), True
    return outcome, False  # stopped, quit or fatal: no turn to answer


def _recogniser_settings(ctx: DuplexContext) -> RecogniserSettings:
    return RecogniserSettings(
        ctx.config.stt, fish_key=ctx.config.fish_api_key, fish_base=ctx.config.fish_base
    )


def spoken_lines(conversation: Conversation) -> list[ContextLine]:
    """Return the conversation as a recogniser is told it: who said what, without cues.

    Parameters
    ----------
    conversation : Conversation
        The record. It is not changed.

    Returns
    -------
    list of ContextLine
        Every visible turn, oldest first: each line of the user's, then the words of the
        reply the user heard (an edit when there is one), with no ``[cue]`` or paired tags.
        Hidden turns and empty lines are left out.

    Examples
    --------
    >>> from fish_audio_suite_voice.session.conversation import Conversation
    >>> chat = Conversation("system")
    >>> chat.add_user_line("Hi")
    >>> chat.add_reply("[happy] Hello!", interrupted=False)
    >>> [(line.role, line.text) for line in spoken_lines(chat)]
    [('user', 'Hi'), ('assistant', 'Hello!')]
    """
    lines: list[ContextLine] = []
    for turn in conversation.turns:
        if turn.hidden:
            continue
        lines += [
            ContextLine("user", said) for raw in turn.user.split("\n") if (said := raw.strip())
        ]
        if turn.reply is not None:
            words = "".join(piece for piece, is_cue in split_cues(turn.reply.content) if not is_cue)
            if said := " ".join(words.split()):
                lines.append(ContextLine("assistant", said))
    return lines


def open_shared_turns(ctx: DuplexContext) -> SharedTurns | None:
    """Make the session's connection to a recogniser that keeps one open across turns.

    Parameters
    ----------
    ctx : DuplexContext
        The session. Its chat is read for the conversation each time the recogniser is told
        it, so a chat switched or edited later is the one told.

    Returns
    -------
    SharedTurns or None
        Nothing is connected until a turn's speech starts; the caller closes it when the
        session ends. None when the chosen recogniser opens a connection per turn, or none
        streams.
    """
    settings = _recogniser_settings(ctx)
    spec = recogniser(settings.stt.provider)
    if spec is None or spec.shared is None:
        return None
    chat = ctx.chat
    return spec.shared(
        spec.url(settings), spec.key(settings), settings, lambda: spoken_lines(chat.history)
    )


async def _hear_streaming(
    ctx: DuplexContext, barge: BargeIn | None, stop: StopFlag, wrap_up: StopFlag | None
) -> Recognised:
    """Hear one turn through the streaming recogniser, from the barge-in clip if there is one."""
    eager = ctx.config.stt.eager
    shared = ctx.stt_turns
    return await stream_turn(
        settings=_recogniser_settings(ctx),
        listen=ctx.config.listen,
        mic=ctx.turn_input.mic,
        quit_requested=ctx.turn_input.session.quit_requested,
        stop=stop,
        wrap_up=wrap_up,
        carried=barge,
        on_eager=functools.partial(start_speculation, ctx.chat) if eager else None,
        on_resumed=functools.partial(drop_speculation, ctx.chat) if eager else None,
        held=ctx.turn_input.typing,
        make_stream=(lambda _url, _key: shared.turn()) if shared is not None else None,
    )


async def _hear_batch(
    ctx: DuplexContext, carried: CarriedClip | None, stop: StopFlag
) -> tuple[Transcript | NoTurn, float]:
    """Record a clip and hear it with Fish ASR, through the end-of-turn check when it is on.

    Returns
    -------
    tuple of (Transcript or NoTurn) and float
        What was heard, and ``time.monotonic()`` when the clip was recorded.
    """
    turn = ctx.config.turn
    first_tune = (
        _audio_clip_tune(ctx.config.listen, turn)
        if turn.judge == "audio"
        else first_clip_tune(ctx.config.listen, turn)
    )
    try:
        wav = await asyncio.to_thread(
            record_utterance,
            ctx.turn_input.mic,
            stop,
            carried=carried,
            tune=first_tune,
            held=ctx.turn_input.typing,
        )
    except PortAudioMissingError as e:
        return mic_failure(e), time.monotonic()
    ended = time.monotonic()
    if ctx.turn_input.session.quit_requested.is_set():
        return NoTurn("stopped"), ended
    if not wav:
        debug("listen.dropped (too short or none)")
        return NoTurn("noise"), ended
    mark_turn()
    if turn.judge == "words":
        return await _hear_checked(ctx, wav, stop, first_tune), ended
    if turn.judge == "audio":
        return await _hear_audio_judged(ctx, wav, stop, first_tune), ended
    heard = await transcribe_clip(
        wav, ctx.config, cancel=ctx.turn_input.session.quit_requested, client=ctx.asr_http
    )
    if isinstance(heard, Transcript):
        heard = replace(heard, end_wait_ms=_silence_ms(first_tune))
    return heard, ended


def _silence_ms(tune: ListenTune) -> float:
    """Return the silence a clip recorded with ``tune`` ended on, in milliseconds."""
    return float(tune.end_silence_frames * FRAME_MS)


async def _hear_checked(
    ctx: DuplexContext, wav: bytes, stop: StopFlag, first_tune: ListenTune
) -> Transcript | NoTurn:
    """Transcribe a clip that ended on a short silence, and carry on if the turn is not over.

    While each clip is transcribed the mic is already listening for a continuation. When
    the words so far look finished that recording is dropped. Otherwise it is awaited, its
    transcript is joined on, and the combined line is judged again, up to the turn's cap.
    The first clip's words are kept whatever happens to a continuation.
    """
    # A continuation ends on this tune's silence, so a joined line reports that wait.
    more_tune = continuation_tune(ctx.config.listen, ctx.config.turn)
    last: Transcript | None = None
    open_turn = OpenTurn()
    clip: bytes | None = wav
    while clip is not None:
        reopened = _reopen(ctx, stop, open_turn, more_tune)
        try:
            got = await transcribe_clip(
                clip, ctx.config, cancel=ctx.turn_input.session.quit_requested, client=ctx.asr_http
            )
            if isinstance(got, NoTurn):
                if got.reason != "again" or last is None:
                    return got
                break  # the words so far were heard, so a failed continuation only ends the turn
            if last is not None and is_asr_hallucination(got.text):
                break  # noise caught as a continuation
            last = got
            open_turn = open_turn.add(got.text, got.tone)
            if reopened is None or open_turn.judgement().finished:
                break
            debug(
                "turn.extend {} clip={} {!r}",
                open_turn.judgement().reason,
                open_turn.clips,
                open_turn.text[-60:],
            )
            try:
                clip = await reopened.clip()
            except PortAudioMissingError as e:
                return mic_failure(e)
        finally:
            if reopened is not None:
                await reopened.drop()
    if last is None or stop.is_set():
        return NoTurn("stopped")
    return replace(
        last,
        text=open_turn.text,
        tone=open_turn.tone,
        clips=open_turn.clips,
        end_wait_ms=_silence_ms(first_tune if open_turn.clips == 1 else more_tune),
    )


def _reopen(
    ctx: DuplexContext, stop: StopFlag, open_turn: OpenTurn, tune: ListenTune
) -> Reopened | None:
    """Start listening for a continuation, unless the turn has used them all or the mic is muted."""
    turn = ctx.config.turn
    if not open_turn.room_for_more(turn) or ctx.turn_input.muted() or stop.is_set():
        return None
    wait = wait_frames(turn)

    def record(flag: StopFlag) -> bytes | None:
        return record_utterance(
            ctx.turn_input.mic, flag, tune=tune, give_up_frames=wait, held=ctx.turn_input.typing
        )

    return Reopened(record, stop)


# The audio judge calls a turn finished above this chance, as Smart Turn's own code does.
_FINISHED: Final = 0.5
# A continuation is right after speech, so a word like "and" is enough to keep it.
_AUDIO_CONTINUATION_VOICED_FRAMES: Final = 6


def _audio_clip_tune(listen: ListenTune, turn: TurnTune) -> ListenTune:
    """Return the listen limits for a clip the audio judge hears: its short silence ends it."""
    return replace(
        listen, end_silence_frames=min(turn.audio_silence_frames, listen.end_silence_frames)
    )


def _pcm(wav: bytes) -> bytes:
    with wave.open(io.BytesIO(wav), "rb") as clip:
        return clip.readframes(clip.getnframes())


def _wav(pcm: bytes) -> bytes:
    out = io.BytesIO()
    write_mono_wav(out, pcm, SAMPLE_RATE)
    return out.getvalue()


async def _judge_audio(judge: AudioTurnJudge, pcm: bytes, deadline_s: float) -> bool | None:
    """Ask the audio judge whether the turn is over, waiting at most ``deadline_s`` for it.

    Returns
    -------
    bool or None
        Whether the turn is finished, or None when the judge failed or did not answer in
        time. Loading the model the first time is not counted against the deadline.
    """
    try:
        if isinstance(judge, SmartTurn):
            await asyncio.to_thread(judge.load)
        chance = await asyncio.wait_for(asyncio.to_thread(judge.probability, pcm), deadline_s)
    except TimeoutError:
        debug(
            "turn.judge no answer within {:.0f} ms, the ordinary silence ends the turn",
            deadline_s * 1000,
        )
        return None
    except Exception as exc:  # noqa: BLE001 - any failure falls back to the silence
        debug("turn.judge failed ({}), the ordinary silence ends the turn", exc)
        return None
    debug("turn.judge finished={:.2f}", chance)
    return chance > _FINISHED


async def _hear_audio_judged(
    ctx: DuplexContext, wav: bytes, stop: StopFlag, first_tune: ListenTune
) -> Transcript | NoTurn:
    """Hear a turn whose pauses a local audio model judges, then transcribe it once.

    After each short silence the model hears the whole turn so far. Finished, the turn is
    transcribed and answered. Not finished, the mic listens on without calling Fish ASR,
    up to the fallback silence, and a continuation is joined on and the whole turn judged
    again. When the model fails or is late, the turn waits only the ordinary silence. A
    turn held open still ends at the fallback silence or the continuation cap.
    """
    turn = ctx.config.turn
    listen = ctx.config.listen
    judge = ctx.audio_judge or shared_smart_turn(turn.model_path, turn.model_cache)
    more_tune = replace(
        first_tune,
        min_voiced_frames=min(listen.min_voiced_frames, _AUDIO_CONTINUATION_VOICED_FRAMES),
    )
    pcm = _pcm(wav)
    clips = 1
    waited = first_tune.end_silence_frames
    while not stop.is_set():
        finished = await _judge_audio(judge, pcm, turn.audio_deadline_s)
        if finished or clips > turn.max_extensions or ctx.turn_input.muted():
            break
        hold = turn.audio_fallback_frames if finished is False else listen.end_silence_frames
        give_up = max(1, hold - first_tune.end_silence_frames)
        debug("turn.hold clip={} waiting up to {} more frames", clips, give_up)
        try:
            clip = await asyncio.to_thread(
                record_utterance,
                ctx.turn_input.mic,
                stop,
                tune=more_tune,
                give_up_frames=give_up,
                held=ctx.turn_input.typing,
            )
        except PortAudioMissingError as e:
            return mic_failure(e)
        if not clip:
            waited = max(hold, waited)  # the silence ran out: the turn is over
            break
        pcm += _pcm(clip)
        clips += 1
        waited = more_tune.end_silence_frames
    if stop.is_set():
        return NoTurn("stopped")
    heard = await transcribe_clip(
        _wav(pcm), ctx.config, cancel=ctx.turn_input.session.quit_requested, client=ctx.asr_http
    )
    if isinstance(heard, Transcript):
        heard = replace(heard, clips=clips, end_wait_ms=float(waited * FRAME_MS))
    return heard
