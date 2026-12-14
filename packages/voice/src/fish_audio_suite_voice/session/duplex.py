"""The duplex session loop: listen, speech to text, LLM, then TTS, until quit."""

from __future__ import annotations

import asyncio
import threading
import time
import wave
from contextlib import AsyncExitStack
from dataclasses import replace
from pathlib import Path
from typing import assert_never

from fish_audio_suite_voice.asr.outcome import HeardLine
from fish_audio_suite_voice.asr.pipeline import hear_line, open_shared_turns
from fish_audio_suite_voice.asr.shadow_judge import open_shadow_judges
from fish_audio_suite_voice.asr.transcribe import asr_client
from fish_audio_suite_voice.capture.listen import cooldown_report
from fish_audio_suite_voice.capture.mic import SessionMic
from fish_audio_suite_voice.capture.portaudio import PortAudioMissingError
from fish_audio_suite_voice.capture.vad import open_vad
from fish_audio_suite_voice.config.playback_kind import parse_playback
from fish_audio_suite_voice.config.settings import VoiceCliConfig
from fish_audio_suite_voice.llm.client import ChatBackend
from fish_audio_suite_voice.llm.reply import (
    collect_reply,
    drop_speculation,
    speak_reply,
    stream_turn,
)
from fish_audio_suite_voice.llm.transports import ChatUnusableError
from fish_audio_suite_voice.logutil.boot import boot_phase
from fish_audio_suite_voice.logutil.debug import debug, debug_enabled, mark_turn, warn
from fish_audio_suite_voice.logutil.format import set_turn_trace
from fish_audio_suite_voice.logutil.resources import watched_process
from fish_audio_suite_voice.session.cancel import StopFlag, never
from fish_audio_suite_voice.session.chat_store import (
    ChatLoadError,
    SavedChat,
    delete_chat,
    load_chat,
    rename_chat,
)
from fish_audio_suite_voice.session.commands import (
    ChatCommand,
    DeleteChat,
    DeleteTurn,
    EditMessage,
    EditReply,
    NewChat,
    OpenChat,
    RenameChat,
    SetHidden,
    TryAgain,
    Undo,
)
from fish_audio_suite_voice.session.conversation import Conversation
from fish_audio_suite_voice.session.events import EVENTS, Bye, ExitCode, Heard, TurnEnded, notice
from fish_audio_suite_voice.session.inputs import TurnSource
from fish_audio_suite_voice.session.latency import (
    LatencySnapshot,
    session_summary,
    turn_summary,
)
from fish_audio_suite_voice.session.signals import DuplexSession
from fish_audio_suite_voice.session.state import DuplexContext, chat_file, session_context
from fish_audio_suite_voice.tts.playback import open_speaker_line
from fish_audio_suite_voice.tts.played_text import Unheard
from fish_audio_suite_voice.tts.room_tone import level_rms
from fish_audio_suite_voice.tts.speaker import FishSpeaker
from fish_audio_suite_voice.tts.speaker_line import SpeakerLine

__all__ = [
    "duplex_turns",
]


async def _answer_line(ctx: DuplexContext, heard: HeardLine) -> ExitCode | None:
    set_turn_trace(heard.trace_id)  # every line from here on carries it in the JSON log
    cancel = threading.Event()
    llm_cancel = asyncio.Event()
    ctx.turn_input.session.turn.bind(cancel, llm_cancel)
    if ctx.config.stream_tts:
        snapshot, fatal = await stream_turn(ctx, heard, cancel, llm_cancel)
        if fatal is not None:
            return fatal
    else:
        try:
            reply, ttft_ms = await collect_reply(
                ctx.chat,
                llm_cancel=llm_cancel,
                trace_id=heard.trace_id,
                started=time.perf_counter(),
                tone=heard.tone,
            )
        except ChatUnusableError:
            return ExitCode.FATAL
        snapshot = LatencySnapshot(
            asr_ms=heard.asr_ms,
            llm_first_token_ms=ttft_ms,
            trace_id=heard.trace_id,
            end_wait_ms=heard.end_wait_ms,
            speculation_lead_ms=ctx.chat.speculation_lead_ms,
        )
        if ctx.turn_input.session.quit_requested.is_set():
            return ExitCode.OK
        if reply:
            snapshot, fatal = await speak_reply(
                ctx,
                reply,
                cancel,
                snapshot,
                started=heard.started,
                trace_id=heard.trace_id,
            )
            if fatal is not None:
                return fatal
    _end_turn(snapshot)
    return await _settle(ctx)


def _end_turn(snapshot: LatencySnapshot) -> None:
    # Logged here, not by a display, so the log file has it whichever display is on.
    if summary := turn_summary(snapshot):
        debug("turn.summary {}", summary)
    debug("turn.timing {}", snapshot.log_line())
    if metrics := snapshot.metrics_line():
        debug("turn.metrics {}", metrics)
    EVENTS.emit(TurnEnded(snapshot))


def _session_opened(c: VoiceCliConfig, *, aec_loaded: bool) -> None:
    """Mark start-up, and log the settings that decide how fast a turn hands off.

    Each session's log says what it ran with, so sessions under different settings can be
    told apart and compared (``scripts/turn_report.py``). ``aec`` is whether echo
    cancellation actually loaded, which decides the bleed delay barge-in waits out.
    """
    boot_phase("session_open")
    debug(
        "session.settings stt={} eager_threshold={} eager_tts={} eager_play={} aec={}"
        " cooldown={}s bleed_delay={}s aec_bleed_delay={}s barge_judge={} tts_model={}"
        " stream_tts={} output_latency={}",
        c.stt.provider,
        c.stt.eager_eot_threshold,
        c.stt.eager_tts,
        c.stt.eager_play,
        aec_loaded,
        c.barge.cooldown_s,
        c.barge.bleed_delay_s,
        c.barge.aec_bleed_delay_s,
        c.barge.judge,
        c.tts_model,
        c.stream_tts,
        c.output_latency,
    )


async def _settle(ctx: DuplexContext) -> ExitCode | None:
    turn = ctx.turn_input
    quit_requested = turn.session.quit_requested
    turn.session.turn.fire()
    turn.session.turn.clear()
    reply_ended = turn.mic.position
    if quit_requested.is_set() or (
        not turn.carry.barged
        and await asyncio.to_thread(quit_requested.wait, ctx.config.barge.cooldown_s)
    ):
        return ExitCode.OK
    if not turn.carry.barged and debug_enabled():
        _log_cooldown(ctx, reply_ended)
    return None


def _log_cooldown(ctx: DuplexContext, since: int) -> None:
    # The session mic keeps hearing through the cooldown. This reports whether the
    # tail of the reply came near starting a turn, which is what the cooldown guards,
    # to show whether FISH_VOICE_COOLDOWN could be shorter.
    tune = ctx.config.listen
    try:
        vad = open_vad(tune.vad_engine, tune.vad_aggressiveness)
    except Exception:  # noqa: BLE001 - a debug line must never end the session
        return
    debug("listen.cooldown {}", cooldown_report(ctx.turn_input.mic.recent(since), tune, vad))


async def _resume_reply(ctx: DuplexContext, rest: Unheard) -> ExitCode | None:
    """Speak again what a false barge-in cut off."""
    debug("barge.resume {} chars", len(rest.sent))
    cancel = threading.Event()
    ctx.turn_input.session.turn.bind(cancel, asyncio.Event())
    _, fatal = await speak_reply(
        ctx, rest, cancel, LatencySnapshot(), started=time.perf_counter(), trace_id=None
    )
    if fatal is not None:
        return fatal
    return await _settle(ctx)


async def duplex_turns(
    c: VoiceCliConfig,
    tts: FishSpeaker,
    device: str | int | None,
    backend: ChatBackend,
    session: DuplexSession | None = None,
    *,
    source: TurnSource | None = None,
    full_screen: bool = False,
    resumed: SavedChat | None = None,
) -> ExitCode:
    """Run turns until quit: mic, speech to text, LLM, then one TTS turn per reply.

    Parameters
    ----------
    c : VoiceCliConfig
        Env-backed duplex settings.
    tts : FishSpeaker
        Live TTS client. Each reply uses ``speak``.
    device : str or int or None
        Mic and speaker device, or None for the host default.
    backend : ChatBackend
        Open chat backend, usually from ``open_chat_backend``.
    session : DuplexSession or None, optional
        Cancel flags. A new one is created when omitted. Pass your own to wire
        ``request_quit`` to a signal handler.
    source : TurnSource or None, optional
        Where each turn comes from, and the mute switch. The mic when omitted.
    full_screen : bool, optional
        Whether the session runs in the full-screen app, which decides an ``auto``
        ``output_latency`` (see ``config.settings.sink_latency``). False by default.
    resumed : SavedChat or None, optional
        A saved chat to go on with, under the prompt in ``c``. A notice says so when the
        chat was saved with another prompt.

    Returns
    -------
    ExitCode
        ``OK`` on a normal bye. ``FATAL`` on a fatal error: Fish answers 401, 402 or
        403, the streaming recogniser refuses the key, the chat model is unusable, or PortAudio is
        missing.

    Notes
    -----
    It prints nothing: every step is an event on ``EVENTS``, and a display, such as
    ``cli.console_sink.ConsoleSink``, subscribes to show it. One sampled trace id is shared
    by Fish ASR and the TTS websocket for that turn. One mic stream, with the echo
    canceller that cleans it, stays open for the whole session. Barge-in keeps the
    audio that tripped the gate and skips the post-reply cooldown.
    When ``c`` saves chats, the record is written to its file after each turn.
    Changes to the chat that ``source`` passes on (``TurnSource.take_commands``) are
    applied between turns, never during a reply, then saved. A ``ChatShown`` event carries
    the record when the session starts and after each turn and each change.
    ``session.request_quit`` cancels the in-flight reply and ends the loop. A ``Bye``
    event carrying the exit code is sent once however the session ends, with
    ``ExitCode.CRASH`` when the session raises.
    """
    session = session or DuplexSession()
    code = ExitCode.CRASH  # replaced below unless the session raises
    turns: list[LatencySnapshot] = []
    stop_counting = EVENTS.subscribe(
        lambda event: turns.append(event.snapshot) if isinstance(event, TurnEnded) else None
    )
    try:
        code = await _session(
            c,
            tts,
            device,
            backend,
            session=session,
            source=source,
            full_screen=full_screen,
            resumed=resumed,
        )
        return code
    finally:
        stop_counting()
        if summary := session_summary(turns):
            debug("session.summary {}", summary)
        EVENTS.emit(Bye(code))


def _room_tone_line(ctx: DuplexContext) -> SpeakerLine | None:
    """Return the session's speaker line with room tone, when it is on and plays to a speaker.

    Without echo cancellation the bed reaches the mic, so a level that could pass the
    barge-in or listen floor is warned about once.
    """
    c = ctx.config
    kind = parse_playback(c.playback)
    if not c.room_tone.enabled or kind is None or not kind.is_speaker:
        return None
    floor = min(c.barge.min_rms, c.listen.min_speech_rms)
    loudest_db = c.room_tone.level_db + c.room_tone.lift_db
    cancelled = c.aec.enabled and ctx.turn_input.mic.aec.available()
    if not cancelled and level_rms(loudest_db) >= floor:
        warn(
            f"fish-voice: room tone at {loudest_db:g} dBFS can reach the mic's "
            f"speech floor ({floor:.0f}) without echo cancellation; lower "
            "FISH_VOICE_ROOM_TONE_DB or turn FISH_VOICE_AEC on"
        )
    debug(
        "room_tone.on {} at {:g} dBFS, aec={}",
        c.room_tone.file or "generated bed",
        c.room_tone.level_db,
        c.aec.enabled,
    )
    return open_speaker_line(
        c.room_tone,
        sample_rate=c.tts.sample_rate,
        device=ctx.device,
        latency=ctx.sink_latency,
        aec=ctx.turn_input.mic.aec,
    )


def _open_shared_hearing(ctx: DuplexContext, stack: AsyncExitStack) -> DuplexContext:
    """Open what hearing keeps for the session: the recogniser's connection and the shadow judges.

    Each is closed when ``stack`` unwinds.
    """
    if (stt_turns := open_shared_turns(ctx)) is not None:
        stack.push_async_callback(stt_turns.close)
        ctx = replace(ctx, stt_turns=stt_turns)
    config = ctx.config
    if (shadow := open_shadow_judges(config.shadow, config.stt.provider)) is not None:
        stack.push_async_callback(shadow.aclose)
        ctx = replace(ctx, shadow=shadow)
    return ctx


async def _session(
    c: VoiceCliConfig,
    tts: FishSpeaker,
    device: str | int | None,
    backend: ChatBackend,
    *,
    session: DuplexSession,
    source: TurnSource | None,
    full_screen: bool,
    resumed: SavedChat | None,
) -> ExitCode:
    async with AsyncExitStack() as stack:
        await stack.enter_async_context(
            watched_process(c.resource_log_s, hang_s=c.hang_dump_s, asyncio_debug=c.asyncio_debug)
        )
        asr_http = await stack.enter_async_context(asr_client())
        ctx = session_context(
            c,
            session=session,
            open_mic=lambda aec: stack.enter_context(SessionMic(device, aec)),
            backend=backend,
            tts=tts,
            asr_http=asr_http,
            device=device,
            muted=(lambda: source.muted) if source is not None else never,
            typing=(lambda: source.typing) if source is not None else never,
            full_screen=full_screen,
            resumed=resumed,
        )
        _session_opened(c, aec_loaded=ctx.turn_input.mic.aec.available())
        ctx = _open_shared_hearing(ctx, stack)
        try:
            line = _room_tone_line(ctx)
        except (OSError, EOFError, ValueError, wave.Error) as exc:
            file = c.room_tone.file
            warn(f"fish-voice: cannot use FISH_VOICE_ROOM_TONE_FILE={file}: {exc}")
            return ExitCode.FATAL
        if line is not None:
            try:
                stack.enter_context(line)
            except PortAudioMissingError as exc:
                warn(str(exc))
                return ExitCode.FATAL
            ctx = replace(ctx, speaker_line=line)
        if resumed is not None:
            _announce("resumed", resumed, c.prompt)
        turn, chat = ctx.turn_input, ctx.chat
        EVENTS.emit(chat.shown())
        last_user = ""
        while True:
            # The first reply, and the one after a barge-in closed the socket, would
            # otherwise wait for Fish's socket to open. A no-op when one is already open.
            tts.warm()
            commands = source.take_commands() if source is not None else []
            # A change can ask for a line already in the record to be answered again.
            again = await _apply_commands(ctx, commands) if commands else None
            boot_phase("ready")  # the first listen: start-up is over
            heard = again or await _next_turn(ctx, source, last_user)
            if heard.kind == "bye":
                return ExitCode.OK
            if heard.kind == "fatal":
                return heard.code
            if heard.kind == "again":
                continue
            if heard.kind == "noise":
                # The interrupt was not speech, so the cut-off reply goes on.
                rest = turn.carry.take_resume()
                if rest is not None:
                    code = await _resume_reply(ctx, rest)
                    await chat.save()
                    EVENTS.emit(chat.shown())
                    if code is not None:
                        return code
                continue
            turn.carry.take_resume()  # real speech, so the cut reply stays cut
            last_user = heard.text
            if again is None:
                chat.history.add_user_line(heard.text)
            code = await _answer_line(ctx, heard)
            await chat.save()
            EVENTS.emit(chat.shown())
            if code is not None:
                return code


def _announce(verb: str, saved: SavedChat, prompt: str) -> None:
    turns = len(saved.conversation.turns)
    notice(f"[{verb} {saved.file.path.name}: {turns} turn{'' if turns == 1 else 's'}]")
    if saved.conversation.system != prompt:
        notice("[this chat was saved with another system prompt; the current one is used]")


async def _apply_commands(ctx: DuplexContext, commands: list[ChatCommand]) -> HeardLine | None:
    """Apply the user's changes to the chat, between turns, then save and show it.

    Returns the line to answer now, when a change asked for its line to be answered again
    and the record still ends with it, unanswered.
    """
    chat = ctx.chat
    # A reply written ahead, or the unheard rest of a cut one, belongs to the chat as it was.
    drop_speculation(chat)
    ctx.turn_input.carry.take_resume()
    answer = False
    for command in commands:
        if isinstance(command, OpenChat | NewChat):
            await chat.save()  # the changes so far belong to the chat being left
            answer = False  # and so does a line asked to be answered again
        answer = await _apply(ctx, command) or answer
    await chat.save()
    EVENTS.emit(chat.shown())
    line = chat.history.last_user()
    return _answer_again(line) if answer and line else None


def _answer_again(text: str) -> HeardLine:
    """Return a line already in the record as a turn to answer, and say it is being answered."""
    mark_turn()
    EVENTS.emit(Heard(text, 0.0))
    return HeardLine("line", text=text, started=time.perf_counter())


async def _apply(ctx: DuplexContext, command: ChatCommand) -> bool:
    """Apply one change. True when it asks for the record's last line to be answered."""
    chat, prompt = ctx.chat, ctx.config.prompt
    match command:
        case OpenChat(path=path):
            try:
                saved = await asyncio.to_thread(load_chat, path)
            except ChatLoadError as exc:
                notice(f"[cannot open that chat: {exc}]")
                return False
            chat.history = saved.conversation.reopened(prompt)
            chat.file = chat_file(ctx.config, chat.history, saved)
            _announce("opened", saved, prompt)
        case NewChat():
            chat.history = Conversation(prompt)
            chat.file = chat_file(ctx.config, chat.history)
            notice("[new chat]")
        case RenameChat() | DeleteChat():
            await _change_chat_file(ctx, command)
        case Undo():
            if not chat.history.undo():
                notice("[nothing to undo]")
        case EditReply() | EditMessage() | DeleteTurn() | SetHidden() | TryAgain():
            return _edit(chat.history, command)
        case _:
            assert_never(command)
    return False


async def _change_chat_file(ctx: DuplexContext, command: RenameChat | DeleteChat) -> None:
    """Rename or delete a chat: this one in the record, any other in its file."""
    chat = ctx.chat
    is_open = chat.file is not None and _same_file(chat.file.path, command.path)
    try:
        match command:
            case RenameChat(title=title) if is_open:
                chat.history.title = title.strip() or None
            case RenameChat(path=path, title=title):
                await asyncio.to_thread(rename_chat, path, title)
            case DeleteChat(path=path):
                await asyncio.to_thread(delete_chat, path)
                if is_open:
                    chat.history = Conversation(ctx.config.prompt)
                    chat.file = chat_file(ctx.config, chat.history)
    except (ChatLoadError, OSError) as exc:
        notice(f"[cannot change that chat: {exc}]")


def _same_file(a: Path, b: Path) -> bool:
    return a.expanduser().resolve() == b.expanduser().resolve()


type _TurnChange = EditReply | EditMessage | DeleteTurn | SetHidden | TryAgain

# Why a change was refused, by the kind of change. A delete or a hide is never refused.
_REFUSED: dict[type[_TurnChange], str] = {
    EditReply: "[a reply cannot be blank: hide or delete the turn instead]",
    EditMessage: "[a message cannot be blank: delete the turn instead]",
    TryAgain: "[only the newest reply can be tried again]",
}


def _edit(history: Conversation, command: _TurnChange) -> bool:
    try:
        match command:
            case EditReply(turn_id=turn_id, text=text):
                history.edit_reply(turn_id, text)
            case EditMessage(turn_id=turn_id, text=text):
                history.resend(turn_id, text)
                return True
            case DeleteTurn(turn_id=turn_id):
                history.delete_turn(turn_id)
            case SetHidden(turn_id=turn_id, hidden=hidden):
                history.set_hidden(turn_id, hidden=hidden)
            case TryAgain(turn_id=turn_id):
                history.try_again(turn_id)
                return True
    except KeyError:
        notice("[that turn is no longer in the chat]")
    except ValueError:
        notice(_REFUSED[type(command)])
    return False


async def _next_turn(ctx: DuplexContext, source: TurnSource | None, last_user: str) -> HeardLine:
    if source is None:
        return await hear_line(ctx, last_user)

    async def hear(stop: StopFlag, wrap_up: StopFlag) -> HeardLine:
        return await hear_line(ctx, last_user, stop=stop, wrap_up=wrap_up)

    return await source.next_turn(ctx.turn_input, hear)
