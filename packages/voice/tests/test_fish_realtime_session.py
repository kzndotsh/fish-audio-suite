"""Fish realtime speech to text on one connection kept open across turns, driven by fake sockets."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

import ormsgpack
import pytest

from fish_audio_suite_voice.asr import fish_realtime
from fish_audio_suite_voice.asr.fish_realtime import (
    FishRealtimeSession,
    realtime_config,
    unsaid_lines,
)
from fish_audio_suite_voice.asr.pipeline import spoken_lines
from fish_audio_suite_voice.asr.turn_stream import (
    BargeJudge,
    ContextLine,
    SttStreamError,
    TurnDropped,
    TurnEnded,
    TurnMessage,
    TurnStarted,
    TurnUpdate,
)
from fish_audio_suite_voice.config.settings import load_config
from fish_audio_suite_voice.config.tune import STT_TERM_CHARS, STT_TERMS_MAX, SttTune
from fish_audio_suite_voice.session.conversation import Conversation
from fish_audio_suite_voice.session.events import EVENTS, Dropped, Event

USER = ContextLine("user", "hi")
BOT = ContextLine("assistant", "hello")


def _pack(kind: str, **fields: Any) -> bytes:
    return ormsgpack.packb({"type": kind, "seq": 1, **fields})


class _LiveSocket:
    """A connection whose frames arrive when the test feeds them."""

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self.closed = False
        self._incoming: asyncio.Queue[bytes | None] = asyncio.Queue()

    def feed(self, kind: str, **fields: Any) -> None:
        self._incoming.put_nowait(_pack(kind, **fields))

    def hang_up(self) -> None:
        self._incoming.put_nowait(None)

    async def send(self, data: bytes) -> None:
        self.sent.append(ormsgpack.unpackb(data))

    def kinds(self) -> list[str]:
        return [message["type"] for message in self.sent]

    def __aiter__(self) -> AsyncIterator[bytes]:
        async def generate() -> AsyncIterator[bytes]:
            while (frame := await self._incoming.get()) is not None:
                yield frame

        return generate()

    async def close(self) -> None:
        self.closed = True
        self._incoming.put_nowait(None)


class _Fish:
    """Hands out a new fake socket for each connection, and keeps them all."""

    def __init__(self) -> None:
        self.sockets: list[_LiveSocket] = []

    async def connect(self, url: str, *, key: str) -> _LiveSocket:
        assert (url, key) == ("wss://example/v1/asr/realtime", "secret")
        socket = _LiveSocket()
        self.sockets.append(socket)
        return socket

    @property
    def last(self) -> _LiveSocket:
        return self.sockets[-1]


def _session(
    fish: _Fish,
    context: Callable[[], list[ContextLine]],
    *,
    idle_s: int = 120,
    terms: tuple[str, ...] = (),
    language: str = "",
    clock: Callable[[], float] = lambda: 0.0,
) -> FishRealtimeSession:
    return FishRealtimeSession(
        "wss://example/v1/asr/realtime",
        "secret",
        context=context,
        sample_rate=16000,
        terms=terms,
        idle_s=idle_s,
        language=language,
        connect=fish.connect,
        clock=clock,
    )


async def _settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


async def _committed_turn(
    session: FishRealtimeSession, fish: _Fish, index: int, text: str
) -> list[TurnMessage]:
    """Open a turn, send audio, have Fish commit it, and close it."""
    turn = session.turn()
    await turn.open()
    await turn.send_audio(b"\x01\x00" * 160)
    fish.last.feed("speech_start", turn_index=index)
    fish.last.feed("draft", turn_index=index, text=text[:2])
    fish.last.feed("committed", turn_index=index, text=text, reason="eot")
    heard = [message async for message in turn.messages()]
    await turn.close()
    return heard


def test_a_turn_reuses_the_connection_and_fish_is_told_only_what_it_lacks() -> None:
    fish = _Fish()
    chat: list[ContextLine] = [ContextLine("assistant", "Hi, I'm here.")]

    async def run() -> list[TurnMessage]:
        session = _session(fish, lambda: list(chat), terms=("Bart",))
        heard = await _committed_turn(session, fish, 0, "hi there")
        chat.extend([ContextLine("user", "hi there"), ContextLine("assistant", "Hello!")])
        await _committed_turn(session, fish, 1, "how are you")
        await session.close()
        return heard

    heard = asyncio.run(run())
    assert heard == [TurnStarted(""), TurnUpdate("hi"), TurnEnded("hi there", 1.0, "model")]
    assert len(fish.sockets) == 1  # one connection for both turns
    sent = fish.last.sent
    assert sent[0] == realtime_config(
        sample_rate=16000, history=[ContextLine("assistant", "Hi, I'm here.")], terms=("Bart",)
    )
    # Fish added "hi there" itself when it committed it, so only the reply is new to it.
    assert {"type": "context_add", "items": [{"role": "assistant", "text": "Hello!"}]} in sent
    assert fish.last.kinds()[-1] == "audio_done"
    assert fish.last.closed


def test_a_shared_connection_is_told_the_asr_language() -> None:
    fish = _Fish()

    async def run() -> None:
        session = _session(fish, list, language="de")
        await _committed_turn(session, fish, 0, "hallo")
        await session.close()

    asyncio.run(run())
    assert fish.last.sent[0]["language_hints"] == ["de"]


def test_a_turn_heard_with_a_sound_tag_still_reuses_the_connection() -> None:
    fish = _Fish()
    chat: list[ContextLine] = []

    async def run() -> None:
        session = _session(fish, lambda: list(chat))
        await _committed_turn(session, fish, 0, "[laughs] hi there")
        # The app keeps the words without the tag, which is what Fish is compared against.
        chat.extend([ContextLine("user", "hi there"), ContextLine("assistant", "Hello!")])
        await _committed_turn(session, fish, 1, "how are you")
        await session.close()

    asyncio.run(run())
    assert len(fish.sockets) == 1
    assert {"type": "context_add", "items": [{"role": "assistant", "text": "Hello!"}]} in (
        fish.last.sent
    )


def test_a_turn_fish_did_not_commit_closes_the_connection_and_the_next_opens_a_new_one() -> None:
    fish = _Fish()

    async def run() -> None:
        session = _session(fish, lambda: [USER, BOT])
        turn = session.turn()
        await turn.open()
        fish.last.feed("speech_start", turn_index=0)
        fish.last.feed("draft", turn_index=0, text="wai")
        await _settle()
        await turn.close()  # stopped before Fish committed it, as when a line is typed
        assert fish.sockets[0].closed
        await _committed_turn(session, fish, 0, "wait")
        await session.close()

    asyncio.run(run())
    assert len(fish.sockets) == 2
    assert fish.sockets[1].sent[0]["context"]["history"] == [
        {"role": "user", "text": "hi"},
        {"role": "assistant", "text": "hello"},
    ]


def test_an_edited_conversation_is_told_again_on_a_new_connection() -> None:
    fish = _Fish()
    chat = [USER, BOT]

    async def run() -> None:
        session = _session(fish, lambda: list(chat))
        await _committed_turn(session, fish, 0, "and then")
        chat[1] = ContextLine("assistant", "hello, edited")
        await _committed_turn(session, fish, 0, "again")
        await session.close()

    asyncio.run(run())
    assert len(fish.sockets) == 2
    assert fish.sockets[1].sent[0]["context"]["history"][1]["text"] == "hello, edited"


def test_what_fish_says_about_an_earlier_turn_never_reaches_the_next_one() -> None:
    fish = _Fish()

    chat: list[ContextLine] = []

    async def run() -> list[TurnMessage]:
        session = _session(fish, lambda: list(chat))
        await _committed_turn(session, fish, 0, "first")
        chat.append(ContextLine("user", "first"))  # the chat keeps it, as the app does
        turn = session.turn()
        await turn.open()
        fish.last.feed("draft", turn_index=0, text="late words about the first")
        fish.last.feed("speech_start", turn_index=1)
        fish.last.feed("committed", turn_index=1, text="second", reason="eot")
        heard = [message async for message in turn.messages()]
        await turn.close()
        await session.close()
        return heard

    assert asyncio.run(run()) == [TurnStarted(""), TurnEnded("second", 1.0, "model")]
    assert len(fish.sockets) == 1


def test_a_turn_fish_opened_after_the_last_one_ended_gets_a_new_connection() -> None:
    fish = _Fish()

    async def run() -> None:
        session = _session(fish, list)
        await _committed_turn(session, fish, 0, "first")
        fish.last.feed("speech_start", turn_index=1)  # from audio sent after the commit
        await _settle()
        await _committed_turn(session, fish, 0, "second")
        await session.close()

    asyncio.run(run())
    assert len(fish.sockets) == 2


def test_no_audio_goes_up_once_fish_committed_the_turn() -> None:
    fish = _Fish()

    async def run() -> None:
        session = _session(fish, list)
        turn = session.turn()
        await turn.open()
        fish.last.feed("speech_start", turn_index=0)
        fish.last.feed("committed", turn_index=0, text="done", reason="eot")
        _ = [message async for message in turn.messages()]
        await turn.send_audio(b"\x01\x00" * 160)
        await turn.close()
        await session.close()

    asyncio.run(run())
    assert "audio" not in fish.last.kinds()


def test_ending_a_turn_fish_never_heard_start_drops_it_at_once_and_one_it_heard_is_finalized() -> (
    None
):
    fish = _Fish()

    async def run() -> tuple[list[TurnMessage], list[TurnMessage]]:
        session = _session(fish, list)
        quiet = session.turn()
        await quiet.open()
        await quiet.force_end_turn()
        dropped = [message async for message in quiet.messages()]
        await quiet.close()
        assert "finalize" not in fish.last.kinds()
        spoken = session.turn()
        await spoken.open()
        fish.last.feed("speech_start", turn_index=0)
        await _settle()
        await spoken.force_end_turn()
        fish.last.feed("committed", turn_index=0, text="ok", reason="finalize")
        heard = [message async for message in spoken.messages()]
        await spoken.close()
        await session.close()
        return dropped, heard

    dropped, heard = asyncio.run(run())
    assert dropped == [TurnDropped()]
    assert heard == [TurnStarted(""), TurnEnded("ok", 1.0, "manual")]
    # The turn dropped here closed its connection: Fish may still open a turn for it.
    assert len(fish.sockets) == 2
    assert "finalize" in fish.last.kinds()


def test_fish_closing_the_connection_ends_the_turn_and_the_next_one_reconnects() -> None:
    fish = _Fish()

    async def run() -> list[TurnMessage]:
        session = _session(fish, list)
        turn = session.turn()
        await turn.open()
        fish.last.feed("speech_start", turn_index=0)
        fish.last.hang_up()
        heard = [message async for message in turn.messages()]
        await turn.close()
        await _committed_turn(session, fish, 0, "back")
        await session.close()
        return heard

    assert asyncio.run(run()) == [TurnStarted("")]
    assert len(fish.sockets) == 2


async def _until(ready: Callable[[], bool], timeout_s: float = 10.0) -> None:
    # A fixed sleep is too short on Windows, whose timers tick about every 15 ms. The limit
    # is a tripwire for a hang, generous enough for a loaded parallel run.
    deadline = time.monotonic() + timeout_s
    while not ready():
        assert time.monotonic() < deadline, "timed out waiting"
        await asyncio.sleep(0.005)


def test_an_idle_connection_sends_keepalives_then_closes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fish_realtime, "_KEEPALIVE_S", 0.001)
    fish = _Fish()
    now = [0.0]

    async def run() -> None:
        session = _session(fish, list, idle_s=60, clock=lambda: now[0])
        await _committed_turn(session, fish, 0, "hi")
        now[0] = 30.0
        await _until(lambda: "keepalive" in fish.last.kinds())
        assert not fish.last.closed
        now[0] = 61.0
        await _until(lambda: fish.last.closed)
        await _committed_turn(session, fish, 0, "back")  # the next turn opens a new one
        await session.close()

    asyncio.run(run())
    assert len(fish.sockets) == 2


def test_an_idle_limit_of_zero_closes_the_connection_after_every_turn() -> None:
    fish = _Fish()

    async def run() -> None:
        session = _session(fish, list, idle_s=0)
        await _committed_turn(session, fish, 0, "one")
        assert fish.last.closed
        await _committed_turn(session, fish, 0, "two")
        await session.close()

    asyncio.run(run())
    assert len(fish.sockets) == 2


def test_a_session_near_fishs_three_hour_limit_is_replaced_before_a_turn() -> None:
    fish = _Fish()
    now = [0.0]
    chat: list[ContextLine] = []

    async def turn(index: int, text: str, at: float) -> None:
        now[0] = at
        await _committed_turn(session, fish, index, text)
        chat.append(ContextLine("user", text))

    # Turns come often enough that the idle limit never closes the socket.
    session = _session(fish, lambda: list(chat), idle_s=5000, clock=lambda: now[0])

    async def run() -> None:
        await turn(0, "one", 0.0)
        await turn(1, "two", 3400.0)  # past the old one-hour limit: the socket is kept
        await turn(2, "three", 7000.0)
        await turn(0, "four", 10600.0)  # near three hours: replaced before the turn
        await session.close()

    asyncio.run(run())
    assert len(fish.sockets) == 2


def test_closing_a_session_that_never_opened_does_nothing() -> None:
    fish = _Fish()

    async def run() -> None:
        session = _session(fish, list)
        await session.close()
        await session.close()

    asyncio.run(run())
    assert fish.sockets == []


def test_the_settings_carry_the_last_32_lines_each_cut_to_2000_characters() -> None:
    lines = [ContextLine("user", f"line {n}") for n in range(40)]
    lines.append(ContextLine("assistant", "x" * 2100 + "end"))
    config: dict[str, Any] = realtime_config(sample_rate=16000, history=lines, terms=("Bart",))
    history: list[dict[str, str]] = config["context"]["history"]
    assert len(history) == 32
    assert history[0] == {"role": "user", "text": "line 9"}
    assert len(history[-1]["text"]) == 2000
    assert history[-1]["text"].endswith("end")
    assert config["context"]["terms"] == ["Bart"]


def test_unsaid_lines_skips_what_fish_heard_and_spots_any_change_to_what_it_was_told() -> None:
    assert unsaid_lines([], [USER], [USER, BOT]) == [BOT]  # Fish heard "hi" itself
    assert unsaid_lines([], [], [USER, BOT]) == [USER, BOT]
    assert unsaid_lines([USER, BOT], [], [USER, BOT]) == []
    # A line Fish heard that the chat does not hold: skipped, deleted, or another chat.
    assert unsaid_lines([], [ContextLine("user", "mm-hmm")], [USER, BOT]) is None
    assert unsaid_lines([], [USER], []) is None  # a new chat before the next sync
    assert unsaid_lines([USER, BOT], [], [USER]) is None  # the reply was deleted
    assert unsaid_lines([BOT], [], [ContextLine("assistant", "edited")]) is None
    assert unsaid_lines([USER], [], [ContextLine("user", "edited")]) is None  # a user line too


def test_unsaid_lines_matches_a_held_turn_fish_heard_in_parts() -> None:
    parts = [ContextLine("user", "I mean..."), ContextLine("user", "it works.")]
    joined = ContextLine("user", "I mean... it works.")
    # While the turn is held open the conversation has no new line: nothing to judge yet.
    assert unsaid_lines([USER, BOT], parts[:1], [USER, BOT]) == []
    # Once it is the line, the parts Fish heard make it up.
    assert unsaid_lines([USER, BOT], parts, [USER, BOT, joined, BOT]) == [BOT]
    # Parts out of order, or a skipped "mm-hmm", still mean Fish must be told again.
    assert unsaid_lines([USER, BOT], parts[::-1], [USER, BOT, joined]) is None
    skipped = [ContextLine("user", "mm-hmm")]
    assert unsaid_lines([USER, BOT], skipped, [USER, BOT, ContextLine("user", "next"), BOT]) is None
    assert unsaid_lines([USER], [], []) is None  # a new chat


def test_an_edited_user_line_fish_heard_itself_is_told_again_on_a_new_connection() -> None:
    fish = _Fish()
    chat: list[ContextLine] = []

    async def run() -> None:
        session = _session(fish, lambda: list(chat))
        await _committed_turn(session, fish, 0, "hello there")
        chat.extend([ContextLine("user", "hello there"), BOT])
        await _committed_turn(session, fish, 1, "next")  # told only the reply: one connection
        chat[0] = ContextLine("user", "hello, edited")
        await _committed_turn(session, fish, 0, "again")
        await session.close()

    asyncio.run(run())
    assert len(fish.sockets) == 2
    assert fish.sockets[1].sent[0]["context"]["history"][0]["text"] == "hello, edited"


def test_no_audio_goes_up_once_fish_committed_the_turn_even_before_it_is_read() -> None:
    fish = _Fish()

    async def run() -> None:
        session = _session(fish, list)
        turn = session.turn()
        await turn.open()
        fish.last.feed("speech_start", turn_index=0)
        fish.last.feed("committed", turn_index=0, text="done", reason="eot")
        await _settle()  # the reader has it; the turn has not read it yet
        await turn.send_audio(b"\x01\x00" * 160)
        await turn.close()
        await session.close()

    asyncio.run(run())
    assert "audio" not in fish.last.kinds()


def test_a_judge_whose_connection_closed_lets_the_gate_stop_the_reply() -> None:
    fish = _Fish()

    async def run() -> str | None:
        session = _session(fish, list)
        judge = session.judge()
        await judge.start()
        fish.last.hang_up()
        await _settle()
        verdict = judge.take(1.0)
        await judge.finish()
        await session.close()
        return verdict

    assert asyncio.run(run()) == "turn"


def test_ending_a_reply_never_waits_long_on_a_stuck_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fish_realtime, "_END_REPLY_WAIT_S", 0.05)
    fish = _Fish()

    async def run() -> None:
        session = _session(fish, list)
        judge = session.judge()
        await judge.start()
        stuck = asyncio.Event()

        async def hang(data: bytes) -> None:
            del data
            await stuck.wait()

        judge.hear(b"\x00\x00")
        fish.last.send = hang
        judge.hear(b"\x00\x00")
        await _settle()
        await asyncio.wait_for(judge.finish(), 1.0)  # the pump and the goodbye are both stuck
        assert fish.last.closed
        await session.close()

    asyncio.run(run())


def test_spoken_lines_are_the_visible_turns_without_cues_one_line_each() -> None:
    chat = Conversation("system")
    chat.add_user_line("first")
    chat.add_user_line("second")  # never answered, so it joins the first
    chat.add_reply("[happy] Hello <whisper>there</whisper>!", interrupted=False)
    chat.add_user_line("hide me")
    chat.add_reply("hidden", interrupted=False)
    chat.set_hidden(chat.turns[-1].id, hidden=True)
    lines = spoken_lines(chat)
    assert [(line.role, line.text) for line in lines] == [
        ("user", "first"),
        ("user", "second"),
        ("assistant", "Hello there!"),
    ]


def test_stt_terms_are_read_from_a_comma_list_dropping_any_fish_would_refuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FISH_VOICE_STT_TERMS", f" Bart, ,Lisa,{'x' * (STT_TERM_CHARS + 1)}")
    monkeypatch.setenv("FISH_VOICE_STT_IDLE", "45")
    tune = SttTune.from_env()
    assert tune.terms == ("Bart", "Lisa")
    assert tune.idle_s == 45


@pytest.mark.parametrize(
    "kwargs",
    [
        {"terms": ("x" * (STT_TERM_CHARS + 1),)},
        {"terms": (" ",)},
        {"terms": tuple(f"t{n}" for n in range(STT_TERMS_MAX + 1))},
        {"idle_s": -1},
    ],
)
def test_stt_tune_refuses_terms_or_an_idle_limit_fish_or_from_env_would_not_take(
    kwargs: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="SttTune"):
        SttTune(**kwargs)


def test_a_reply_judge_tells_fish_the_reply_plays_sends_the_mic_and_reads_its_verdict() -> None:
    fish = _Fish()

    async def run() -> tuple[str | None, str | None]:
        session = _session(fish, lambda: [USER])
        judge = session.judge()
        await judge.start()
        frame = b"\x02\x00" * 480
        judge.hear(frame)
        await _settle()
        fish.last.feed("speech_start", turn_index=0, audio_ms=0)
        fish.last.feed("user_backchannel", turn_index=0, audio_ms=300)
        await _settle()
        first = await asyncio.to_thread(judge.take, 1.0)  # the barge-in thread asks
        again = judge.take(1.0)  # taken once
        await judge.finish()
        await session.close()
        return first, again

    seen: list[Event] = []
    stop = EVENTS.subscribe(seen.append)
    try:
        first, again = asyncio.run(run())
    finally:
        stop()
    assert (first, again) == ("backchannel", None)
    # Reported as dropped whether or not the barge-in gate tripped and asked.
    assert [e for e in seen if isinstance(e, Dropped)] == [Dropped("backchannel")]
    kinds = fish.last.kinds()
    assert kinds[:2] == ["config", "agent_speaking"]
    assert fish.last.sent[1] == {"type": "agent_speaking", "speaking": True}
    assert {"type": "audio", "data": b"\x02\x00" * 480} in fish.last.sent
    assert {"type": "agent_speaking", "speaking": False} in fish.last.sent


def test_taking_the_turn_outweighs_an_acknowledgement_and_old_verdicts_do_not_count() -> None:
    fish = _Fish()
    now = [0.0]

    async def run() -> tuple[str | None, str | None]:
        session = _session(fish, list, clock=lambda: now[0])
        judge = session.judge()
        await judge.start()
        fish.last.feed("user_turn_taken", turn_index=0)
        fish.last.feed("user_backchannel", turn_index=0)  # later, but the turn still counts
        await _settle()
        both = judge.take(1.0)
        fish.last.feed("user_turn_taken", turn_index=1)
        await _settle()
        now[0] = 5.0
        stale = judge.take(1.0)
        await judge.finish()
        await session.close()
        return both, stale

    assert asyncio.run(run()) == ("turn", None)


def test_a_reply_judge_gives_fishs_latest_recent_draft_of_speech_over_the_reply() -> None:
    fish = _Fish()
    now = [0.0]

    async def run() -> tuple[str, str, str]:
        session = _session(fish, list, clock=lambda: now[0])
        judge = session.judge()
        before = judge.words(1.0)
        await judge.start()
        fish.last.feed("draft", turn_index=1, text="Wait")
        fish.last.feed("draft", turn_index=1, text="Wait, stop")
        await _settle()
        latest = judge.words(1.0)
        now[0] = 5.0
        stale = judge.words(1.0)
        await judge.finish()
        await session.close()
        return before, latest, stale

    assert asyncio.run(run()) == ("", "Wait, stop", "")


def test_a_judge_that_cannot_reach_fish_leaves_the_gate_to_stop_the_reply() -> None:
    async def refuse(url: str, *, key: str) -> _LiveSocket:
        del url, key
        raise SttStreamError("Fish realtime speech to text refused the connection (HTTP 503)")

    async def run() -> str | None:
        session = FishRealtimeSession(
            "wss://x", "k", context=list, sample_rate=16000, connect=refuse
        )
        judge = session.judge()
        await judge.start()
        judge.hear(b"\x00\x00")  # dropped: nothing to send it on
        verdict = judge.take(1.0)
        await judge.finish()
        await session.close()
        return verdict

    assert asyncio.run(run()) == "turn"


def test_fish_messages_about_speech_over_a_reply_are_ignored_outside_one() -> None:
    fish = _Fish()

    async def run() -> str | None:
        session = _session(fish, list)
        await _committed_turn(session, fish, 0, "hi")
        fish.last.feed("user_turn_taken", turn_index=1)  # no reply playing
        await _settle()
        verdict = session.take_verdict(10.0)
        await session.close()
        return verdict

    assert asyncio.run(run()) is None


def test_the_fish_judge_needs_fish_realtime_and_otherwise_falls_back_to_local(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FISH_VOICE_BARGE_JUDGE", "fish")
    monkeypatch.setenv("FISH_VOICE_STT", "fish")
    assert load_config().barge.judge == "local"
    monkeypatch.setenv("FISH_VOICE_STT", "fish-realtime")
    assert load_config().barge.judge == "fish"


def test_a_failure_sending_the_mic_leaves_the_gate_to_decide_and_ends_the_reply_quietly() -> None:
    fish = _Fish()

    async def run() -> str | None:
        session = _session(fish, list)
        judge = session.judge()
        await judge.start()

        async def broken(data: bytes) -> None:
            del data
            raise RuntimeError("socket in a state nobody expected")

        fish.last.send = broken
        judge.hear(b"\x00\x00")
        await _settle()
        verdict = judge.take(1.0)
        await judge.finish()  # the socket still fails telling Fish the reply ended: no raise
        assert fish.last.closed
        await session.close()
        return verdict

    assert asyncio.run(run()) == "turn"


def test_a_new_chat_before_the_first_sync_gets_a_new_connection() -> None:
    fish = _Fish()

    async def run() -> None:
        session = _session(fish, list)  # the chat never keeps "old": a new one began
        await _committed_turn(session, fish, 0, "old")
        await _committed_turn(session, fish, 0, "new chat")
        await session.close()

    asyncio.run(run())
    assert len(fish.sockets) == 2


async def _judge_after(fish: _Fish, seconds: float) -> tuple[FishRealtimeSession, BargeJudge]:
    """A judge that has heard and sent ``seconds`` of the reply's mic."""
    session = _session(fish, list)
    judge = session.judge()
    await judge.start()
    for _ in range(round(seconds / 0.03)):
        judge.hear(b"\x01\x00" * 480)  # 30 ms
    await _settle()
    return session, judge


@pytest.mark.parametrize(
    ("earlier_turn_ms", "label"),
    [(100, "well before"), (1000, "inside the 300 ms slack")],
)
def test_an_acknowledgement_of_an_earlier_separate_turn_does_not_count(
    earlier_turn_ms: int, label: str
) -> None:
    del label
    fish = _Fish()

    async def run() -> tuple[str | None, str | None]:
        session, judge = await _judge_after(fish, 1.5)
        # Speech the gate let pass, then the speech that tripped it, at 1.2 s into the audio.
        fish.last.feed("speech_start", turn_index=0, audio_ms=earlier_turn_ms)
        fish.last.feed("speech_start", turn_index=1, audio_ms=1210)
        fish.last.feed("user_backchannel", turn_index=0, audio_ms=1250)  # late, about turn 0
        await _settle()
        earlier = judge.take(0.3)  # the tripping speech began 0.3 s ago
        fish.last.feed("user_backchannel", turn_index=1, audio_ms=1400)  # about this speech
        await _settle()
        this = judge.take(0.3)
        await judge.finish()
        await session.close()
        return earlier, this

    assert asyncio.run(run()) == (None, "backchannel")


def test_an_acknowledgement_that_cannot_be_matched_to_a_turn_does_not_count() -> None:
    fish = _Fish()

    async def run() -> str | None:
        session, judge = await _judge_after(fish, 1.5)
        fish.last.feed("user_backchannel", turn_index=3, audio_ms=1300)  # no speech_start seen
        await _settle()
        verdict = judge.take(0.3)
        await judge.finish()
        await session.close()
        return verdict

    assert asyncio.run(run()) is None  # so the gate stops the reply when its wait runs out


def test_an_earlier_turns_acknowledgement_before_fish_names_the_new_turn_does_not_count() -> None:
    fish = _Fish()

    async def run() -> tuple[str | None, str | None]:
        session, judge = await _judge_after(fish, 1.5)
        # The tripping speech began at 1.2 s; Fish has not yet said it started a turn.
        fish.last.feed("speech_start", turn_index=0, audio_ms=1000)
        fish.last.feed("user_backchannel", turn_index=0, audio_ms=1100)
        await _settle()
        before = judge.take(0.3)
        fish.last.feed("speech_start", turn_index=1, audio_ms=1190)
        fish.last.feed("user_backchannel", turn_index=1, audio_ms=1400)
        await _settle()
        after = judge.take(0.3)
        await judge.finish()
        await session.close()
        return before, after

    assert asyncio.run(run()) == (None, "backchannel")


def test_a_turn_fish_ended_before_the_speech_being_judged_is_not_that_speech() -> None:
    fish = _Fish()

    async def run() -> str | None:
        session, judge = await _judge_after(fish, 1.5)
        fish.last.feed("speech_start", turn_index=0, audio_ms=1100)  # inside the window...
        fish.last.feed("user_backchannel", turn_index=0, audio_ms=1120)
        fish.last.feed(  # ...but over before the tripping speech began at 1.2 s
            "committed", turn_index=0, text="", user_turn=False, audio_end_ms=1150
        )
        await _settle()
        verdict = judge.take(0.3)
        await judge.finish()
        await session.close()
        return verdict

    assert asyncio.run(run()) is None


def test_a_turn_fish_splits_at_its_length_limit_is_one_turn_and_keeps_its_audio() -> None:
    # Fish commits a long turn at about 52 s and opens the next for the rest. Ending the turn
    # there answered the speaker mid-sentence.
    fish = _Fish()
    chat: list[ContextLine] = []

    async def run() -> list[TurnMessage]:
        session = _session(fish, lambda: list(chat))
        turn = session.turn()
        await turn.open()
        fish.last.feed("speech_start", turn_index=0)
        fish.last.feed("draft", turn_index=0, text="first part")
        fish.last.feed("committed", turn_index=0, text="first part", reason="max_turn_duration")
        fish.last.feed("speech_start", turn_index=1)
        await _settle()
        await turn.send_audio(b"\x01\x00" * 160)  # still the open turn's
        fish.last.feed("draft", turn_index=1, text="and")
        fish.last.feed("committed", turn_index=1, text="and the rest", reason="eot")
        heard = [message async for message in turn.messages()]
        await turn.close()
        chat.extend([ContextLine("user", "first part and the rest"), BOT])
        await _committed_turn(session, fish, 2, "next")
        await session.close()
        return heard

    heard = asyncio.run(run())
    assert heard == [
        TurnStarted(""),
        TurnUpdate("first part"),
        TurnUpdate("first part"),
        TurnStarted("first part"),
        TurnUpdate("first part and"),
        TurnEnded("first part and the rest", 1.0, "model"),
    ]
    assert "audio" in fish.sockets[0].kinds()
    # Fish heard both parts itself, so the next turn reuses the connection and adds the reply.
    assert len(fish.sockets) == 1
    assert {"type": "context_add", "items": [{"role": "assistant", "text": "hello"}]} in (
        fish.last.sent
    )


def test_a_split_turn_ended_before_fish_opens_the_rest_is_the_words_before_the_split() -> None:
    fish = _Fish()

    async def run() -> list[TurnMessage]:
        session = _session(fish, list)
        turn = session.turn()
        await turn.open()
        fish.last.feed("speech_start", turn_index=0)
        fish.last.feed("committed", turn_index=0, text="all of it", reason="max_turn_duration")
        await _settle()
        await turn.force_end_turn()
        heard = [message async for message in turn.messages()]
        await turn.close()
        await _committed_turn(session, fish, 0, "next")
        await session.close()
        return heard

    heard = asyncio.run(run())
    assert heard[-1] == TurnEnded("all of it", 1.0, "manual")
    assert "finalize" not in fish.sockets[0].kinds()
    # Fish could still open the rest, so a late word of it must not reach the next turn.
    assert len(fish.sockets) == 2


def test_a_split_turn_whose_rest_is_not_the_users_ends_with_the_words_before_it() -> None:
    fish = _Fish()

    async def run() -> list[TurnMessage]:
        session = _session(fish, list)
        turn = session.turn()
        await turn.open()
        fish.last.feed("speech_start", turn_index=0)
        fish.last.feed("committed", turn_index=0, text="my words", reason="max_turn_duration")
        fish.last.feed("speech_start", turn_index=1)
        fish.last.feed("committed", turn_index=1, text="mm", user_turn=False, reason="eot")
        heard = [message async for message in turn.messages()]
        await turn.close()
        await session.close()
        return heard

    seen: list[Event] = []
    stop = EVENTS.subscribe(seen.append)
    try:
        heard = asyncio.run(run())
    finally:
        stop()
    assert Dropped("nonuser", len("mm")) in seen
    assert heard == [
        TurnStarted(""),
        TurnUpdate("my words"),
        TurnStarted("my words"),
        TurnEnded("my words", 1.0, "model"),
    ]


def test_words_fish_commits_over_a_reply_are_kept_for_the_next_listen() -> None:
    fish = _Fish()

    async def run() -> tuple[str, str]:
        session = _session(fish, list)
        await _committed_turn(session, fish, 0, "hi")
        await session.begin_reply()
        # Speech over the reply that never tripped barge-in: no turn is open to read it. Its
        # sound tag is not words.
        fish.last.feed("speech_start", turn_index=1)
        fish.last.feed("committed", turn_index=1, text="[laughs] wait, one thing", reason="eot")
        # A late repeat of the turn already answered is not new.
        fish.last.feed("committed", turn_index=0, text="hi", reason="eot")
        # Nor is a turn Fish says was not the user's.
        fish.last.feed("committed", turn_index=2, text="hello", user_turn=False)
        # A "mm-hmm" Fish judged over the reply is reported once, as a backchannel.
        fish.last.feed("user_backchannel", turn_index=3)
        fish.last.feed(
            "committed", turn_index=3, text="mm-hmm", user_turn=False, turn_kind="backchannel"
        )
        await _settle()
        await session.end_reply()
        first, second = session.take_unread(), session.take_unread()
        await session.close()
        return first, second

    seen: list[Event] = []
    stop = EVENTS.subscribe(seen.append)
    try:
        assert asyncio.run(run()) == ("[laughs] wait, one thing", "")
    finally:
        stop()
    assert [event for event in seen if isinstance(event, Dropped)] == [
        Dropped("nonuser", len("hello")),
        Dropped("backchannel"),
    ]


def test_a_commit_fish_says_is_not_the_users_with_no_turn_open_is_reported_dropped() -> None:
    fish = _Fish()

    async def run() -> str:
        session = _session(fish, list)
        await _committed_turn(session, fish, 0, "hi")
        fish.last.feed("speech_start", turn_index=1)
        fish.last.feed("committed", turn_index=1, text="hello", user_turn=False, reason="eot")
        await _settle()
        unread = session.take_unread()
        await session.close()
        return unread

    seen: list[Event] = []
    stop = EVENTS.subscribe(seen.append)
    try:
        assert asyncio.run(run()) == ""
    finally:
        stop()
    assert Dropped("nonuser", len("hello")) in seen
