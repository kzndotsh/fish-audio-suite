"""``hear_line`` with a streaming recogniser: each way a streamed turn can end, and the way back."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Any, Literal

import pytest
from session_fakes import FakeBackend, ScriptedAsr, ScriptedRecordings, barge_clip, make_ctx

from fish_audio_suite_voice.asr.fish_realtime import FishRealtimeSession
from fish_audio_suite_voice.asr.outcome import HeardLine
from fish_audio_suite_voice.asr.pipeline import hear_line, open_shared_turns
from fish_audio_suite_voice.asr.result import NoTurn, StreamFallback, Transcript
from fish_audio_suite_voice.config.tune import SttProvider, SttTune
from fish_audio_suite_voice.llm.messages import ChatMessage
from fish_audio_suite_voice.session.events import EVENTS, Event, ExitCode, Heard
from fish_audio_suite_voice.session.state import DuplexContext


def _ctx(asr: ScriptedAsr | None = None, provider: SttProvider = "fish-realtime") -> DuplexContext:
    ctx = make_ctx(asr=asr)
    return replace(
        ctx,
        config=replace(ctx.config, stt=SttTune(provider=provider)),
    )


def _stream_returns(monkeypatch: pytest.MonkeyPatch, outcome: object) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    async def fake(**kwargs: Any) -> object:
        calls.append(kwargs)
        return outcome

    monkeypatch.setattr("fish_audio_suite_voice.asr.pipeline.stream_turn", fake)
    return calls


def _turn(text: str = "what is the weather") -> Transcript:
    return Transcript(text, asr_ms=240.0, started=123.0, trace_id="a" * 32)


def test_a_streamed_turn_becomes_a_line_and_is_announced(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _stream_returns(monkeypatch, _turn())
    seen: list[Event] = []
    stop = EVENTS.subscribe(seen.append)
    try:
        heard = asyncio.run(hear_line(_ctx(), ""))
    finally:
        stop()
    assert heard == HeardLine(
        "line", text="what is the weather", asr_ms=240.0, started=123.0, trace_id="a" * 32
    )
    assert Heard("what is the weather", 240.0) in seen
    # The settings go down; nothing below reads the env.
    assert calls[0]["settings"].stt.provider == "fish-realtime"


def test_the_default_provider_never_streams(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _stream_returns(monkeypatch, _turn())
    ScriptedRecordings(monkeypatch)  # hears nothing
    heard = asyncio.run(hear_line(_ctx(provider="fish"), ""))
    assert heard == HeardLine("noise")  # the batch path ran
    assert calls == []


def test_when_the_recogniser_cannot_be_reached_the_turn_is_heard_the_usual_way_from_the_speech_so_far(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = b"\x05\x00" * 200
    _stream_returns(monkeypatch, StreamFallback(((captured, True),), None))
    recordings = ScriptedRecordings(monkeypatch)
    assert asyncio.run(hear_line(_ctx(), "")) == HeardLine("noise")
    # The batch path carries on from what was already said.
    assert [call["carried"].pcm for call in recordings.calls] == [captured]


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        (NoTurn("fatal"), HeardLine("fatal", code=ExitCode.FATAL)),
        (NoTurn("again"), HeardLine("again")),
        (NoTurn("noise"), HeardLine("noise")),
        (NoTurn("stopped"), HeardLine("noise")),  # a typed line or mute cut it short
    ],
)
def test_each_way_a_streamed_turn_can_fail_maps_to_what_the_loop_does_next(
    monkeypatch: pytest.MonkeyPatch, outcome: NoTurn, expected: HeardLine
) -> None:
    _stream_returns(monkeypatch, outcome)
    assert asyncio.run(hear_line(_ctx(), "")) == expected


def test_quitting_during_a_streamed_turn_says_bye(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = _ctx()
    _stream_returns(monkeypatch, NoTurn("stopped"))
    ctx.turn_input.session.quit_requested.set()
    assert asyncio.run(hear_line(ctx, "")) == HeardLine("bye")
    ctx2 = _ctx()
    _stream_returns(monkeypatch, _turn())
    ctx2.turn_input.session.quit_requested.set()  # quit arrived while the answer was coming back
    assert asyncio.run(hear_line(ctx2, "")) == HeardLine("bye")


def test_a_streamed_transcript_is_judged_like_a_batch_one(monkeypatch: pytest.MonkeyPatch) -> None:
    _stream_returns(monkeypatch, _turn("goodbye"))
    assert asyncio.run(hear_line(_ctx(), "")) == HeardLine("bye")  # a quit word ends the session
    _stream_returns(monkeypatch, _turn("mm-hmm"))
    ctx = _ctx()
    ctx.turn_input.carry.keep(
        barge_clip(b"\x01\x00" * 100), None
    )  # said over the reply: "mm-hmm" is "go on"
    assert asyncio.run(hear_line(ctx, "")) == HeardLine("noise")
    _stream_returns(monkeypatch, _turn("what is the weather"))
    assert asyncio.run(hear_line(_ctx(), "what is the weather")).kind == "noise"  # a stale copy


def test_the_barge_prefix_is_handed_to_the_stream_and_cleared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _stream_returns(monkeypatch, _turn())
    ctx = _ctx()
    clip = barge_clip(b"\x02\x00" * 50, since=42)
    ctx.turn_input.carry.keep(clip, None)
    asyncio.run(hear_line(ctx, ""))
    assert calls[0]["carried"] == clip
    assert ctx.turn_input.carry.clip is None


def _eager_ctx() -> DuplexContext:
    ctx = _ctx()
    ctx = replace(
        ctx, config=replace(ctx.config, stt=replace(ctx.config.stt, eager_eot_threshold=0.5))
    )
    ctx.chat.history.add_user_line("earlier")
    ctx.chat.history.add_reply("reply", interrupted=False)
    return ctx


def test_without_an_eager_threshold_no_reply_is_started_early(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _stream_returns(monkeypatch, _turn())
    ctx = _ctx()
    ctx = replace(
        ctx, config=replace(ctx.config, stt=replace(ctx.config.stt, eager_eot_threshold=0.0))
    )
    asyncio.run(hear_line(ctx, ""))
    assert calls[0]["on_eager"] is None
    assert calls[0]["on_resumed"] is None


def test_an_early_end_of_turn_starts_a_reply_that_the_speaker_resuming_throws_away(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _eager_ctx()
    seen: dict[str, Any] = {}

    async def fake(**kwargs: Any) -> object:
        kwargs["on_eager"]("what is the weather")
        seen["started"] = ctx.chat.speculation
        kwargs["on_resumed"]()
        seen["after_resume"] = ctx.chat.speculation
        kwargs["on_eager"]("what is the weather today")
        return _turn("what is the weather today")

    monkeypatch.setattr("fish_audio_suite_voice.asr.pipeline.stream_turn", fake)
    heard = asyncio.run(hear_line(ctx, ""))
    assert heard.kind == "line"
    assert seen["started"] is not None
    assert seen["after_resume"] is None
    assert ctx.chat.speculation is not None  # the confirmed turn keeps the latest one for the reply
    assert ctx.chat.speculation.text == "what is the weather today"
    assert [m["content"] for m in ctx.chat.messages()] == [
        "be brief",
        "earlier",
        "reply",
    ]  # not touched


def test_a_reply_started_early_is_dropped_when_the_turn_turns_out_to_be_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _eager_ctx()

    async def fake(**kwargs: Any) -> object:
        kwargs["on_eager"]("hmm")
        return NoTurn("noise")

    monkeypatch.setattr("fish_audio_suite_voice.asr.pipeline.stream_turn", fake)
    assert asyncio.run(hear_line(ctx, "")) == HeardLine("noise")
    assert ctx.chat.speculation is None


def _fallback_then_asr(
    monkeypatch: pytest.MonkeyPatch, said: str
) -> tuple[ScriptedRecordings, DuplexContext]:
    fallback = StreamFallback(((b"\x05\x00" * 480, True),), since=77)
    _stream_returns(monkeypatch, fallback)
    recordings = ScriptedRecordings(monkeypatch, b"wav")
    ctx = _ctx(ScriptedAsr(monkeypatch, said))
    return recordings, ctx


def test_speech_handed_back_by_a_failed_stream_is_a_fresh_turn_not_an_interruption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The fallback used to ride on the barge-in prefix, so "yeah" was taken for "go on" and
    # skipped, and the batch listen read on from "now", losing the frames in between.
    recordings, ctx = _fallback_then_asr(monkeypatch, "Yeah.")
    heard = asyncio.run(hear_line(ctx, ""))
    assert (heard.kind, heard.text) == ("line", "Yeah.")
    assert (
        recordings.calls[0]["carried"].since == 77
    )  # the batch listen reads on from just after the speech


def test_speech_handed_back_by_a_failed_stream_can_still_be_a_stale_repeat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _carried, ctx = _fallback_then_asr(monkeypatch, "What is the weather?")
    assert asyncio.run(hear_line(ctx, "what is the weather")) == HeardLine("noise")


def test_a_reply_started_early_never_edits_an_unanswered_line_in_the_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The last user line got no reply, so the new one is merged into it. The early reply's
    # request did that merge in the session's own message, and the confirmed line was
    # merged a second time on top.
    ctx = _eager_ctx()
    ctx.chat.history.add_user_line("are you there")
    asked: list[list[ChatMessage]] = []

    async def tokens(messages: list[ChatMessage], **_kwargs: object) -> AsyncIterator[str]:
        asked.append([message.copy() for message in messages])
        yield "Hi."

    ctx.chat.backend = FakeBackend(tokens)

    async def fake(**kwargs: Any) -> object:
        kwargs["on_eager"]("what is the weather")
        await asyncio.sleep(0.01)
        return _turn("what is the weather")

    monkeypatch.setattr("fish_audio_suite_voice.asr.pipeline.stream_turn", fake)
    heard = asyncio.run(hear_line(ctx, ""))
    assert heard.kind == "line"
    assert ctx.chat.messages()[-1] == {"role": "user", "content": "are you there"}
    assert asked[0][-1]["content"] == "are you there\nwhat is the weather"


def test_fish_realtime_gets_one_connection_for_the_session_and_fish_none() -> None:
    fish = _ctx(provider="fish-realtime")
    fish = replace(fish, config=replace(fish.config, fish_api_key="fk"))
    assert isinstance(open_shared_turns(fish), FishRealtimeSession)
    assert open_shared_turns(_ctx(provider="fish")) is None


def test_a_streamed_turn_borrows_the_sessions_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _stream_returns(monkeypatch, _turn())
    lent: list[object] = []

    class _Shared:
        def turn(self) -> object:
            stream = object()
            lent.append(stream)
            return stream

        def take_unread(self) -> str:
            return ""

        async def close(self) -> None:
            return None

    ctx = replace(_ctx(), stt_turns=_Shared())
    asyncio.run(hear_line(ctx, ""))
    assert calls[0]["make_stream"]("url", "key") is lent[0]
    plain = _stream_returns(monkeypatch, _turn())
    asyncio.run(hear_line(_ctx(), ""))
    assert plain[0]["make_stream"] is None  # no shared connection: one per turn


class _SharedWithUnread:
    """A shared connection that heard words over the reply while no turn was open."""

    def __init__(self, words: str) -> None:
        self.words = words

    def turn(self) -> object:
        return object()

    def take_unread(self) -> str:
        words, self.words = self.words, ""
        return words

    async def close(self) -> None:
        return None


def test_words_heard_over_the_reply_are_the_next_turn_without_listening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _stream_returns(monkeypatch, _turn())
    ctx = replace(_ctx(provider="fish-realtime"), stt_turns=_SharedWithUnread("wait, one thing"))
    heard = asyncio.run(hear_line(ctx, ""))
    assert (heard.kind, heard.text) == ("line", "wait, one thing")
    assert calls == []  # answered at once, with no listen for more
    # Taken once: the listen after it streams as usual.
    assert asyncio.run(hear_line(ctx, "")).text == "what is the weather"


def test_an_acknowledgement_heard_over_the_reply_is_not_a_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stream_returns(monkeypatch, _turn())
    ctx = replace(_ctx(provider="fish-realtime"), stt_turns=_SharedWithUnread("mm-hmm"))
    assert asyncio.run(hear_line(ctx, "")).kind == "noise"


def test_with_a_barge_in_clip_the_same_words_kept_over_the_reply_are_not_said_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _stream_returns(monkeypatch, _turn())
    shared = _SharedWithUnread("What is the weather?")  # Fish's copy of the clip's speech
    ctx = replace(_ctx(provider="fish-realtime"), stt_turns=shared)
    ctx.turn_input.carry.keep(barge_clip(), None)
    heard = asyncio.run(hear_line(ctx, ""))
    assert heard.text == "what is the weather"  # the clip's turn, streamed, once
    assert calls[0]["carried"] is not None
    assert shared.words == ""


class _SharedLateUnread(_SharedWithUnread):
    """Has nothing when the listen begins, and words once it has heard."""

    def __init__(self, words: str) -> None:
        super().__init__("")
        self.late = words
        self.asked = 0

    def take_unread(self) -> str:
        self.asked += 1
        if self.asked == 1:
            return ""
        words, self.late = self.late, ""
        return words


def test_words_kept_before_a_barge_in_go_in_front_of_it(monkeypatch: pytest.MonkeyPatch) -> None:
    _stream_returns(monkeypatch, _turn("what is the weather"))
    ctx = replace(_ctx(provider="fish-realtime"), stt_turns=_SharedWithUnread("one more thing"))
    ctx.turn_input.carry.keep(barge_clip(), None)
    heard = asyncio.run(hear_line(ctx, ""))
    assert heard.text == "one more thing what is the weather"


def test_words_fish_finished_while_the_listen_waited_go_in_front_of_the_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stream_returns(monkeypatch, _turn("what is the weather"))
    ctx = replace(_ctx(provider="fish-realtime"), stt_turns=_SharedLateUnread("hold on"))
    assert asyncio.run(hear_line(ctx, "")).text == "hold on what is the weather"


def test_kept_words_alone_are_the_turn_when_the_listen_hears_only_noise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stream_returns(monkeypatch, NoTurn("noise"))
    ctx = replace(_ctx(provider="fish-realtime"), stt_turns=_SharedLateUnread("hold on"))
    assert asyncio.run(hear_line(ctx, "")).text == "hold on"


def test_a_sound_heard_over_the_reply_is_the_turns_tone_not_its_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stream_returns(monkeypatch, _turn())
    alone = replace(
        _ctx(provider="fish-realtime"), stt_turns=_SharedWithUnread("[laughs] wait, one thing")
    )
    heard = asyncio.run(hear_line(alone, ""))
    assert (heard.text, heard.tone) == ("wait, one thing", ("laughs",))
    _stream_returns(monkeypatch, replace(_turn("what is the weather"), tone=("sighs",)))
    before = replace(
        _ctx(provider="fish-realtime"), stt_turns=_SharedLateUnread("[laughs] hold on")
    )
    heard = asyncio.run(hear_line(before, ""))
    assert (heard.text, heard.tone) == ("hold on what is the weather", ("laughs", "sighs"))
    # A sound alone over the reply is no turn: the listen goes on as usual.
    only = replace(_ctx(provider="fish-realtime"), stt_turns=_SharedWithUnread("[laughs]"))
    assert asyncio.run(hear_line(only, "")).text == "what is the weather"


def _stream_in_turn(monkeypatch: pytest.MonkeyPatch, *outcomes: object) -> list[dict[str, Any]]:
    """Make each listen return the next outcome, and keep what each was asked."""
    calls: list[dict[str, Any]] = []
    left = list(outcomes)

    async def fake(**kwargs: Any) -> object:
        calls.append(kwargs)
        return left.pop(0)

    monkeypatch.setattr("fish_audio_suite_voice.asr.pipeline.stream_turn", fake)
    return calls


def test_a_turn_that_trails_off_waits_for_the_rest_and_joins_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _stream_in_turn(monkeypatch, _turn("I mean..."), _turn("it works so far."))
    heard = asyncio.run(hear_line(_ctx(), ""))
    assert (heard.kind, heard.text) == ("line", "I mean... it works so far.")
    assert calls[0]["give_up_frames"] is None  # a fresh turn waits for speech
    # 1200 ms of 30 ms frames for the rest.
    assert calls[1]["give_up_frames"] == 40


@pytest.mark.parametrize("nothing", ["stopped", "noise"])
def test_a_turn_that_trails_off_is_sent_as_it_was_when_nothing_more_comes(
    monkeypatch: pytest.MonkeyPatch, nothing: Literal["stopped", "noise"]
) -> None:
    # ``stopped`` is the listen giving up with no speech; ``noise`` a sound that was not.
    calls = _stream_in_turn(monkeypatch, _turn("so, um"), NoTurn(nothing))
    heard = asyncio.run(hear_line(_ctx(), ""))
    assert (heard.kind, heard.text) == ("line", "so, um")
    assert len(calls) == 2


def test_a_finished_turn_is_not_held(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _stream_in_turn(monkeypatch, _turn("I mean it works."))
    assert asyncio.run(hear_line(_ctx(), "")).text == "I mean it works."
    assert len(calls) == 1


def test_a_turn_is_held_at_most_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _stream_in_turn(monkeypatch, _turn("I'm..."), _turn("I think..."), _turn("and..."))
    assert asyncio.run(hear_line(_ctx(), "")).text == "I'm... I think... and..."
    assert len(calls) == 3


def test_a_hold_of_zero_sends_trailing_words_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _stream_in_turn(monkeypatch, _turn("I mean..."))
    ctx = _ctx()
    ctx = replace(ctx, config=replace(ctx.config, stt=replace(ctx.config.stt, hold_ms=0)))
    assert asyncio.run(hear_line(ctx, "")).text == "I mean..."
    assert len(calls) == 1


def test_words_heard_over_the_reply_that_trail_off_wait_for_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _stream_in_turn(monkeypatch, _turn("why does it lag?"))
    ctx = replace(_ctx(provider="fish-realtime"), stt_turns=_SharedWithUnread("okay, so then..."))
    heard = asyncio.run(hear_line(ctx, ""))
    assert (heard.kind, heard.text) == ("line", "okay, so then... why does it lag?")
    assert calls[0]["give_up_frames"] == 40


def test_a_reply_started_early_while_holding_is_for_the_whole_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = _eager_ctx()
    seen: dict[str, Any] = {}

    async def fake(**kwargs: Any) -> object:
        if kwargs["give_up_frames"] is None:
            kwargs["on_eager"]("I mean...", ())
            seen["first"] = ctx.chat.speculation
            return _turn("I mean...")
        seen["dropped"] = ctx.chat.speculation is None
        kwargs["on_eager"]("it works.", ())
        return _turn("it works.")

    monkeypatch.setattr("fish_audio_suite_voice.asr.pipeline.stream_turn", fake)
    heard = asyncio.run(hear_line(ctx, ""))
    assert heard.text == "I mean... it works."
    assert seen["first"] is not None
    assert seen["dropped"]  # the reply to "I mean..." was thrown away before listening on
    assert ctx.chat.speculation is not None
    assert ctx.chat.speculation.text == "I mean... it works."


def test_the_rest_of_a_turn_is_heard_the_usual_way_when_the_stream_fails_during_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rest = StreamFallback(((b"\x05\x00" * 480, True),), since=77)
    _stream_in_turn(monkeypatch, _turn("I mean..."), rest)
    recordings = ScriptedRecordings(monkeypatch, b"wav")
    heard = asyncio.run(hear_line(_ctx(ScriptedAsr(monkeypatch, "it works so far.")), ""))
    assert (heard.kind, heard.text) == ("line", "I mean... it works so far.")
    assert recordings.calls[0]["carried"] is rest  # the speech so far is not lost
