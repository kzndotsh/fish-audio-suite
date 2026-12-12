"""A reply written ahead of time for a turn that is probably over: kept, or thrown away."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest
from session_fakes import FakeBackend, make_ctx

from fish_audio_suite_voice.llm.messages import ChatMessage
from fish_audio_suite_voice.llm.reply import collect_reply, start_speculation
from fish_audio_suite_voice.llm.speculate import Speculation
from fish_audio_suite_voice.llm.transports import ChatEmptyReplyError
from fish_audio_suite_voice.session.events import EVENTS, Event, Notice
from fish_audio_suite_voice.session.state import DuplexContext

ASKED: list[ChatMessage] = [{"role": "user", "content": "hello there"}]


def test_transcripts_match_ignoring_case_and_spacing_but_not_words() -> None:
    async def run() -> tuple[bool, bool, bool]:
        spoken = Speculation(FakeBackend(), ASKED, "Hello  there.")
        blank = Speculation(FakeBackend(), ASKED, "")
        try:
            return (
                spoken.matches("hello there.", ()),
                spoken.matches("hello there you", ()),
                blank.matches("", ()),
            )
        finally:
            spoken.cancel()
            blank.cancel()

    assert asyncio.run(run()) == (True, False, False)


async def _read(spec: Speculation, cancel: asyncio.Event | None = None) -> list[str]:
    return [token async for token in spec.replay(cancel or asyncio.Event())]


def test_the_tokens_written_before_and_after_it_is_taken_come_out_in_order() -> None:
    async def run() -> list[str]:
        gate = asyncio.Event()

        async def tokens(*_a: object, **_k: object) -> AsyncIterator[str]:
            yield "one "
            await gate.wait()
            yield "two"

        spec = Speculation(FakeBackend(tokens), ASKED, "hello there")
        await asyncio.sleep(0)
        await asyncio.sleep(0)  # "one " is written while nobody is reading
        asyncio.get_running_loop().call_later(0.01, gate.set)
        return await _read(spec)

    assert asyncio.run(run()) == ["one ", "two"]


def test_throwing_it_away_stops_the_model() -> None:
    async def run() -> bool:
        stopped = asyncio.Event()

        async def tokens(
            _messages: list[ChatMessage], *, cancel: asyncio.Event | None = None, **_k: object
        ) -> AsyncIterator[str]:
            try:
                yield "start "
                assert cancel is not None
                await cancel.wait()
                yield "never"
            finally:
                stopped.set()  # however it ended, the model stopped being asked for more

        spec = Speculation(FakeBackend(tokens), ASKED, "hello there")
        await asyncio.sleep(0.01)
        spec.cancel()
        await asyncio.wait_for(stopped.wait(), 1)
        return True

    assert asyncio.run(run())


def test_an_error_while_it_was_being_written_reaches_the_reader() -> None:
    async def run() -> None:
        async def tokens(*_a: object, **_k: object) -> AsyncIterator[str]:
            yield "partial "
            raise RuntimeError("model fell over")

        await _read(Speculation(FakeBackend(tokens), ASKED, "hello there"))

    with pytest.raises(RuntimeError, match="model fell over"):
        asyncio.run(run())


def test_the_reader_can_stop_waiting_when_the_user_interrupts() -> None:
    async def run() -> list[str]:
        async def tokens(*_a: object, **_k: object) -> AsyncIterator[str]:
            yield "hi "
            await asyncio.sleep(10)
            yield "late"

        spec = Speculation(FakeBackend(tokens), ASKED, "hello there")
        cancel = asyncio.Event()
        asyncio.get_running_loop().call_later(0.05, cancel.set)
        return await asyncio.wait_for(_read(spec, cancel), 2)

    assert asyncio.run(run()) == ["hi "]


def _ctx_with(reply: str, asked: str) -> tuple[DuplexContext, list[str]]:
    calls: list[str] = []

    async def tokens(*_a: object, **_k: object) -> AsyncIterator[str]:
        calls.append("model asked")
        yield reply

    ctx = make_ctx(tokens)
    ctx.chat.history.add_user_line(asked)
    return ctx, calls


def test_a_confirmed_turn_uses_the_reply_that_was_already_being_written() -> None:
    async def run() -> tuple[str, list[str]]:
        ctx, calls = _ctx_with("Hi back.", "hello there")
        ahead = Speculation(ctx.chat.backend, ctx.chat.messages(), "Hello there.")
        ahead.started -= 0.5  # asked for half a second before the turn is confirmed
        ctx.chat.speculation = ahead
        await asyncio.sleep(0.01)
        reply, _ = await collect_reply(
            ctx.chat, llm_cancel=asyncio.Event(), trace_id=None, started=0.0
        )
        assert ctx.chat.speculation is None
        lead = ctx.chat.speculation_lead_ms
        assert lead is not None
        assert lead >= 500
        return reply, calls

    reply, calls = asyncio.run(run())
    assert reply == "Hi back."
    assert calls == ["model asked"]  # once: the one written ahead of time


def test_when_the_words_changed_the_reply_is_asked_for_again() -> None:
    async def run() -> tuple[str, list[str]]:
        ctx, calls = _ctx_with("Fresh reply.", "hello there you")
        ctx.chat.speculation = Speculation(ctx.chat.backend, ctx.chat.messages(), "hello there")
        await asyncio.sleep(0.01)
        reply, _ = await collect_reply(
            ctx.chat, llm_cancel=asyncio.Event(), trace_id=None, started=0.0
        )
        assert ctx.chat.speculation_lead_ms is None  # not used, so no head start
        return reply, calls

    reply, calls = asyncio.run(run())
    assert reply == "Fresh reply."
    assert calls == ["model asked", "model asked"]  # the guess, then the real one


def test_a_reply_written_without_the_tone_the_turn_was_heard_with_is_asked_for_again() -> None:
    async def run() -> list[str]:
        ctx, calls = _ctx_with("Why the sigh?", "hello there")
        ctx.chat.speculation = Speculation(ctx.chat.backend, ctx.chat.messages(), "hello there")
        await asyncio.sleep(0.01)
        await collect_reply(
            ctx.chat, llm_cancel=asyncio.Event(), trace_id=None, started=0.0, tone=("sighs",)
        )
        return calls

    assert asyncio.run(run()) == ["model asked", "model asked"]  # the guess, then with the tone


def test_a_reply_written_after_an_unanswered_line_is_still_used() -> None:
    async def run() -> tuple[str, list[str]]:
        ctx, calls = _ctx_with("Nine in the evening.", "What time is it")
        start_speculation(ctx.chat, "in Tokyo")
        await asyncio.sleep(0.01)
        ctx.chat.history.add_user_line("in Tokyo.")  # the turn is confirmed and joins the line
        assert ctx.chat.history.last_user() == "What time is it\nin Tokyo."
        reply, _ = await collect_reply(
            ctx.chat, llm_cancel=asyncio.Event(), trace_id=None, started=0.0
        )
        return reply, calls

    reply, calls = asyncio.run(run())
    assert reply == "Nine in the evening."
    assert calls == ["model asked"]  # once: the one written ahead of time


def test_cancelling_the_reader_is_not_swallowed_while_it_reaps_its_waiters() -> None:
    async def run() -> None:
        async def tokens(*_a: object, **_k: object) -> AsyncIterator[str]:
            await asyncio.sleep(10)
            yield "late"

        release = asyncio.Event()

        class SlowToDie(asyncio.Queue[Any]):
            async def get(self) -> Any:
                try:
                    return await super().get()
                except asyncio.CancelledError:
                    await release.wait()
                    raise

        spec = Speculation(FakeBackend(tokens), ASKED, "hello there")
        spec._queue = SlowToDie()  # pyright: ignore[reportPrivateUsage]
        cancel = asyncio.Event()
        reader = asyncio.ensure_future(_read(spec, cancel))
        await asyncio.sleep(0.01)
        cancel.set()  # replay now cancels its waiters and reaps them
        await asyncio.sleep(0.01)
        reader.cancel()
        try:
            # A swallowed cancel leaves the reader waiting on the child: fail fast.
            async with asyncio.timeout(2):
                with pytest.raises(asyncio.CancelledError):
                    await reader
        finally:
            release.set()

    asyncio.run(run())


async def _says_nothing(*_a: object, **_k: object) -> AsyncIterator[str]:
    raise ChatEmptyReplyError("[llm said nothing]")
    yield ""  # pragma: no cover - makes this an async generator


def _notices(run: Any) -> list[Event]:
    seen: list[Event] = []
    unsubscribe = EVENTS.subscribe(seen.append)
    try:
        asyncio.run(run())
    finally:
        unsubscribe()
    return [event for event in seen if isinstance(event, Notice)]


def test_an_empty_reply_the_turn_uses_is_shown() -> None:
    async def run() -> None:
        ctx = make_ctx(_says_nothing)
        reply, _ = await collect_reply(
            ctx.chat, llm_cancel=asyncio.Event(), trace_id=None, started=0.0
        )
        assert reply == ""

    assert _notices(run) == [Notice("[llm said nothing]")]


def test_an_empty_early_guess_that_is_thrown_away_shows_nothing() -> None:
    async def run() -> None:
        spec = Speculation(FakeBackend(_says_nothing), ASKED, "hello there")
        await asyncio.sleep(0)
        await asyncio.sleep(0)  # the guess has ended empty
        spec.cancel()

    assert _notices(run) == []
