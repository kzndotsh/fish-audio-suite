"""User tone as context: heard by Fish ASR, shown to the model for one turn, never spoken."""

from __future__ import annotations

import asyncio
import copy
from collections.abc import AsyncIterator
from dataclasses import replace

import pytest
from session_fakes import (
    ScriptedAsr,
    ScriptedRecordings,
    ScriptedTurns,
    make_config,
    make_ctx,
    quick_config,
    run_session,
    speak_with_fakes,
)
from voice_fakes import install_gate

from fish_audio_suite_kit import (
    normalize_cues,
    scrub_tts,
)
from fish_audio_suite_voice.asr.pipeline import HeardLine, hear_line
from fish_audio_suite_voice.config.tune import TurnTune
from fish_audio_suite_voice.llm.messages import ChatMessage
from fish_audio_suite_voice.session.conversation import Conversation, HistoryView
from fish_audio_suite_voice.tts.speaker import FishSpeaker

VIEW = HistoryView(20)


def _asking() -> Conversation:
    conversation = Conversation("be brief")
    conversation.add_user_line("hello")
    conversation.add_reply("hi", interrupted=False)
    conversation.add_user_line("tell me a joke")
    return conversation


def test_the_heard_line_carries_the_tone_and_the_clean_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ScriptedRecordings(monkeypatch, b"w")
    ctx = make_ctx(asr=ScriptedAsr(monkeypatch, "[laughter] tell me a joke [tired]"))
    ctx = replace(ctx, config=replace(ctx.config, hear_tone=True))
    heard = asyncio.run(hear_line(ctx, ""))
    assert (heard.text, heard.tone) == ("tell me a joke", ("laughter", "tired"))


def test_tone_is_not_asked_for_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    ScriptedRecordings(monkeypatch, b"w")
    ctx = make_ctx(asr=ScriptedAsr(monkeypatch, "[laughter] tell me a joke"))
    heard = asyncio.run(hear_line(ctx, ""))
    assert (heard.text, heard.tone) == ("tell me a joke", ())


def test_tone_from_every_clip_of_a_turn_reaches_the_line(monkeypatch: pytest.MonkeyPatch) -> None:
    asr = ScriptedAsr(
        monkeypatch,
        by_clip={b"c1": "[tired] tell me, and", b"c2": "[laughter] then a joke. [tired]"},
    )
    ScriptedRecordings(monkeypatch, b"c1", b"c2", then=None)
    ctx = make_ctx(asr=asr)
    ctx = replace(ctx, config=replace(ctx.config, hear_tone=True, turn=TurnTune(enabled=True)))
    heard = asyncio.run(hear_line(ctx, ""))
    assert heard.text == "tell me, and then a joke."
    assert heard.tone == ("tired", "laughter")


def test_the_hint_is_on_the_last_user_line_of_one_request_only() -> None:
    conversation = _asking()
    plain = VIEW.messages(conversation)
    out = VIEW.messages(conversation, ("laughter", "tired"))
    assert VIEW.messages(conversation) == plain
    assert out[:-1] == plain[:-1]
    last = out[-1]
    assert last["role"] == "user"
    assert last["content"].startswith("tell me a joke\n\n(")
    assert "laughter, tired" in last["content"]
    assert "never write it as a [cue]" in last["content"]


def test_no_tone_or_no_user_line_means_no_hint() -> None:
    conversation = _asking()
    assert VIEW.messages(conversation, ())[-1]["content"] == "tell me a joke"
    conversation.add_reply("ha", interrupted=False)
    assert VIEW.messages(conversation, ("tired",)) == VIEW.messages(conversation)
    assert VIEW.messages(Conversation("s"), ("tired",)) == [{"role": "system", "content": "s"}]


def test_a_model_that_echoes_the_hint_is_not_heard_saying_it() -> None:
    hint = VIEW.messages(_asking(), ("laughter", "tired"))[-1]["content"].split("\n\n", 1)[1]
    for echoed in (f"Sure. {hint} Here is one.", f"{hint} Sure. Here is one."):
        spoken = normalize_cues(scrub_tts(echoed), official=True)
        assert "laughter" not in spoken
        assert "sounded" not in spoken


@pytest.mark.parametrize("stream", [False, True])
def test_the_model_is_told_the_tone_for_that_turn_and_history_keeps_the_plain_line(
    monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    asked: list[list[ChatMessage]] = []

    async def tokens(messages: list[ChatMessage], **_kwargs: object) -> AsyncIterator[str]:
        asked.append(copy.deepcopy(messages))
        yield "Okay."

    tts = FishSpeaker(api_key="k", voice_id="voice")
    install_gate(monkeypatch)
    speak_with_fakes(monkeypatch, tts, stream=stream)
    source = ScriptedTurns(
        HeardLine("line", text="tell me a joke", tone=("laughter",)),
        HeardLine("line", text="another one"),
    )
    assert run_session(quick_config(stream=stream), tts, tokens, source=source) == 0
    assert "laughter" in asked[0][-1]["content"]
    assert asked[0][-1]["content"].startswith("tell me a joke")
    # The next request has no memory of the note, and nor does the history it is sent.
    assert all("laughter" not in m["content"] for m in asked[1])
    assert "tell me a joke" in [m["content"] for m in asked[1] if m["role"] == "user"]


def test_the_default_config_has_the_tone_off() -> None:
    assert make_config().hear_tone is False
