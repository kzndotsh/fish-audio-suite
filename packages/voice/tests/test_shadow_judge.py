"""The shadow end-of-turn trial: judges asked at each pause, answers only logged."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Callable
from typing import Any

import httpx
import numpy as np
import pytest

from fish_audio_suite_voice.asr import shadow_judge
from fish_audio_suite_voice.asr.shadow_judge import (
    DONE_QUESTION,
    ShadowJudges,
    decision_probability,
    open_shadow_judges,
)
from fish_audio_suite_voice.capture.pcm import FRAME_SAMPLES, SAMPLE_RATE
from fish_audio_suite_voice.config.tune import DEFAULT_SHADOW_PAUSE_MS, ShadowJudgeName, ShadowTune


@pytest.mark.parametrize(
    "body",
    [
        {"answers": {"done": {"noul": 1.2}}},
        {"answers": {"done": {"noul": True}}},
        {"answers": {"other": {"noul": 0.5}}},
        {"result": None},
        [],
    ],
)
def test_an_answer_without_a_usable_probability_is_refused(body: object) -> None:
    with pytest.raises(ValueError, match="no probability"):
        decision_probability(body)


def test_the_judges_setting_keeps_known_names_once_and_drops_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FISH_VOICE_SHADOW_JUDGES", " Jev, words, nope, jev ,D1.2")
    monkeypatch.delenv("FISH_VOICE_SHADOW_PAUSE_MS", raising=False)
    tune = ShadowTune.from_env()
    assert tune.judges == ("jev", "words", "d1.2")
    assert tune.pause_ms == DEFAULT_SHADOW_PAUSE_MS


def test_a_tune_built_in_code_is_held_to_the_same_limits() -> None:
    with pytest.raises(ValueError, match="pause_ms"):
        ShadowTune(pause_ms=50)
    with pytest.raises(ValueError, match="judges"):
        ShadowTune(judges=("oracle",))  # type: ignore[arg-type]


def test_the_trial_is_off_without_judges_off_the_streaming_path_and_skips_a_judge_with_no_key() -> (
    None
):
    assert open_shadow_judges(ShadowTune(), "fish-realtime") is None
    assert open_shadow_judges(ShadowTune(judges=("words",)), "fish") is None
    assert open_shadow_judges(ShadowTune(judges=("jev",)), "fish-realtime") is None

    async def names() -> list[str]:
        tune = ShadowTune(judges=("words", "local", "clef"))
        judges = open_shadow_judges(tune, "fish-realtime")
        assert judges is not None
        await judges.aclose()
        return [judge.name for judge in judges.judges]

    assert asyncio.run(names()) == ["words", "local"]  # clef needs the OpenRouter key


_DECISIONS = "https://openrouter.ai/api/v1/decisions"


@pytest.mark.parametrize(
    ("name", "tune", "url", "model", "key"),
    [
        (
            "jev",
            ShadowTune(judges=("jev",), openrouter_key="or-key"),
            _DECISIONS,
            "typesafe/jev-1.14",
            "or-key",
        ),
        (
            "clef",
            ShadowTune(judges=("clef",), openrouter_key="or-key"),
            _DECISIONS,
            "cloudflare/clef-2",
            "or-key",
        ),
        (
            "d1.2",
            ShadowTune(judges=("d1.2",), openrouter_key="or-key"),
            _DECISIONS,
            "liquid/d1.2",
            "or-key",
        ),
        (
            "d1-ultra",
            ShadowTune(judges=("d1-ultra",), openrouter_key="or-key"),
            _DECISIONS,
            "liquid/d1.3-ultra",
            "or-key",
        ),
        (
            "pplx-full",
            ShadowTune(judges=("pplx-full",), openrouter_key="or-key"),
            _DECISIONS,
            "perplexity/pplx-decider-v1.3:free",
            "or-key",
        ),
        (
            "pplx",
            ShadowTune(judges=("pplx",), openrouter_key="or-key"),
            _DECISIONS,
            "perplexity/pplx-decider-flash-v1.3:free",
            "or-key",
        ),
        (
            "local",
            ShadowTune(judges=("local",), local_url="http://box:11434/", local_model="d1-omni"),
            "http://box:11434/v1/systemone",
            "d1-omni",
            None,
        ),
    ],
)
def test_a_hosted_judge_asks_the_done_question_with_the_words_and_the_last_reply(
    name: ShadowJudgeName, tune: ShadowTune, url: str, model: str, key: str | None
) -> None:
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body: dict[str, Any] = {"answers": {"done": {"type": "noul", "noul": 0.9}}}
        return httpx.Response(200, json=body)

    client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    judge = shadow_judge._judge(name, tune, client)  # pyright: ignore[reportPrivateUsage]
    assert judge is not None

    async def ask() -> float:
        try:
            return await judge("Want the long version?", "yes please")
        finally:
            await client.aclose()

    assert asyncio.run(ask()) == 0.9
    (request,) = seen
    assert str(request.url) == url
    assert request.headers.get("authorization") == (None if key is None else f"Bearer {key}")
    sent = json.loads(request.content)
    assert sent["model"] == model
    assert sent["state"] == {
        "assistant_last_said": "Want the long version?",
        "user_words_so_far": "yes please",
    }
    assert sent["questions"] == {"done": DONE_QUESTION}


def _recorder(lines: list[str]) -> Callable[..., None]:
    def record(text: str, *args: object) -> None:
        lines.append(text.format(*args))

    return record


class _Said:
    words = ""
    voice = 0.0


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_each_pause_is_judged_once_and_scored_when_the_turn_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines: list[str] = []
    monkeypatch.setattr(shadow_judge, "debug", _recorder(lines))
    monkeypatch.setattr(shadow_judge, "_POLL_S", 0.001)
    clock = _Clock()
    asked: list[tuple[str, str]] = []

    class Judge:
        name = "fake"

        async def __call__(self, reply: str, words: str, /) -> float:
            asked.append((reply, words))
            return 0.25 if words.endswith("and") else 0.75

    judges = ShadowJudges([Judge()], pause_ms=250, clock=clock)
    state = _Said()

    async def run() -> None:
        turn = judges.turn("Hello.")
        watch = asyncio.create_task(turn.watch(lambda: state.words, lambda: state.voice))

        async def step(words: str, voice: float, now: float) -> None:
            state.words, state.voice = words, voice
            clock.now = now
            await asyncio.sleep(0.02)

        await step("I went out and", 100.0, 100.1)  # quiet 0.1 s: not a pause yet
        await step("I went out and", 100.0, 100.3)  # a pause
        await step("I went out and", 100.0, 100.6)  # the same pause, not asked again
        await step("I went out and then came home", 101.0, 101.3)  # a second pause
        watch.cancel()
        await asyncio.gather(watch, return_exceptions=True)
        clock.now = 101.9
        turn.finish("fish", 101.0)
        await judges.aclose()

    asyncio.run(run())
    assert asked == [("Hello.", "I went out and"), ("Hello.", "I went out and then came home")]
    judged = [line for line in lines if line.startswith("shadow.judge")]
    assert len(judged) == 2
    assert "p_done=0.250" in judged[0]
    assert "silence_ms=300" in judged[0]
    scored = [line for line in lines if line.startswith("shadow.pause")]
    assert [("done=False" in s, "done=True" in s) for s in scored] == [(True, False), (False, True)]
    assert "voice_to_end_ms=900" in scored[1]
    assert "ended_by=fish" in scored[1]


@pytest.mark.parametrize(("ended_by", "scored"), [("local", True), ("", False)])
def test_only_a_turn_ended_by_fish_or_the_silence_limit_is_scored(
    monkeypatch: pytest.MonkeyPatch, ended_by: str, *, scored: bool
) -> None:
    lines: list[str] = []
    monkeypatch.setattr(shadow_judge, "debug", _recorder(lines))
    turn = ShadowJudges([], pause_ms=250, clock=lambda: 2.0).turn("")
    turn.pauses.append(shadow_judge._Pause(1, 1.0, "hi"))  # pyright: ignore[reportPrivateUsage]
    turn.finish(ended_by, 1.0)
    if scored:
        assert len(lines) == 1
        assert "done=True" in lines[0]
        assert "ended_by=local" in lines[0]
    else:
        assert lines == []


def test_no_pause_is_judged_while_captured_frames_wait_unread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shadow_judge, "_POLL_S", 0.001)
    asked: list[str] = []

    class Judge:
        name = "fake"

        async def __call__(self, reply: str, words: str, /) -> float:
            asked.append(words)
            return 0.5

    judges = ShadowJudges([Judge()], pause_ms=250, clock=lambda: 101.0)
    behind = [True]

    async def run() -> None:
        turn = judges.turn("")
        watch = asyncio.create_task(turn.watch(lambda: "so", lambda: 100.0, lambda: not behind[0]))
        await asyncio.sleep(0.02)
        assert asked == []  # a second of silence, but the frames behind it are unread
        behind[0] = False
        await asyncio.sleep(0.02)
        watch.cancel()
        await asyncio.gather(watch, return_exceptions=True)
        await judges.aclose()

    asyncio.run(run())
    assert asked == ["so"]


def test_a_judge_slower_than_the_limit_is_logged_as_timed_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines: list[str] = []
    monkeypatch.setattr(shadow_judge, "debug", _recorder(lines))
    monkeypatch.setattr(shadow_judge, "_JUDGE_TIMEOUT_S", 0.01)

    class Slow:
        name = "slow"

        async def __call__(self, reply: str, words: str, /) -> float:
            await asyncio.sleep(1)
            return 1.0

    judges = ShadowJudges([Slow()], pause_ms=250)
    turn = judges.turn("")
    pause = shadow_judge._Pause(1, 1.0, "Done.")  # pyright: ignore[reportPrivateUsage]

    async def run() -> None:
        judges.ask(turn._ask(Slow(), pause, 0.25))  # pyright: ignore[reportPrivateUsage]
        await judges.aclose()

    asyncio.run(run())
    assert any("judge=slow error=TimeoutError" in line for line in lines)


def test_a_failed_judge_is_logged_and_the_others_still_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines: list[str] = []
    monkeypatch.setattr(shadow_judge, "debug", _recorder(lines))

    def refuse(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    client = httpx.AsyncClient(transport=httpx.MockTransport(refuse))
    tune = ShadowTune(judges=("words", "jev"), openrouter_key="k")
    hosted = shadow_judge._judge("jev", tune, client)  # pyright: ignore[reportPrivateUsage]
    words = shadow_judge._judge("words", tune, client)  # pyright: ignore[reportPrivateUsage]
    assert hosted is not None
    assert words is not None
    judges = ShadowJudges([words, hosted], pause_ms=250, client=client)
    turn = judges.turn("")
    pause = shadow_judge._Pause(1, 1.0, "That's all.")  # pyright: ignore[reportPrivateUsage]

    async def run() -> None:
        for judge in judges.judges:
            judges.ask(turn._ask(judge, pause, 0.25))  # pyright: ignore[reportPrivateUsage]
        await judges.aclose()

    asyncio.run(run())
    assert any("judge=words p_done=1.000" in line for line in lines)
    assert any("judge=jev error=HTTPStatusError" in line for line in lines)


def test_the_prosody_judge_needs_no_key_and_scores_the_voice_before_each_pause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines: list[str] = []
    monkeypatch.setattr(shadow_judge, "debug", _recorder(lines))
    monkeypatch.setattr(shadow_judge, "_POLL_S", 0.001)

    async def opened() -> ShadowJudges | None:
        judges = open_shadow_judges(ShadowTune(judges=("prosody",)), "fish-realtime")
        if judges is not None:
            await judges.aclose()
        return judges

    only = asyncio.run(opened())
    assert only is not None
    assert only.judges == []
    assert only.baseline is not None

    clock = _Clock()
    judges = ShadowJudges([], pause_ms=250, clock=clock, prosody=True)
    t = np.arange(FRAME_SAMPLES) / SAMPLE_RATE
    state = _Said()

    async def run() -> None:
        turn = judges.turn("")
        watch = asyncio.create_task(turn.watch(lambda: state.words, lambda: state.voice))
        await asyncio.sleep(0.01)
        # Too little of the voice heard yet: logged as warming up, not as an answer.
        turn.hear((8000 * np.sin(2 * np.pi * 200 * t)).astype("<i2").tobytes(), True, 1.0)
        state.words, state.voice, clock.now = "hi", 1.0, 1.3
        await asyncio.sleep(0.02)
        for n in range(150):
            hz, amplitude = (200, 8000) if n < 133 else (150, 2000)
            frame = (amplitude * np.sin(2 * np.pi * hz * t)).astype("<i2").tobytes()
            turn.hear(frame, True, 2.0 + n * 0.03)
        state.words, state.voice, clock.now = "hi there", 2.0 + 149 * 0.03, 7.0
        await asyncio.sleep(0.02)
        watch.cancel()
        await asyncio.gather(watch, return_exceptions=True)

    asyncio.run(run())
    judged = [line for line in lines if line.startswith("shadow.judge")]
    assert "judge=prosody error=WarmingUp" in judged[0]
    assert "judge=prosody p_done=" in judged[1]
    assert "words=2" in judged[1]
    cues = [line for line in lines if line.startswith("shadow.prosody")]
    assert len(cues) == 1
    assert "loud_z=-" in cues[0]  # quieter than the speaker's average


class _AudioModel:
    """A scripted smart-turn model: records what it heard and answers one chance."""

    def __init__(self, answer: float) -> None:
        self.answer = answer
        self.heard: list[bytes] = []

    def probability(self, pcm: bytes) -> float:
        self.heard.append(pcm)
        return self.answer


def test_the_smart_turn_judge_hears_the_turns_last_eight_seconds_at_each_pause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines: list[str] = []
    monkeypatch.setattr(shadow_judge, "debug", _recorder(lines))
    monkeypatch.setattr(shadow_judge, "_POLL_S", 0.001)
    model = _AudioModel(0.97)
    clock = _Clock()
    judges = ShadowJudges([], pause_ms=250, clock=clock, audio_judge=model)
    frame = b"\x01\x00" * FRAME_SAMPLES
    state = _Said()

    async def run() -> None:
        turn = judges.turn("")
        watch = asyncio.create_task(turn.watch(lambda: state.words, lambda: state.voice))
        # 10 s of frames: only the last 8 s are kept.
        for n in range(10 * SAMPLE_RATE // FRAME_SAMPLES):
            turn.hear(frame, True, 1.0 + n * 0.03)
        turn.hear(b"\x02\x00" * FRAME_SAMPLES, False, 11.0)  # the pause itself
        state.words, state.voice, clock.now = "what time is it", 10.97, 11.3
        await asyncio.sleep(0.05)
        watch.cancel()
        await asyncio.gather(watch, return_exceptions=True)
        await judges.aclose()

    asyncio.run(run())
    assert len(model.heard) == 1
    assert len(model.heard[0]) == 8 * SAMPLE_RATE * 2
    assert model.heard[0].endswith(b"\x02\x00" * FRAME_SAMPLES)  # the silence is heard too
    judged = [line for line in lines if line.startswith("shadow.judge")]
    assert len(judged) == 1
    assert "judge=smart-turn p_done=0.970" in judged[0]
    assert "words=4" in judged[0]


def test_the_smart_turn_judge_is_left_out_without_onnxruntime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warned: list[str] = []
    monkeypatch.setattr(shadow_judge, "warn", warned.append)
    monkeypatch.setattr(shadow_judge.importlib.util, "find_spec", lambda _name: None)
    assert open_shadow_judges(ShadowTune(judges=("smart-turn",)), "fish-realtime") is None
    assert "needs onnxruntime" in warned[0]


def test_the_smart_turn_judge_opens_and_loads_its_model_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[threading.Thread] = []

    class Model:
        def load(self) -> None:
            loaded.append(threading.current_thread())

        def probability(self, _pcm: bytes) -> float:
            return 0.5

    model = Model()
    monkeypatch.setattr(shadow_judge.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(shadow_judge, "shared_smart_turn", lambda _path: model)

    async def opened() -> ShadowJudges | None:
        judges = open_shadow_judges(
            ShadowTune(judges=("smart-turn",), smart_turn_model="/m.onnx"), "fish-realtime"
        )
        if judges is not None:
            await judges.aclose()
        return judges

    judges = asyncio.run(opened())
    assert judges is not None
    assert judges.audio_judge is model
    for _ in range(100):
        if loaded:
            break
        time.sleep(0.01)
    assert len(loaded) == 1
    assert loaded[0] is not threading.main_thread()  # the event loop ran on the main thread
