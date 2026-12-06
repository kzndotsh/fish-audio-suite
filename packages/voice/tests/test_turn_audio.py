"""The audio turn judge on the Fish path, driven with a scripted mic, recogniser and model."""

from __future__ import annotations

import asyncio
import io
import os
import time
import wave
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from session_fakes import WAIT_FOR_STOP, ScriptedAsr, ScriptedRecordings, make_ctx

from fish_audio_suite_voice.asr.outcome import HeardLine
from fish_audio_suite_voice.asr.pipeline import hear_line
from fish_audio_suite_voice.asr.smart_turn import SmartTurn, log_mel
from fish_audio_suite_voice.capture.pcm import SAMPLE_RATE, write_mono_wav
from fish_audio_suite_voice.config.tune import TurnTune
from fish_audio_suite_voice.session.state import DuplexContext


def _wav(pcm: bytes) -> bytes:
    out = io.BytesIO()
    write_mono_wav(out, pcm, SAMPLE_RATE)
    return out.getvalue()


def _pcm(wav: bytes) -> bytes:
    with wave.open(io.BytesIO(wav), "rb") as clip:
        return clip.readframes(clip.getnframes())


CLIP1 = b"\x01\x00" * 800
CLIP2 = b"\x02\x00" * 800


class _Model:
    """A scripted audio judge: each answer is a chance, an exception, or a delay then a chance."""

    def __init__(self, *answers: float | BaseException | tuple[float, float]) -> None:
        self._answers = list(answers)
        self.heard: list[bytes] = []

    def probability(self, pcm: bytes) -> float:
        self.heard.append(pcm)
        answer = self._answers.pop(0) if len(self._answers) > 1 else self._answers[0]
        if isinstance(answer, BaseException):
            raise answer
        if isinstance(answer, tuple):
            time.sleep(answer[0])
            return answer[1]
        return answer


def _ctx(asr: ScriptedAsr, model: _Model, **turn: Any) -> DuplexContext:
    ctx = make_ctx(asr=asr)
    tune = TurnTune(judge="audio", audio_deadline_s=0.1, **turn)
    return replace(ctx, config=replace(ctx.config, turn=tune), audio_judge=model)


def _hear(ctx: DuplexContext) -> HeardLine:
    return asyncio.run(asyncio.wait_for(hear_line(ctx, "", stop=None), 5))


def test_done_at_the_short_silence_transcribes_the_turn_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mic = ScriptedRecordings(monkeypatch, _wav(CLIP1), then=WAIT_FOR_STOP)
    asr = ScriptedAsr(monkeypatch, "What time is it?")
    model = _Model(0.9)
    heard = _hear(_ctx(asr, model))
    assert (heard.kind, heard.text) == ("line", "What time is it?")
    assert len(asr.clips) == 1
    assert model.heard == [CLIP1]
    assert len(mic.calls) == 1  # nothing is left listening
    assert mic.calls[0]["tune"].end_silence_frames == 8
    assert heard.end_wait_ms == 8 * 30


def test_not_done_listens_on_without_asr_and_judges_the_whole_turn_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mic = ScriptedRecordings(monkeypatch, _wav(CLIP1), _wav(CLIP2), then=WAIT_FOR_STOP)
    asr = ScriptedAsr(monkeypatch, "I was going to ask, but never mind.")
    model = _Model(0.1, 0.9)
    heard = _hear(_ctx(asr, model))
    assert heard.text == "I was going to ask, but never mind."
    # The model heard the first clip, then the whole turn, and Fish ASR heard it once.
    assert model.heard == [CLIP1, CLIP1 + CLIP2]
    assert len(asr.clips) == 1
    assert _pcm(asr.clips[0]) == CLIP1 + CLIP2
    # The continuation waits up to the fallback silence less the short one already spent.
    assert mic.calls[1]["give_up_frames"] == 100 - 8


@pytest.mark.parametrize("answer", [RuntimeError("no model"), (0.5, 0.9)], ids=["error", "timeout"])
def test_an_error_or_a_late_answer_falls_back_to_the_ordinary_silence_and_logs_once(
    monkeypatch: pytest.MonkeyPatch, answer: BaseException | tuple[float, float]
) -> None:
    lines: list[str] = []

    def log(fmt: str, *args: object) -> None:
        lines.append(fmt.format(*args))

    monkeypatch.setattr("fish_audio_suite_voice.asr.pipeline.debug", log)
    mic = ScriptedRecordings(monkeypatch, _wav(CLIP1), None)
    asr = ScriptedAsr(monkeypatch, "Hello there.")
    heard = _hear(_ctx(asr, _Model(answer)))
    assert heard.text == "Hello there."
    # Only the ordinary silence is waited out, not the long fallback.
    assert mic.calls[1]["give_up_frames"] == 40 - 8
    assert heard.end_wait_ms == 40 * 30
    assert len([line for line in lines if line.startswith("turn.judge")]) == 1


def test_a_turn_held_open_ends_at_the_fallback_silence(monkeypatch: pytest.MonkeyPatch) -> None:
    ScriptedRecordings(monkeypatch, _wav(CLIP1), None)
    asr = ScriptedAsr(monkeypatch, "Well, um")
    heard = _hear(_ctx(asr, _Model(0.1)))
    assert heard.text == "Well, um"
    assert heard.end_wait_ms == 100 * 30


def test_a_turn_held_open_ends_at_the_continuation_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    mic = ScriptedRecordings(monkeypatch, _wav(CLIP1), _wav(CLIP2), _wav(CLIP1), then=WAIT_FOR_STOP)
    asr = ScriptedAsr(monkeypatch, "and then and then")
    model = _Model(0.1)
    heard = _hear(_ctx(asr, model, max_extensions=2))
    assert heard.text == "and then and then"
    assert len(mic.calls) == 3  # the first clip and two continuations, no more
    assert model.heard[-1] == CLIP1 + CLIP2 + CLIP1
    assert len(asr.clips) == 1


def test_the_features_are_the_models_shape_and_hear_only_the_last_8_seconds() -> None:
    rng = np.random.default_rng(0)
    speech = rng.normal(0, 3000, SAMPLE_RATE * 3).astype(np.int16).tobytes()
    features = log_mel(speech)
    assert features.shape == (1, 80, 800)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()
    # Audio before the last 8 s does not change what the model hears.
    earlier = rng.normal(0, 3000, SAMPLE_RATE * 9).astype(np.int16).tobytes()
    tail = rng.normal(0, 3000, SAMPLE_RATE * 8).astype(np.int16).tobytes()
    assert np.array_equal(log_mel(earlier + tail), log_mel(tail))


def test_the_settings_are_read_and_the_old_switch_still_means_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("FISH_VOICE_TURN_JUDGE", "FISH_VOICE_TURN_CHECK"):
        monkeypatch.delenv(name, raising=False)
    assert TurnTune.from_env().judge == "silence"
    monkeypatch.setenv("FISH_VOICE_TURN_CHECK", "1")
    assert TurnTune.from_env().judge == "words"
    monkeypatch.setenv("FISH_VOICE_TURN_JUDGE", "Audio")
    assert TurnTune.from_env().judge == "audio"
    monkeypatch.setenv("FISH_VOICE_TURN_AUDIO_DEADLINE", "0.3")
    assert TurnTune.from_env().audio_deadline_s == 0.3
    with pytest.raises(ValueError, match="judge"):
        TurnTune(judge="model")  # type: ignore[arg-type]


_REAL = os.environ.get("FISH_VOICE_TEST_SMART_TURN", "")


@pytest.mark.skipif(not _REAL, reason="set FISH_VOICE_TEST_SMART_TURN to the model path")
def test_the_real_model_answers_with_a_chance() -> None:
    pytest.importorskip("onnxruntime")
    model = SmartTurn(Path(_REAL))
    rng = np.random.default_rng(1)
    speech = rng.normal(0, 2000, SAMPLE_RATE * 2).astype(np.int16).tobytes()
    started = time.perf_counter()
    chance = model.probability(speech)
    took_ms = (time.perf_counter() - started) * 1000
    assert 0.0 <= chance <= 1.0
    print(f"smart turn: {chance:.3f} in {took_ms:.0f} ms")  # noqa: T201 - a measurement


def test_a_fetched_model_that_fails_its_checksum_is_not_kept(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fetch(_url: str, target: Path) -> None:
        target.write_bytes(b"not the model")

    monkeypatch.setattr("urllib.request.urlretrieve", fetch)
    with pytest.raises(RuntimeError, match="checksum"):
        SmartTurn(cache=tmp_path).load()
    assert list(tmp_path.iterdir()) == []
