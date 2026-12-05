"""Call character: a reply made to sound like a person on a VoIP call, not a studio."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fish_audio_suite_voice.tts.audio_chain import AudioChain
from fish_audio_suite_voice.tts.call_character import CallCharacter
from fish_audio_suite_voice.tts.playback import FileSink, MpvSink, SounddeviceSink, StdoutSink
from fish_audio_suite_voice.tts.speaker import FishSpeaker
from fish_audio_suite_voice.tts.tune import TtsTune

RATE = 44100


def _pcm(samples: np.ndarray) -> bytes:
    return np.clip(np.rint(samples), -32768, 32767).astype(np.int16).tobytes()


def _float(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float64)


def _speech_like(seconds: float = 3.0, seed: int = 1) -> np.ndarray:
    """Wideband noise with syllable-like level swings, as a stand-in for a voice."""
    rng = np.random.default_rng(seed)
    syllables = np.repeat(rng.uniform(0.1, 1.0, round(seconds * 10)), RATE // 10)
    return rng.normal(0, 5000, syllables.size) * syllables


def _band_db(samples: np.ndarray, lo: float, hi: float) -> float:
    power = np.abs(np.fft.rfft(samples)) ** 2
    freqs = np.fft.rfftfreq(samples.size, 1 / RATE)
    return 10 * np.log10(power[(freqs >= lo) & (freqs < hi)].sum() + 1e-9)


def test_the_voice_stays_wideband_and_loses_only_its_rumble() -> None:
    seconds = np.arange(RATE * 2) / RATE
    rumble = 4000 * np.sin(2 * np.pi * 40 * seconds)
    voice = np.random.default_rng(2).normal(0, 2000, seconds.size)
    out = _float(CallCharacter(RATE, "medium").process(_pcm(rumble + voice)))
    source = rumble + voice
    # Not a telephone: what is above 4 kHz is kept, within a few dB of the level change.
    kept = (_band_db(out, 4000, 16000) - _band_db(out, 500, 2000)) - (
        _band_db(source, 4000, 16000) - _band_db(source, 500, 2000)
    )
    assert abs(kept) < 3.0
    # The 40 Hz rumble falls well below the voice it came with.
    assert _band_db(out, 35, 45) - _band_db(source, 35, 45) < -6.0


def test_it_levels_the_voice_gently() -> None:
    source = _speech_like()
    out = _float(CallCharacter(RATE, "medium").process(_pcm(source)))

    def spread(samples: np.ndarray) -> float:
        blocks = samples[: samples.size // 4410 * 4410].reshape(-1, 4410)
        levels = 20 * np.log10(np.sqrt(np.mean(blocks**2, axis=1)) + 1e-9)
        return float(np.percentile(levels, 95) - np.percentile(levels, 5))

    assert spread(out) < spread(source) - 1.0  # quieter syllables come up a little
    assert spread(out) > spread(source) / 2  # but it is not squashed flat


def test_the_result_does_not_depend_on_how_the_reply_is_chunked() -> None:
    pcm = _pcm(_speech_like())
    whole = CallCharacter(RATE, "strong").process(pcm)
    pieces = CallCharacter(RATE, "strong")
    chunked = b"".join(pieces.process(pcm[at : at + 3002]) for at in range(0, len(pcm), 3002))
    assert chunked == whole


def test_the_room_dies_away_after_the_voice_without_a_jump() -> None:
    seconds = np.arange(RATE) / RATE
    # A tone that fades to nothing over its last 10 ms, as the edge fade leaves a sentence.
    voice = (
        3000 * np.sin(2 * np.pi * 300 * seconds) * np.clip((RATE - 1 - np.arange(RATE)) / 441, 0, 1)
    )
    start = np.concatenate([np.zeros(441), voice])
    call = CallCharacter(RATE, "strong")
    out = _float(call.process(_pcm(start)))
    assert np.abs(out[:441]).max() < 1  # silence in, silence out
    tail = _float(call.finish())
    assert tail.size > 0  # the small room sounds on after the voice
    joined = np.concatenate([out, tail])
    steps = np.abs(np.diff(joined[out.size - 441 :]))
    # Across the join no step is bigger than the voice's own steps just before it.
    assert steps.max() <= np.abs(np.diff(out[-882:])).max() + 1
    quarter = tail.size // 4
    assert np.abs(tail[-quarter:]).max() < np.abs(tail[:quarter]).max() / 4 + 1


def test_an_odd_byte_is_carried_to_the_next_chunk() -> None:
    pcm = _pcm(_speech_like(1.0))
    whole = CallCharacter(RATE, "medium").process(pcm)
    pieces = CallCharacter(RATE, "medium")
    chunked = b"".join(pieces.process(pcm[at : at + 1001]) for at in range(0, len(pcm), 1001))
    assert chunked == whole


def test_a_loud_start_is_leveled_at_once() -> None:
    loud = np.random.default_rng(4).normal(0, 9000, RATE // 2)
    out = _float(CallCharacter(RATE, "strong").process(_pcm(loud)))
    settled = np.sqrt(np.mean(out[RATE // 4 :] ** 2))
    opening = np.sqrt(np.mean(out[441:882] ** 2))  # 10 to 20 ms in
    assert opening < settled * 1.12  # no tens of milliseconds of make-up gain unchecked


def test_off_leaves_the_audio_chain_unchanged() -> None:
    pcm = _pcm(_speech_like(1.0))

    def run(chain: AudioChain) -> bytes:
        return chain.process(pcm) + chain.finish()

    plain = run(AudioChain(pcm=True, sample_rate=RATE, fade_ms=4.0, loudness_db=None))
    off = run(
        AudioChain(pcm=True, sample_rate=RATE, fade_ms=4.0, loudness_db=None, call_character="off")
    )
    assert off == plain
    on = run(
        AudioChain(
            pcm=True, sample_rate=RATE, fade_ms=4.0, loudness_db=None, call_character="light"
        )
    )
    assert on != plain


def test_a_loudness_target_still_holds_with_it_on() -> None:
    pcm = _pcm(_speech_like(4.0))
    chain = AudioChain(
        pcm=True, sample_rate=RATE, fade_ms=4.0, loudness_db=-18.0, call_character="strong"
    )
    out = _float(chain.process(pcm) + chain.finish())
    level = 20 * np.log10(np.sqrt(np.mean(out[RATE:] ** 2)) / 32767)
    assert level == pytest.approx(-18.0, abs=3.0)


def test_encoded_audio_passes_through_untouched() -> None:
    mp3ish = b"\xff\xfb\x90\x00" * 100
    chain = AudioChain(
        pcm=False, sample_rate=RATE, fade_ms=4.0, loudness_db=None, call_character="strong"
    )
    assert chain.process(mp3ish) == mp3ish


def test_the_setting_is_read_and_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FISH_VOICE_CALL_CHARACTER", raising=False)
    assert TtsTune.from_env().call_character == "auto"
    monkeypatch.setenv("FISH_VOICE_CALL_CHARACTER", "Medium")
    assert TtsTune.from_env().call_character == "medium"
    with pytest.raises(ValueError, match="call_character"):
        TtsTune(call_character="loud")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="amount"):
        CallCharacter(RATE, "off")


def test_the_first_gain_reduction_ramps_instead_of_stepping() -> None:
    seconds = np.arange(RATE // 2) / RATE
    loud = 20000 * np.sin(2 * np.pi * 300 * seconds)  # loud from the very first sample
    out = _float(CallCharacter(RATE, "strong").process(_pcm(loud)))
    # A gain step on a 20000-high sine kinks the waveform by thousands; a ramp barely does.
    assert np.abs(np.diff(out[: RATE // 20], n=2)).max() < 2000


def test_auto_is_light_on_the_speaker_and_off_everywhere_else() -> None:
    def amount(tune: TtsTune, sink: object) -> str:
        speaker = FishSpeaker(api_key="k", voice_id="v", tune=tune)
        return speaker._spec(sink, None).call_character  # type: ignore[arg-type]

    auto = TtsTune()
    assert amount(auto, SounddeviceSink()) == "light"
    for sink in (StdoutSink(), FileSink(Path("x.wav")), MpvSink()):
        assert amount(auto, sink) == "off"
    # A chosen amount applies to every sink.
    assert amount(TtsTune(call_character="medium"), StdoutSink()) == "medium"
    assert amount(TtsTune(call_character="off"), SounddeviceSink()) == "off"
