"""Call character: a reply made to sound like a person on a VoIP call, not a studio."""

from __future__ import annotations

import numpy as np
import pytest

from fish_audio_suite_voice.tts.audio_chain import AudioChain
from fish_audio_suite_voice.tts.call_character import CallCharacter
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


def test_a_reply_starts_and_ends_without_a_click() -> None:
    start = np.concatenate([np.zeros(441), np.random.default_rng(3).normal(0, 3000, RATE)])
    call = CallCharacter(RATE, "strong")
    out = _float(call.process(_pcm(start)))
    assert np.abs(out[:441]).max() < 1  # silence in, silence out
    tail = _float(call.finish())
    assert tail.size > 0  # the small room dies away after the voice
    assert abs(tail[-1]) < np.abs(tail[: tail.size // 4]).max() / 4 + 1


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
    assert TtsTune.from_env().call_character == "off"
    monkeypatch.setenv("FISH_VOICE_CALL_CHARACTER", "Medium")
    assert TtsTune.from_env().call_character == "medium"
    with pytest.raises(ValueError, match="call_character"):
        TtsTune(call_character="loud")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="amount"):
        CallCharacter(RATE, "off")
