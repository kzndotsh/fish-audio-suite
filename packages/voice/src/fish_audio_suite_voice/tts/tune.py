"""The Fish TTS settings a speaker sends with every turn, read once from the environment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal, Self

from fish_audio_suite_kit import (
    TTS_RANGES,
    FishLatency,
    SuiteDefaults,
    clamp_number,
    known_latency,
)
from fish_audio_suite_voice.capture.pcm import wav_rate
from fish_audio_suite_voice.config.env import (
    ChoiceSetting,
    FloatSetting,
    read_flag,
    read_float,
    read_int,
    read_text,
    read_word,
)

__all__ = [
    "CALL_CHARACTERS",
    "DEFAULT_FADE_MS",
    "DEFAULT_LOUDNESS_TARGET_DB",
    "DEFAULT_ROOM_TONE_DB",
    "CallCharacterAmount",
    "CallCharacterSetting",
    "RoomToneTune",
    "TtsTune",
]

_STOCK: Final = SuiteDefaults()
# How much the reply is made to sound like a person on a VoIP call (``tts.call_character``).
CallCharacterAmount = Literal["off", "light", "medium", "strong"]
# ``auto`` is light on the speaker, where a person listens as on a call, and off for a file,
# stdout or mpv, which keep the reply as Fish made it.
CallCharacterSetting = Literal["auto", "off", "light", "medium", "strong"]
CALL_CHARACTERS: Final[tuple[CallCharacterSetting, ...]] = (
    "auto",
    "off",
    "light",
    "medium",
    "strong",
)
_CALL_CHARACTER: Final[ChoiceSetting[CallCharacterSetting]] = ChoiceSetting(
    "FISH_VOICE_CALL_CHARACTER", "auto", CALL_CHARACTERS
)
# A live conversation waits on the first audio, so the voice app does not take the suite's
# `normal`: on `s3-pro`, `normal` sends nothing until the whole first chunk of text is
# audio, which Fish measured at 3 to 5 s for a first chunk of 400 to 600 characters.
DEFAULT_VOICE_LATENCY: Final[FishLatency] = "balanced"
# Fade, in milliseconds, at each edge between a sound and silence, so a sentence does not
# click when it starts or stops. 0 turns it off.
DEFAULT_FADE_MS: Final = 4.0
# The level, in dB below full scale, that a reply is brought to when loudness is normalised.
DEFAULT_LOUDNESS_TARGET_DB: Final = -18.0
# 0 turns the fade off, and a longer one than the most would blur the start and end of
# every word.
_FADE_MIN_MS: Final = 0.0
_FADE_MAX_MS: Final = 50.0
# Quieter than this leaves nothing to hear, and louder leaves no room for a peak.
_LOUDNESS_TARGET_LO_DB: Final = -40.0
_LOUDNESS_TARGET_HI_DB: Final = -6.0
# Read by ``from_env`` and checked by ``TtsTune`` with the same range.
_FADE = FloatSetting("FISH_VOICE_FADE_MS", DEFAULT_FADE_MS, lo=_FADE_MIN_MS, hi=_FADE_MAX_MS)
_LOUDNESS_TARGET = FloatSetting(
    "FISH_VOICE_LOUDNESS_TARGET_DB",
    DEFAULT_LOUDNESS_TARGET_DB,
    lo=_LOUDNESS_TARGET_LO_DB,
    hi=_LOUDNESS_TARGET_HI_DB,
)


@dataclass(frozen=True, slots=True)
class TtsTune:
    """How Fish speaks: the generation settings and what is done to the audio before the sink.

    Attributes
    ----------
    latency : {"normal", "balanced", "low"}
        Fish's latency mode, ``balanced`` by default. ``low`` is faster on ``s3-pro`` only.
    speed : float
        Speaking rate, kept in 0.5 to 2.
    sample_rate : int
        PCM rate Fish is asked for. A rate a WAV header cannot hold becomes the default.
    temperature, top_p : float
        Sampling, each kept in 0 to 1.
    repetition_penalty : float
        Penalty for repeated tokens.
    chunk_length : int
        Characters Fish generates at a time, kept in 100 to 300. A self-hosted server's
        HTTP API allows up to 1000, but this websocket goes through the SDK's model, which
        refuses more than 300 for every base, so 300 is the most either base is sent.
    min_chunk_length : int
        The shortest chunk Fish generates, kept in 0 to 100.
    volume : float
        Loudness change in dB. Fish is sent at most 20 either way.
    partial_chars : int
        How far a streamed reply is cut at a comma when no sentence ends sooner.
    fade_ms : float
        Fade at each edge between a sound and silence, so a sentence does not click when it
        starts or stops. 0 turns it off, and 50 is the most. PCM only.
    loudness_db : float or None
        The level, in dB below full scale, each reply is brought to while it plays, from -40
        to -6, or None to play it as Fish sends it. PCM only.
    call_character : {"auto", "off", "light", "medium", "strong"}
        How much the reply is made to sound like a person on a VoIP call: a small room,
        gentle leveling and no rumble. ``auto``, the default, is light on the speaker and
        off for every other sink. PCM only.

    Raises
    ------
    ValueError
        When ``fade_ms`` or ``loudness_db`` is out of the range ``from_env`` accepts, or
        ``call_character`` is not one of its amounts.

    Notes
    -----
    Speed, temperature, top_p, chunk_length, min_chunk_length and sample_rate are brought
    into range when the value is built, so a speaker built in code is held to the same ranges
    as the environment.
    """

    latency: FishLatency = DEFAULT_VOICE_LATENCY
    speed: float = _STOCK.speed
    sample_rate: int = _STOCK.sample_rate
    temperature: float = _STOCK.temperature
    top_p: float = _STOCK.top_p
    repetition_penalty: float = _STOCK.repetition_penalty
    chunk_length: int = _STOCK.chunk_length
    min_chunk_length: int = _STOCK.min_chunk_length
    volume: float = _STOCK.volume
    partial_chars: int = _STOCK.tts_partial_chars
    fade_ms: float = DEFAULT_FADE_MS
    loudness_db: float | None = None
    call_character: CallCharacterSetting = "auto"

    def __post_init__(self) -> None:
        """Bring the Fish settings into the ranges Fish accepts, and check the audio ones.

        Raises
        ------
        ValueError
            When ``fade_ms`` or ``loudness_db`` is out of the range ``from_env`` accepts, or
        ``call_character`` is not one of its amounts.
        """
        fit = {
            "speed": clamp_number(self.speed, *TTS_RANGES.speed, _STOCK.speed, float),
            "temperature": clamp_number(
                self.temperature, *TTS_RANGES.temperature, _STOCK.temperature, float
            ),
            "top_p": clamp_number(self.top_p, *TTS_RANGES.top_p, _STOCK.top_p, float),
            "chunk_length": clamp_number(
                self.chunk_length, *TTS_RANGES.chunk_length, _STOCK.chunk_length, int
            ),
            "min_chunk_length": clamp_number(
                self.min_chunk_length, *TTS_RANGES.min_chunk_length, _STOCK.min_chunk_length, int
            ),
            "sample_rate": wav_rate(self.sample_rate),
        }
        for name, value in fit.items():
            object.__setattr__(self, name, value)
        _FADE.check("TtsTune.fade_ms", self.fade_ms)
        if self.loudness_db is not None:
            _LOUDNESS_TARGET.check("TtsTune.loudness_db", self.loudness_db)
        _CALL_CHARACTER.check("TtsTune.call_character", self.call_character)

    @classmethod
    def from_env(cls) -> Self:
        """Build from the ``FISH_*`` TTS keys and ``FISH_VOICE_FADE_MS`` and the loudness keys.

        Returns
        -------
        TtsTune
            Unset keys keep the ``SuiteDefaults`` values. Loudness stays off unless
            ``FISH_VOICE_NORMALIZE_LOUDNESS`` is on.
        """
        # The Fish knobs keep the policy they have in the proxy: no warning, a number that
        # does not parse is the default and one out of range is clamped.
        return cls(
            latency=known_latency(
                read_word("FISH_LATENCY", DEFAULT_VOICE_LATENCY), DEFAULT_VOICE_LATENCY
            ),
            speed=_fish_float("FISH_SPEED", _STOCK.speed, TTS_RANGES.speed),
            temperature=_fish_float("FISH_TEMPERATURE", _STOCK.temperature, TTS_RANGES.temperature),
            top_p=_fish_float("FISH_TOP_P", _STOCK.top_p, TTS_RANGES.top_p),
            repetition_penalty=read_float(
                "FISH_REPETITION_PENALTY", _STOCK.repetition_penalty, quiet=True
            ),
            chunk_length=_fish_int(
                "FISH_CHUNK_LENGTH", _STOCK.chunk_length, TTS_RANGES.chunk_length
            ),
            min_chunk_length=_fish_int(
                "FISH_MIN_CHUNK_LENGTH", _STOCK.min_chunk_length, TTS_RANGES.min_chunk_length
            ),
            volume=read_float("FISH_VOLUME", _STOCK.volume, quiet=True),
            sample_rate=read_int("FISH_SAMPLE_RATE", _STOCK.sample_rate, quiet=True),
            fade_ms=_FADE.read(),
            loudness_db=_loudness_db(),
            call_character=_CALL_CHARACTER.read(),
        )


def _fish_float(name: str, default: float, bounds: tuple[float, float]) -> float:
    lo, hi = bounds
    return read_float(name, default, lo=lo, hi=hi, quiet=True)


def _fish_int(name: str, default: int, bounds: tuple[int, int]) -> int:
    lo, hi = bounds
    return read_int(name, default, lo=lo, hi=hi, quiet=True)


def _loudness_db() -> float | None:
    """Read ``FISH_VOICE_NORMALIZE_LOUDNESS`` and, when it is on, ``FISH_VOICE_LOUDNESS_TARGET_DB``."""
    if not read_flag("FISH_VOICE_NORMALIZE_LOUDNESS", default=False):
        return None
    return _LOUDNESS_TARGET.read()


# Room tone: felt more than heard. Real call apps leave an almost silent floor between
# words, so the default sits far under speech and under the barge floor.
DEFAULT_ROOM_TONE_DB: Final = -66.0
_ROOM_TONE = FloatSetting("FISH_VOICE_ROOM_TONE_DB", DEFAULT_ROOM_TONE_DB, lo=-80.0, hi=-35.0)
_ROOM_TONE_LIFT = FloatSetting("FISH_VOICE_ROOM_TONE_LIFT_DB", 0.0, lo=0.0, hi=6.0)
_ROOM_TONE_DIP = FloatSetting("FISH_VOICE_ROOM_TONE_DIP_DB", 0.0, lo=0.0, hi=12.0)
_ROOM_TONE_DIP_AFTER = FloatSetting("FISH_VOICE_ROOM_TONE_DIP_AFTER", 6.0, lo=1.0, hi=60.0)


@dataclass(frozen=True, slots=True)
class RoomToneTune:
    """A quiet bed of room sound under the whole call, on the speaker sink only.

    Attributes
    ----------
    enabled : bool
        Play the bed. Off by default.
    level_db : float
        Its level in dBFS, -80 to -35.
    lift_db : float
        How much it rises while a reply plays, 0 to 6 dB, as an open mic picks up more
        room. 0 (the default) keeps it steady.
    dip_db : float
        How much it sinks after a long silence, 0 to 12 dB, as call apps' noise
        suppression settles. 0 (the default) keeps it steady.
    dip_after_s : float
        Seconds with no reply before the dip, 1 to 60.
    file : str
        A 16-bit WAV to loop instead of the generated bed. Empty for the generated one.

    Raises
    ------
    ValueError
        When a number is out of its range.
    """

    enabled: bool = False
    level_db: float = DEFAULT_ROOM_TONE_DB
    lift_db: float = 0.0
    dip_db: float = 0.0
    dip_after_s: float = 6.0
    file: str = ""

    def __post_init__(self) -> None:
        """Reject a level, lift, dip or wait outside the range ``from_env`` accepts.

        Raises
        ------
        ValueError
            When a value is out of range.
        """
        _ROOM_TONE.check("RoomToneTune.level_db", self.level_db)
        _ROOM_TONE_LIFT.check("RoomToneTune.lift_db", self.lift_db)
        _ROOM_TONE_DIP.check("RoomToneTune.dip_db", self.dip_db)
        _ROOM_TONE_DIP_AFTER.check("RoomToneTune.dip_after_s", self.dip_after_s)

    @classmethod
    def from_env(cls) -> Self:
        """Build from the ``FISH_VOICE_ROOM_TONE*`` keys.

        Returns
        -------
        RoomToneTune
            Unset keys keep the defaults: off, -66 dBFS, steady.
        """
        return cls(
            enabled=read_flag("FISH_VOICE_ROOM_TONE", default=False),
            level_db=_ROOM_TONE.read(),
            lift_db=_ROOM_TONE_LIFT.read(),
            dip_db=_ROOM_TONE_DIP.read(),
            dip_after_s=_ROOM_TONE_DIP_AFTER.read(),
            file=read_text("FISH_VOICE_ROOM_TONE_FILE"),
        )
