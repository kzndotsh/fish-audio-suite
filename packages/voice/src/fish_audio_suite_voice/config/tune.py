"""The tunes of hearing the user: listening, barge-in, mic cleanup and speech recognition.

Each tune is a frozen dataclass that a library class takes. ``from_env`` reads it once
through ``config.env``, which warns about a value it cannot use and uses the default. Built
in code, a tune holds its values to the same bounds: ``__post_init__`` raises
``ValueError`` for one ``from_env`` would refuse. Library classes never read the
environment themselves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final, Literal, Self

from fish_audio_suite_voice.config.env import (
    ChoiceSetting,
    FloatSetting,
    IntSetting,
    check_range,
    read_flag,
    read_float,
    read_text,
    read_word,
)
from fish_audio_suite_voice.logutil.debug import warn

__all__ = [
    "BARGE_JUDGES",
    "DEFAULT_AEC_BLEED_DELAY_S",
    "DEFAULT_BARGE_DUCK_DB",
    "DEFAULT_BARGE_HIT_FRAMES",
    "DEFAULT_BARGE_JUDGE",
    "DEFAULT_BARGE_JUDGE_WAIT_S",
    "DEFAULT_BARGE_PLAYING_GAIN",
    "DEFAULT_BARGE_RMS",
    "DEFAULT_BLEED_DELAY_S",
    "DEFAULT_EAGER_PLAY",
    "DEFAULT_END_SILENCE_FRAMES",
    "DEFAULT_MIN_SPEECH_RMS",
    "DEFAULT_MIN_VOICED_FRAMES",
    "DEFAULT_NOISE_SUPPRESSION_DB",
    "DEFAULT_POST_SPEAK_COOLDOWN_S",
    "DEFAULT_STT_HOLD_MS",
    "DEFAULT_STT_IDLE_S",
    "DEFAULT_TURN_EXTENSIONS",
    "DEFAULT_TURN_SILENCE_FRAMES",
    "DEFAULT_VAD_AGGRESSIVENESS",
    "DEFAULT_VAD_ENGINE",
    "IMPULSE_EXTRA_VOICED",
    "IMPULSE_MAX_LOUD_FRAMES",
    "IMPULSE_NOW_RATIO",
    "IMPULSE_PEAK_RATIO",
    "IMPULSE_START_EXTRA",
    "MAX_UTTERANCE_FRAMES",
    "SHADOW_JUDGES",
    "STREAMING_STT_PROVIDERS",
    "STT_PROVIDERS",
    "STT_TERMS_MAX",
    "STT_TERM_CHARS",
    "AecTune",
    "BargeJudgeKind",
    "BargeTune",
    "ListenTune",
    "ShadowJudgeName",
    "ShadowTune",
    "SttProvider",
    "SttTune",
    "TurnTune",
]

# Which speech recognition hears the user: Fish's, on a clip sent when they stop, or a
# streaming one, while they speak.
SttProvider = Literal["fish", "fish-realtime"]
DEFAULT_STT: Final[SttProvider] = "fish-realtime"
# The recognisers that hear a turn as it is spoken and end it themselves. Each is an adapter
# listed in ``asr.backends.RECOGNISERS``, which a test keeps this in step with.
STREAMING_STT_PROVIDERS: Final[tuple[SttProvider, ...]] = ("fish-realtime",)
STT_PROVIDERS: Final[tuple[SttProvider, ...]] = ("fish", *STREAMING_STT_PROVIDERS)
# The early end of turn: 0 is off, else this range.
_EAGER_EOT_OFF: Final = 0.0
_EAGER_EOT_LO: Final = 0.3
_EAGER_EOT_HI: Final = 0.9
DEFAULT_EAGER_EOT_THRESHOLD: Final = 0.5
# FISH_VOICE_EAGER_TTS: the reply written early is spoken early too, held until confirmed.
DEFAULT_EAGER_TTS: Final = True
# A recogniser that keeps its connection open between turns closes it after this many seconds
# with no turn, since an open connection is billed. 0 closes it after every turn.
DEFAULT_STT_IDLE_S: Final = 120
# FISH_VOICE_EAGER_PLAY, an experiment: the reply spoken early plays at once, not held.
DEFAULT_EAGER_PLAY: Final = False
_STT_IDLE_HI: Final = 3000
# When a streaming recogniser ends a turn on words that trail off ("I mean...", "and",
# "um"), the turn stays open this long for the rest. Turn-holding cues in the literature:
# 9.4% of pauses where the speaker went on followed a filled pause against 1% where they
# yielded (Gravano and Hirschberg 2009). AssemblyAI holds such a turn to 1280 ms of silence.
# 0 sends the words at once.
DEFAULT_STT_HOLD_MS: Final = 1200
_STT_HOLD_HI: Final = 3000
# Words to listen out for: Fish takes at most 100, each at most 32 characters, and closes a
# session whose settings break either.
STT_TERMS_MAX: Final = 100
STT_TERM_CHARS: Final = 32

# The end-of-turn judges the shadow trial can ask, none by default: ``words`` is the local
# check on the words (kit's ``judge_turn``), ``prosody`` the local check on the voice before
# the pause, ``smart-turn`` Pipecat's Smart Turn audio model on this machine, ``local`` a
# decision model served on this machine, the rest decision models on OpenRouter.
ShadowJudgeName = Literal[
    "words",
    "prosody",
    "smart-turn",
    "local",
    "jev",
    "clef",
    "d1.2",
    "d1-ultra",
    "pplx",
    "pplx-full",
]
SHADOW_JUDGES: Final[tuple[ShadowJudgeName, ...]] = (
    "words",
    "prosody",
    "smart-turn",
    "local",
    "jev",
    "clef",
    "d1.2",
    "d1-ultra",
    "pplx",
    "pplx-full",
)
# Where the ``local`` judge's Jev-compatible server listens (Ollaya's default port) and the
# model it asks.
DEFAULT_SHADOW_LOCAL_URL: Final = "http://localhost:11435"
DEFAULT_SHADOW_LOCAL_MODEL: Final = "pplx-decider"
# The quiet after the user's last voiced audio before the judges are asked.
DEFAULT_SHADOW_PAUSE_MS: Final = 250

DEFAULT_VAD_AGGRESSIVENESS: Final = 1
DEFAULT_VAD_ENGINE: Final = "webrtc"
_VAD_MODE_LO: Final = 0
_VAD_MODE_HI: Final = 3
DEFAULT_END_SILENCE_FRAMES: Final = 40
DEFAULT_START_SPEECH_FRAMES: Final = 4
DEFAULT_MIN_SPEECH_RMS: Final = 200.0
DEFAULT_PRE_PAD_FRAMES: Final = 20
DEFAULT_MIN_VOICED_FRAMES: Final = 12
MAX_UTTERANCE_FRAMES: Final = 2000  # 60 s of 30 ms frames
# A peak this many times the floor is a bang (a door, a desk knock) until proven otherwise,
# but only when at most ``IMPULSE_MAX_LOUD_FRAMES`` frames reach ``IMPULSE_NOW_RATIO`` of the
# peak: a knock spikes and dies away, while speech keeps coming back near its peak. A loud
# voice, which the gain control makes louder still, is never a bang for its level alone.
# Such a clip is dropped unless it holds ``IMPULSE_EXTRA_VOICED`` voiced frames beyond the
# minimum, it cannot start while the current frame is under ``IMPULSE_NOW_RATIO`` of the
# peak, and it needs ``IMPULSE_START_EXTRA`` more voiced frames to start. The pre-roll must
# hold that longer start, so ``ListenTune`` keeps ``pre_pad_frames`` at least that long.
IMPULSE_PEAK_RATIO: Final = 8.0
IMPULSE_EXTRA_VOICED: Final = 12
IMPULSE_NOW_RATIO: Final = 0.5
IMPULSE_START_EXTRA: Final = 6
# A recorded desk knock stayed within half its peak for two 30 ms frames.
IMPULSE_MAX_LOUD_FRAMES: Final = 2
# Frame counts are at least one frame.
_ONE_FRAME: Final = 1

# The end-of-turn check on the Fish path: a short silence ends the clip, and a transcript
# that stops mid-thought reopens the mic.
DEFAULT_TURN_SILENCE_FRAMES: Final = 12
DEFAULT_TURN_EXTENSIONS: Final = 1
_TURN_EXTENSIONS_MAX: Final = 2

DEFAULT_BARGE_HIT_FRAMES: Final = 10
DEFAULT_BARGE_RMS: Final = 220.0
DEFAULT_BARGE_PLAYING_GAIN: Final = 2.2
# Below 1 the floor would drop while the speaker plays, so bleed trips barge-in.
_PLAYING_GAIN_LO: Final = 1.0
DEFAULT_BLEED_DELAY_S: Final = 0.9
DEFAULT_AEC_BLEED_DELAY_S: Final = 0.3
DEFAULT_POST_SPEAK_COOLDOWN_S: Final = 0.3
# Who decides that speech over a reply interrupts it: the gate alone, or Fish's realtime
# recogniser, which tells an "mm-hmm" from a real interruption, after the gate trips.
BargeJudgeKind = Literal["local", "fish"]
DEFAULT_BARGE_JUDGE: Final[BargeJudgeKind] = "local"
BARGE_JUDGES: Final[tuple[BargeJudgeKind, ...]] = ("local", "fish")
# How long a tripped gate waits for Fish's word before stopping the reply anyway. Fish
# usually says within about a second of the speech starting, and the gate trips about 0.3 s in.
DEFAULT_BARGE_JUDGE_WAIT_S: Final = 1.0
_JUDGE_WAIT_LO: Final = 0.2
_JUDGE_WAIT_HI: Final = 3.0
# How far a reply's volume drops while Fish judges speech over it, so the user hears they
# were noticed at once. Fish's own voice agent guide ducks the same way. 0 is off.
DEFAULT_BARGE_DUCK_DB: Final = 0.0  # off: the reply plays on at full volume
_DUCK_DB_HI: Final = 40.0
_NO_WAIT_S: Final = 0.0

DEFAULT_AEC_WET: Final = 0.85
_WET_LO: Final = 0.0
_WET_HI: Final = 1.0
# WebRTC's noise suppressor works in these steps of attenuation. 21 dB made typing louder than
# a quiet voice in a measured recording; 18 dB did not.
NOISE_SUPPRESSION_STEPS_DB: Final = (0, 6, 12, 18, 21)
DEFAULT_NOISE_SUPPRESSION_DB: Final = 18

# Each setting a tune reads and checks, with its variable, default and range, declared once:
# ``from_env`` reads it and ``__post_init__`` holds a value given in code to the same range.
_VAD = IntSetting("FISH_VOICE_VAD", DEFAULT_VAD_AGGRESSIVENESS, lo=_VAD_MODE_LO, hi=_VAD_MODE_HI)
_SILENCE = IntSetting("FISH_VOICE_SILENCE_FRAMES", DEFAULT_END_SILENCE_FRAMES, lo=_ONE_FRAME)
_SPEECH = IntSetting("FISH_VOICE_SPEECH_FRAMES", DEFAULT_START_SPEECH_FRAMES, lo=_ONE_FRAME)
_MIN_RMS = FloatSetting("FISH_VOICE_MIN_RMS", DEFAULT_MIN_SPEECH_RMS, positive=True)
_PRE_PAD = IntSetting("FISH_VOICE_PRE_PAD_FRAMES", DEFAULT_PRE_PAD_FRAMES, lo=0)
_MIN_VOICED = IntSetting(
    "FISH_VOICE_MIN_VOICED_FRAMES",
    DEFAULT_MIN_VOICED_FRAMES,
    lo=_ONE_FRAME,
    hi=MAX_UTTERANCE_FRAMES,
)
_TURN_SILENCE = IntSetting(
    "FISH_VOICE_TURN_SILENCE_FRAMES", DEFAULT_TURN_SILENCE_FRAMES, lo=_ONE_FRAME
)
_TURN_EXTEND = IntSetting(
    "FISH_VOICE_TURN_EXTEND_FRAMES", DEFAULT_END_SILENCE_FRAMES, lo=_ONE_FRAME
)
_TURN_EXTENSIONS = IntSetting(
    "FISH_VOICE_TURN_EXTENSIONS", DEFAULT_TURN_EXTENSIONS, lo=1, hi=_TURN_EXTENSIONS_MAX
)
_BARGE_FRAMES = IntSetting("FISH_VOICE_BARGE_FRAMES", DEFAULT_BARGE_HIT_FRAMES, lo=_ONE_FRAME)
_BARGE_RMS = FloatSetting("FISH_VOICE_BARGE_RMS", DEFAULT_BARGE_RMS, positive=True)
_PLAYING_GAIN = FloatSetting(
    "FISH_VOICE_BARGE_PLAYING_GAIN", DEFAULT_BARGE_PLAYING_GAIN, lo=_PLAYING_GAIN_LO
)
_BLEED_DELAY = FloatSetting("FISH_VOICE_BLEED_DELAY", DEFAULT_BLEED_DELAY_S, lo=_NO_WAIT_S)
_AEC_BLEED_DELAY = FloatSetting(
    "FISH_VOICE_AEC_BLEED_DELAY", DEFAULT_AEC_BLEED_DELAY_S, lo=_NO_WAIT_S
)
_COOLDOWN = FloatSetting("FISH_VOICE_COOLDOWN", DEFAULT_POST_SPEAK_COOLDOWN_S, lo=_NO_WAIT_S)
_BARGE_JUDGE: Final[ChoiceSetting[BargeJudgeKind]] = ChoiceSetting(
    "FISH_VOICE_BARGE_JUDGE", DEFAULT_BARGE_JUDGE, BARGE_JUDGES
)
_JUDGE_WAIT = FloatSetting(
    "FISH_VOICE_BARGE_JUDGE_WAIT", DEFAULT_BARGE_JUDGE_WAIT_S, lo=_JUDGE_WAIT_LO, hi=_JUDGE_WAIT_HI
)
_DUCK_DB = FloatSetting("FISH_VOICE_BARGE_DUCK_DB", DEFAULT_BARGE_DUCK_DB, lo=0.0, hi=_DUCK_DB_HI)
_AEC_WET = FloatSetting("FISH_VOICE_AEC_WET", DEFAULT_AEC_WET, lo=_WET_LO, hi=_WET_HI)
# Read within the outer steps first; ``AecTune`` then takes only a step itself.
_NOISE = IntSetting(
    "FISH_VOICE_NOISE_SUPPRESSION",
    DEFAULT_NOISE_SUPPRESSION_DB,
    lo=NOISE_SUPPRESSION_STEPS_DB[0],
    hi=NOISE_SUPPRESSION_STEPS_DB[-1],
)
_STT: Final[ChoiceSetting[SttProvider]] = ChoiceSetting(
    "FISH_VOICE_STT", DEFAULT_STT, STT_PROVIDERS
)
_STT_IDLE = IntSetting("FISH_VOICE_STT_IDLE", DEFAULT_STT_IDLE_S, lo=0, hi=_STT_IDLE_HI)
_STT_HOLD = IntSetting("FISH_VOICE_STT_HOLD_MS", DEFAULT_STT_HOLD_MS, lo=0, hi=_STT_HOLD_HI)
_SHADOW_PAUSE = IntSetting("FISH_VOICE_SHADOW_PAUSE_MS", DEFAULT_SHADOW_PAUSE_MS, lo=100, hi=1000)


@dataclass(frozen=True, slots=True)
class ListenTune:
    """Voice detection and utterance limits for hearing the user.

    Attributes
    ----------
    vad_aggressiveness : int
        How strict the voice detector is, 0 to 3. Higher calls fewer sounds speech.
        The barge-in gate uses it too.
    end_silence_frames : int
        Quiet 30 ms frames that end an utterance. At least 1.
    start_speech_frames : int
        Voiced frames needed to start one. At least 1.
    min_speech_rms : float
        Seed for the adaptive RMS floor, in int16 units. Above 0.
    pre_pad_frames : int
        Frames kept before the start, at least 0. Raised to the start run plus
        ``IMPULSE_START_EXTRA`` when it is shorter, or the mic would never trigger on a
        loud start.
    min_voiced_frames : int
        Voiced frames an utterance needs before it is sent to ASR, 1 to
        ``MAX_UTTERANCE_FRAMES``.
    vad_engine : str
        The voice detector: a name in ``capture.vad.VAD_ENGINES`` or ``package.module:factory``.
        The barge-in gate uses it too.

    Raises
    ------
    ValueError
        When a value is out of the range ``from_env`` accepts.
    """

    vad_aggressiveness: int = DEFAULT_VAD_AGGRESSIVENESS
    end_silence_frames: int = DEFAULT_END_SILENCE_FRAMES
    start_speech_frames: int = DEFAULT_START_SPEECH_FRAMES
    min_speech_rms: float = DEFAULT_MIN_SPEECH_RMS
    pre_pad_frames: int = DEFAULT_PRE_PAD_FRAMES
    min_voiced_frames: int = DEFAULT_MIN_VOICED_FRAMES
    vad_engine: str = DEFAULT_VAD_ENGINE

    def __post_init__(self) -> None:
        """Reject values the listener cannot use, and lengthen a pre-roll that is too short.

        Raises
        ------
        ValueError
            When a value is out of range.
        """
        _VAD.check("ListenTune.vad_aggressiveness", self.vad_aggressiveness)
        _SILENCE.check("ListenTune.end_silence_frames", self.end_silence_frames)
        _SPEECH.check("ListenTune.start_speech_frames", self.start_speech_frames)
        _MIN_RMS.check("ListenTune.min_speech_rms", self.min_speech_rms)
        _PRE_PAD.check("ListenTune.pre_pad_frames", self.pre_pad_frames)
        _MIN_VOICED.check("ListenTune.min_voiced_frames", self.min_voiced_frames)
        shortest = self.start_speech_frames + IMPULSE_START_EXTRA
        if self.pre_pad_frames < shortest:
            object.__setattr__(self, "pre_pad_frames", shortest)

    @classmethod
    def from_env(cls) -> Self:
        """Build from the ``FISH_VOICE_*`` listen keys.

        Returns
        -------
        ListenTune
            Validated tune. A bad value is replaced by its default with a warning.
        """
        start = _SPEECH.read()
        pad = _PRE_PAD.read()
        return cls(
            vad_aggressiveness=_VAD.read(),
            vad_engine=read_word("FISH_VOICE_VAD_ENGINE", DEFAULT_VAD_ENGINE),
            end_silence_frames=_SILENCE.read(),
            start_speech_frames=start,
            min_speech_rms=_MIN_RMS.read(),
            pre_pad_frames=pad,
            min_voiced_frames=_MIN_VOICED.read(),
        )


@dataclass(frozen=True, slots=True)
class TurnTune:
    """The end-of-turn check for the Fish speech recogniser.

    Attributes
    ----------
    enabled : bool
        Off by default. On, a short silence ends the clip and the words decide whether the
        turn is over.
    silence_frames : int
        Quiet 30 ms frames that end the first clip while the check is on. At least 1.
    extend_frames : int
        Quiet frames that end a continuation, at least 1. The wait for it to begin is this
        minus ``silence_frames``, so a turn that was not over never waits longer than the
        ordinary silence limit.
    max_extensions : int
        Continuations one turn may have, 1 or 2.

    Raises
    ------
    ValueError
        When a value is out of the range ``from_env`` accepts.
    """

    enabled: bool = False
    silence_frames: int = DEFAULT_TURN_SILENCE_FRAMES
    extend_frames: int = DEFAULT_END_SILENCE_FRAMES
    max_extensions: int = DEFAULT_TURN_EXTENSIONS

    def __post_init__(self) -> None:
        """Reject values the end-of-turn check cannot use.

        Raises
        ------
        ValueError
            When a value is out of range.
        """
        _TURN_SILENCE.check("TurnTune.silence_frames", self.silence_frames)
        _TURN_EXTEND.check("TurnTune.extend_frames", self.extend_frames)
        _TURN_EXTENSIONS.check("TurnTune.max_extensions", self.max_extensions)

    @classmethod
    def from_env(cls) -> Self:
        """Build from the ``FISH_VOICE_TURN_*`` keys.

        Returns
        -------
        TurnTune
            Validated tune. A bad value is replaced by its default with a warning.
        """
        return cls(
            enabled=read_flag("FISH_VOICE_TURN_CHECK", default=False),
            silence_frames=_TURN_SILENCE.read(),
            extend_frames=_TURN_EXTEND.read(),
            max_extensions=_TURN_EXTENSIONS.read(),
        )


@dataclass(frozen=True, slots=True)
class BargeTune:
    """Barge-in gate and the pauses around a spoken reply.

    Attributes
    ----------
    hit_frames : int
        Loud voiced 30 ms frames in a row that interrupt a reply. At least 1.
    min_rms : float
        Seed for the adaptive barge floor, in int16 units. Above 0.
    playing_gain : float
        Floor multiplier while the speaker plays and AEC3 is not running. At least 1.
    bleed_delay_s : float
        Seconds to ignore the mic after TTS starts when AEC3 is not running: echo
        cancellation is off, the ``aec`` extra is missing, or the processor failed to start.
    aec_bleed_delay_s : float
        Seconds to ignore the mic after TTS starts when AEC3 is running, in place of
        ``bleed_delay_s``. It is shorter, since AEC3 takes the speaker out of the mic.
    cooldown_s : float
        Seconds to wait after a reply before the mic opens again.
    judge : {"local", "fish"}
        ``"local"`` (the default) stops the reply as soon as the gate trips. ``"fish"`` also
        streams the mic to Fish's realtime recogniser while the reply plays (so it needs
        ``FISH_VOICE_STT=fish-realtime``), and when the gate trips, waits for Fish to say
        whether it was an acknowledgement such as "mm-hmm", which lets the reply go on, or
        the user taking the turn, which stops it.
    judge_wait_s : float
        With ``judge="fish"``, the longest a tripped gate waits for Fish. With no word from
        Fish by then the reply goes on, and the gate watches again. 0.2 to 3.
    duck_db : float
        With ``judge="fish"``, how far the reply's volume drops while Fish decides, in dB.
        An acknowledgement, or no word in time, brings it back. 0 (off, the default) to 40.

    Raises
    ------
    ValueError
        When a value is out of the range ``from_env`` accepts: ``hit_frames`` under 1,
        ``min_rms`` not above 0, ``playing_gain`` under 1, a negative delay or cooldown.
    """

    hit_frames: int = DEFAULT_BARGE_HIT_FRAMES
    min_rms: float = DEFAULT_BARGE_RMS
    playing_gain: float = DEFAULT_BARGE_PLAYING_GAIN
    bleed_delay_s: float = DEFAULT_BLEED_DELAY_S
    aec_bleed_delay_s: float = DEFAULT_AEC_BLEED_DELAY_S
    cooldown_s: float = DEFAULT_POST_SPEAK_COOLDOWN_S
    judge: BargeJudgeKind = DEFAULT_BARGE_JUDGE
    judge_wait_s: float = DEFAULT_BARGE_JUDGE_WAIT_S
    duck_db: float = DEFAULT_BARGE_DUCK_DB

    def __post_init__(self) -> None:
        """Reject values the barge gate cannot use.

        Raises
        ------
        ValueError
            When a value is out of range.
        """
        _BARGE_FRAMES.check("BargeTune.hit_frames", self.hit_frames)
        _BARGE_RMS.check("BargeTune.min_rms", self.min_rms)
        _PLAYING_GAIN.check("BargeTune.playing_gain", self.playing_gain)
        _BLEED_DELAY.check("BargeTune.bleed_delay_s", self.bleed_delay_s)
        _AEC_BLEED_DELAY.check("BargeTune.aec_bleed_delay_s", self.aec_bleed_delay_s)
        _COOLDOWN.check("BargeTune.cooldown_s", self.cooldown_s)
        _BARGE_JUDGE.check("BargeTune.judge", self.judge)
        _JUDGE_WAIT.check("BargeTune.judge_wait_s", self.judge_wait_s)
        _DUCK_DB.check("BargeTune.duck_db", self.duck_db)

    @classmethod
    def from_env(cls) -> Self:
        """Build from ``FISH_VOICE_BARGE_*`` (the judge too), the bleed delays and ``FISH_VOICE_COOLDOWN``.

        Returns
        -------
        BargeTune
            Validated tune. A bad value is replaced by its default with a warning.
        """
        return cls(
            hit_frames=_BARGE_FRAMES.read(),
            min_rms=_BARGE_RMS.read(),
            playing_gain=_PLAYING_GAIN.read(),
            bleed_delay_s=_BLEED_DELAY.read(),
            cooldown_s=_COOLDOWN.read(),
            aec_bleed_delay_s=_AEC_BLEED_DELAY.read(),
            judge=_BARGE_JUDGE.read(),
            judge_wait_s=_JUDGE_WAIT.read(),
            duck_db=_DUCK_DB.read(),
        )


@dataclass(frozen=True, slots=True)
class AecTune:
    """In-process mic cleanup: echo cancellation, automatic gain and noise suppression.

    Attributes
    ----------
    enabled : bool
        Echo cancellation (AEC3). False leaves the speaker's echo in the mic.
    wet : float
        Mix of echo-cancelled audio, 0 to 1, while the speaker plays.
    auto_gain : bool
        Raise a quiet voice to a steady level, as a call app does.
    noise_suppression_db : int
        Attenuation of steady background noise: 0 (off), 6, 12, 18 or 21.
    unprocessed_turn_audio : bool
        Give Fish's realtime turn detection and the prosody end-of-turn judge the mic after
        the high-pass filter and echo cancellation, before gain and noise suppression, which
        flatten the loudness and the fades they listen for. The voice detector, the level gates, barge-in and
        recorded clips keep the fully processed audio. Off by default.

    Raises
    ------
    ValueError
        When ``wet`` is outside 0 to 1 or ``noise_suppression_db`` is not one of the steps.
    """

    enabled: bool = True
    wet: float = DEFAULT_AEC_WET
    auto_gain: bool = True
    noise_suppression_db: int = DEFAULT_NOISE_SUPPRESSION_DB
    unprocessed_turn_audio: bool = False

    def __post_init__(self) -> None:
        """Reject a mix or a suppression level the audio processor cannot use.

        Raises
        ------
        ValueError
            When a value is out of range.
        """
        _AEC_WET.check("AecTune.wet", self.wet)
        if not _is_noise_step(self.noise_suppression_db):
            msg = (
                f"AecTune.noise_suppression_db must be one of {_steps()}, "
                f"not {self.noise_suppression_db}"
            )
            raise ValueError(msg)

    @classmethod
    def from_env(cls) -> Self:
        """Build from ``FISH_VOICE_AEC``, ``FISH_VOICE_AEC_WET``, ``FISH_VOICE_AGC``, ``FISH_VOICE_NOISE_SUPPRESSION`` and ``FISH_VOICE_UNPROCESSED_TURN_AUDIO``.

        Returns
        -------
        AecTune
            Validated tune. A bad value is replaced by its default with a warning.
        """
        noise = _NOISE.read()
        if not _is_noise_step(noise):
            warn(f"fish-voice: {_NOISE.name} takes {_steps()}, using {_NOISE.default}")
            noise = _NOISE.default
        return cls(
            enabled=read_flag("FISH_VOICE_AEC", default=True),
            wet=_AEC_WET.read(),
            auto_gain=read_flag("FISH_VOICE_AGC", default=True),
            noise_suppression_db=noise,
            unprocessed_turn_audio=read_flag("FISH_VOICE_UNPROCESSED_TURN_AUDIO", default=False),
        )

    @classmethod
    def off(cls) -> Self:
        """Return a tune with every stage off, so the mic passes through untouched.

        Returns
        -------
        AecTune
            No echo cancellation, gain or noise suppression.
        """
        return cls(enabled=False, auto_gain=False, noise_suppression_db=0)


def _steps() -> str:
    return ", ".join(map(str, NOISE_SUPPRESSION_STEPS_DB))


def _is_noise_step(db: int) -> bool:
    return db in NOISE_SUPPRESSION_STEPS_DB


def _eager_threshold() -> float:
    """Read ``FISH_VOICE_EAGER_EOT_THRESHOLD``: 0 for off, else 0.3 to 0.9."""
    name = "FISH_VOICE_EAGER_EOT_THRESHOLD"
    # Anything from 0 up reads, so a value just under the range is raised to it, not dropped.
    value = read_float(name, DEFAULT_EAGER_EOT_THRESHOLD, lo=_EAGER_EOT_OFF, hi=_EAGER_EOT_HI)
    if value == _EAGER_EOT_OFF:
        return _EAGER_EOT_OFF
    if value < _EAGER_EOT_LO:
        warn(f"fish-voice: {name} needs {_EAGER_EOT_LO} to {_EAGER_EOT_HI}, using {_EAGER_EOT_LO}")
        value = _EAGER_EOT_LO
    return value


@dataclass(frozen=True, slots=True)
class SttTune:
    """Which speech recognition hears the user, and the settings of the streaming ones.

    Attributes
    ----------
    provider : {"fish", "fish-realtime"}
        ``"fish-realtime"`` by default. ``"fish"`` sends one clip to Fish ASR when the user stops speaking.
        ``"fish-realtime"`` streams the speech to Fish's realtime speech to text
        (``transcribe-stream-2``) while the user talks, which decides for itself when the
        turn is over.
    eager_eot_threshold : float
        0 is off. From 0.3 to 0.9 (0.5 by default) it asks the streaming recogniser to say when
        a turn is probably over, a little before it is sure, so the reply can start being
        written early. Costs 50 to 70 percent more model calls. Fish's realtime recogniser
        has no threshold of its own: any value above 0 turns its early end of turn on.
    eager_tts : bool
        On by default. With the early end of turn on, Fish starts speaking the reply
        written early as well, and its audio is held until the turn is confirmed, so the
        voice starts the moment it is. When the user carries on, the held audio is thrown
        away, and the characters Fish spoke for it are still billed.
    save_dir : str
        A folder to write each streamed turn's audio to, as a 16 kHz WAV, to hear what the
        streaming recogniser was sent. Empty (the default) saves nothing.
    terms : tuple of str
        Words to listen out for, such as names, for a recogniser that takes them (Fish's
        realtime one). At most ``STT_TERMS_MAX``, each at most ``STT_TERM_CHARS`` characters.
    idle_s : int
        Seconds without a turn after which a recogniser that keeps its connection open
        between turns (Fish's realtime one) closes it, since an open connection is billed.
        The next turn opens a new one. 0 closes it after every turn.
    eager_play : bool
        Off by default, and an experiment. With ``eager_tts`` on, the reply spoken early
        plays at once instead of being held until the turn is confirmed. It is cut when
        Fish hears the user carry on, or when the confirmed words differ.
    hold_ms : int
        When the streaming recogniser ends a turn on words that trail off ("I mean...",
        "and", "um"), how long to keep listening for the rest, 0 to 3000 ms. 1200 by
        default. Speech in that time joins the turn; none sends the words as they were. 0
        sends them at once.

    Raises
    ------
    ValueError
        When the provider is unknown, the early threshold is neither 0 nor in its range, a
        term is blank or too long, there are too many, or ``idle_s`` or ``hold_ms`` is out
        of range.
    """

    provider: SttProvider = DEFAULT_STT
    eager_eot_threshold: float = DEFAULT_EAGER_EOT_THRESHOLD
    eager_tts: bool = DEFAULT_EAGER_TTS
    save_dir: str = ""
    terms: tuple[str, ...] = ()
    idle_s: int = DEFAULT_STT_IDLE_S
    eager_play: bool = DEFAULT_EAGER_PLAY
    hold_ms: int = DEFAULT_STT_HOLD_MS

    def __post_init__(self) -> None:
        """Reject an unknown recogniser or an early threshold ``from_env`` would not give.

        Raises
        ------
        ValueError
            When a value is out of range.
        """
        _STT.check("SttTune.provider", self.provider)
        if self.eager_eot_threshold != _EAGER_EOT_OFF:
            check_range(
                "SttTune.eager_eot_threshold",
                self.eager_eot_threshold,
                lo=_EAGER_EOT_LO,
                hi=_EAGER_EOT_HI,
            )
        _STT_IDLE.check("SttTune.idle_s", self.idle_s)
        _STT_HOLD.check("SttTune.hold_ms", self.hold_ms)
        if len(self.terms) > STT_TERMS_MAX:
            msg = f"SttTune.terms has {len(self.terms)} terms, at most {STT_TERMS_MAX}"
            raise ValueError(msg)
        for term in self.terms:
            if not term.strip() or len(term) > STT_TERM_CHARS:
                msg = f"SttTune.terms: {term!r} must be 1 to {STT_TERM_CHARS} characters"
                raise ValueError(msg)

    @property
    def eager(self) -> bool:
        """Whether the early end of turn is asked for."""
        return self.eager_eot_threshold > 0

    @classmethod
    def from_env(cls) -> Self:
        """Build from ``FISH_VOICE_STT``, its ``FISH_VOICE_STT_*`` keys and the eager threshold.

        Returns
        -------
        SttTune
            Validated tune. A bad value is replaced by its default with a warning.
        """
        return cls(
            provider=_STT.read(),
            eager_eot_threshold=_eager_threshold(),
            eager_tts=read_flag("FISH_VOICE_EAGER_TTS", default=DEFAULT_EAGER_TTS),
            eager_play=read_flag("FISH_VOICE_EAGER_PLAY", default=DEFAULT_EAGER_PLAY),
            save_dir=read_text("FISH_VOICE_STT_SAVE_DIR"),
            terms=_terms(),
            idle_s=_STT_IDLE.read(),
            hold_ms=_STT_HOLD.read(),
        )


def _terms() -> tuple[str, ...]:
    """Read ``FISH_VOICE_STT_TERMS``: comma-separated words, dropping any Fish would refuse."""
    name = "FISH_VOICE_STT_TERMS"
    terms: list[str] = []
    for raw in read_text(name).split(","):
        term = raw.strip()
        if not term:
            continue
        if len(term) > STT_TERM_CHARS:
            warn(f"fish-voice: {name}: dropping {term!r}, longer than {STT_TERM_CHARS} characters")
            continue
        terms.append(term)
    if len(terms) > STT_TERMS_MAX:
        warn(f"fish-voice: {name} has {len(terms)} terms, keeping the first {STT_TERMS_MAX}")
        del terms[STT_TERMS_MAX:]
    return tuple(terms)


@dataclass(frozen=True, slots=True)
class ShadowTune:
    """The shadow end-of-turn trial: judges asked on each pause, whose answers are only logged.

    Attributes
    ----------
    judges : tuple of str
        Which judges to ask, from ``SHADOW_JUDGES``. Empty (the default) turns the trial off.
        It runs only with ``FISH_VOICE_STT=fish-realtime``, and never changes when a turn ends.
    pause_ms : int
        Quiet after the last voiced audio before the judges are asked, 100 to 1000.
    openrouter_key : str
        The OpenRouter key every judge but ``words``, ``prosody``, ``smart-turn`` and
        ``local`` is sent through.
    local_url : str
        Where the ``local`` judge's Jev-compatible server (Ollaya, Ollama) listens.
    local_model : str
        The model the ``local`` judge asks there.
    smart_turn_model : str
        The ``smart-turn`` judge's ONNX file. Empty fetches it once into
        ``~/.cache/fish-audio-suite``.

    Raises
    ------
    ValueError
        When a judge is unknown or ``pause_ms`` is out of range.
    """

    judges: tuple[ShadowJudgeName, ...] = ()
    pause_ms: int = DEFAULT_SHADOW_PAUSE_MS
    openrouter_key: str = field(default="", repr=False)
    local_url: str = DEFAULT_SHADOW_LOCAL_URL
    local_model: str = DEFAULT_SHADOW_LOCAL_MODEL
    smart_turn_model: str = ""

    def __post_init__(self) -> None:
        """Reject an unknown judge or a pause ``from_env`` would not give.

        Raises
        ------
        ValueError
            When a value is out of range.
        """
        _SHADOW_PAUSE.check("ShadowTune.pause_ms", self.pause_ms)
        for judge in self.judges:
            if judge not in SHADOW_JUDGES:
                msg = f"ShadowTune.judges: {judge!r} is not one of {', '.join(SHADOW_JUDGES)}"
                raise ValueError(msg)

    @classmethod
    def from_env(cls) -> Self:
        """Build from ``FISH_VOICE_SHADOW_*`` and the judges' keys.

        Returns
        -------
        ShadowTune
            Validated tune. An unknown judge is dropped with a warning.
        """
        return cls(
            judges=_shadow_judges(),
            pause_ms=_SHADOW_PAUSE.read(),
            openrouter_key=read_text("OPENROUTER_API_KEY"),
            local_url=read_text("FISH_VOICE_SHADOW_LOCAL_URL", DEFAULT_SHADOW_LOCAL_URL)
            or DEFAULT_SHADOW_LOCAL_URL,
            local_model=read_text("FISH_VOICE_SHADOW_LOCAL_MODEL", DEFAULT_SHADOW_LOCAL_MODEL)
            or DEFAULT_SHADOW_LOCAL_MODEL,
            smart_turn_model=read_text("FISH_VOICE_SHADOW_SMART_TURN_MODEL"),
        )


def _shadow_judges() -> tuple[ShadowJudgeName, ...]:
    """Read ``FISH_VOICE_SHADOW_JUDGES``: comma-separated judge names, dropping unknown ones."""
    name = "FISH_VOICE_SHADOW_JUDGES"
    judges: list[ShadowJudgeName] = []
    for raw in read_text(name).split(","):
        judge = raw.strip().lower()
        if not judge:
            continue
        known: ShadowJudgeName | None = None
        for candidate in SHADOW_JUDGES:
            if candidate == judge:
                known = candidate
        if known is None:
            warn(f"fish-voice: {name}: dropping {judge!r}, not one of {', '.join(SHADOW_JUDGES)}")
        elif known not in judges:
            judges.append(known)
    return tuple(judges)
