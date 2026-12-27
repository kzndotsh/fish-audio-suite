"""The Fish TTS and ASR models, what each TTS model can do, and the ranges Fish accepts.

Each lookup table is built from its ``literals`` type, so a model or a mode is listed
once. What a model can do beyond the common cues lives in one row of ``_TRAITS``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal, get_args

from fish_audio_suite_kit.http.urls import is_cloud_base
from fish_audio_suite_kit.text._charsets import is_header_safe
from fish_audio_suite_kit.types.literals import AsrModel, FishLatency, TtsModel

__all__ = [
    "DEFAULT_ASR_MODEL",
    "FISH_ASR_MODEL_IDS",
    "FISH_TTS_MODEL_IDS",
    "PAIRED_TAGS",
    "TTS_RANGES",
    "TtsRanges",
    "chunk_length_hi",
    "known_latency",
    "known_mp3_bitrate",
    "known_opus_bitrate",
    "latency_for",
    "normalize_tts_model",
    "prosody_for",
    "takes_directions",
    "takes_paired_tags",
]


@dataclass(frozen=True, slots=True)
class TtsRanges:
    """The values Fish accepts for each TTS number, as ``(lo, hi)`` with both ends included.

    Each field is named after the Fish request field it bounds. A caller clamps with
    ``clamp_number(value, *TTS_RANGES.speed, default, float)``.

    Attributes
    ----------
    speed : tuple of float
        ``prosody.speed``: 0.5 to 2.
    temperature : tuple of float
        0 to 1.
    top_p : tuple of float
        0 to 1.
    early_stop_threshold : tuple of float
        0 to 1.
    chunk_length : tuple of int
        100 to 300, the cloud range. A self-hosted base accepts up to ``chunk_length_hi``.
    min_chunk_length : tuple of int
        0 to 100.
    """

    speed: tuple[float, float] = (0.5, 2.0)
    temperature: tuple[float, float] = (0.0, 1.0)
    top_p: tuple[float, float] = (0.0, 1.0)
    early_stop_threshold: tuple[float, float] = (0.0, 1.0)
    chunk_length: tuple[int, int] = (100, 300)
    min_chunk_length: tuple[int, int] = (0, 100)


TTS_RANGES: Final = TtsRanges()
_CHUNK_LENGTH_SELF_HOSTED_HI: Final = 1000
# An Opus bitrate of -1000 asks Fish to pick the rate.
OPUS_AUTO: Final = -1000

FISH_TTS_MODEL_IDS: Final[tuple[TtsModel, ...]] = get_args(TtsModel)
DEFAULT_TTS_MODEL: Final[TtsModel] = "s3-pro"

FISH_ASR_MODEL_IDS: Final[tuple[AsrModel, ...]] = get_args(AsrModel)
DEFAULT_ASR_MODEL: Final[AsrModel] = "transcribe-2-pro"
"""The default ASR model."""


@dataclass(frozen=True, slots=True)
class _ModelTraits:
    # Reads a long [direction] as written instead of a cue from a known list.
    takes_directions: bool = False
    # Tags it reads around the words they change, such as <emphasis>...</emphasis>.
    paired_tags: tuple[str, ...] = ()
    # Takes ``latency: low``. The free tier of S3 Pro does not.
    takes_low_latency: bool = True
    # Takes a speed or volume other than the defaults. Fish refuses one on the free models.
    takes_prosody: bool = True


_FISH_PAIRED_TAGS: Final = ("whisper", "emphasis", "soft", "fast", "slow", "stress", "forceful")
# One row per catalog model. A model with no entry of its own takes the plain S-model traits.
# s2.1-pro-free is not in the catalog, since s3-pro-free replaces it, but Fish still serves it.
_TRAITS: Final[dict[str, _ModelTraits]] = {
    **{model: _ModelTraits() for model in FISH_TTS_MODEL_IDS},
    "s3-pro": _ModelTraits(paired_tags=_FISH_PAIRED_TAGS),
    "s3-pro-free": _ModelTraits(
        paired_tags=_FISH_PAIRED_TAGS, takes_low_latency=False, takes_prosody=False
    ),
    "s2.1-pro-free": _ModelTraits(takes_prosody=False),
    "drama-3": _ModelTraits(takes_directions=True, paired_tags=_FISH_PAIRED_TAGS),
}
# Every tag a model reads in pairs, which the scrubber keeps for a model that takes them.
PAIRED_TAGS: Final = tuple(
    dict.fromkeys(tag for traits in _TRAITS.values() for tag in traits.paired_tags)
)

# The only ``prosody.speed`` and ``prosody.volume`` the free models take.
_DEFAULT_PROSODY: Final = (1.0, 0.0)

# Maps a lowercase name to the Literal it stands for, so a lookup narrows the type
# without a cast.
_LATENCY_BY_NAME: Final[dict[str, FishLatency]] = {name: name for name in get_args(FishLatency)}


def chunk_length_hi(fish_base: str) -> int:
    """Return the highest ``chunk_length`` the Fish base accepts.

    Parameters
    ----------
    fish_base : str
        Fish origin. The cloud host is matched on the parsed hostname, so a
        path, a port, or a look-alike domain does not count as cloud.

    Returns
    -------
    int
        300 for the cloud API, 1000 for self-hosted fish-speech.
    """
    cloud_hi = TTS_RANGES.chunk_length[1]
    return cloud_hi if is_cloud_base(fish_base) else _CHUNK_LENGTH_SELF_HOSTED_HI


def normalize_tts_model(name: str) -> str:
    """Clean a TTS model id so it is safe to send as a header.

    Parameters
    ----------
    name : str
        A model id from a caller or the environment.

    Returns
    -------
    str
        The lowercase catalog id, the stripped id when it is a single printable
        token that Fish may know (a model newer than the catalog), or the
        default model when ``name`` is blank or could split a header. The result is
        ``str`` and not ``TtsModel`` because other ids pass through.
    """
    text = name.strip()
    # The id is a request header. A newline would split that header, and a
    # non-ASCII character makes the client refuse to send it.
    if not is_header_safe(text, token=True):
        return DEFAULT_TTS_MODEL
    key = text.lower()
    return key if key in _TRAITS else text


def takes_directions(model: str) -> bool:
    """Say whether a TTS model is directed in plain language, with paired tags around words.

    Parameters
    ----------
    model : str
        A model id. Compared after strip and lowercase.

    Returns
    -------
    bool
        True for ``drama-3``, which reads a long ``[direction]`` as written and tags such as
        ``<emphasis>``. False for the S models, whose cues are short and from a known list,
        and for a model the catalog does not list.

    Examples
    --------
    >>> takes_directions(" Drama-3 "), takes_directions("s2.1-pro")
    (True, False)
    """
    traits = _TRAITS.get(model.strip().lower())
    return traits is not None and traits.takes_directions


def takes_paired_tags(model: str) -> bool:
    """Say whether a TTS model reads tags such as ``<whisper>`` around the words they change.

    Parameters
    ----------
    model : str
        A model id. Compared after strip and lowercase.

    Returns
    -------
    bool
        True for ``s3-pro``, ``s3-pro-free`` and ``drama-3``. False for the older S models,
        and for a model the catalog does not list.

    Examples
    --------
    >>> takes_paired_tags(" S3-Pro "), takes_paired_tags("drama-3"), takes_paired_tags("s2.1-pro")
    (True, True, False)
    """
    traits = _TRAITS.get(model.strip().lower())
    return traits is not None and bool(traits.paired_tags)


def known_latency(name: str, default: FishLatency) -> FishLatency:
    """Accept ``low``, ``balanced``, or ``normal``. Anything else keeps ``default``.

    Parameters
    ----------
    name : str
        Caller or env latency. Compared after strip and lowercase.
    default : FishLatency
        Value returned when ``name`` is not one of the three Fish modes.

    Returns
    -------
    FishLatency
        A known latency, or ``default``.

    Examples
    --------
    >>> known_latency(" Balanced ", "normal")
    'balanced'
    >>> known_latency("turbo", "normal")
    'normal'
    """
    return _LATENCY_BY_NAME.get(name.strip().lower(), default)


def latency_for(model: str, latency: FishLatency) -> FishLatency:
    """Return the latency mode to send ``model``: ``balanced`` where ``low`` is not offered.

    Parameters
    ----------
    model : str
        A TTS model id. Compared after strip and lowercase.
    latency : FishLatency
        The configured or requested mode.

    Returns
    -------
    FishLatency
        ``latency``, except ``low`` on ``s3-pro-free``, which Fish does not offer it on,
        becomes ``balanced``, the next fastest. A model the catalog does not list keeps it.

    Examples
    --------
    >>> latency_for("s3-pro-free", "low"), latency_for("s3-pro", "low")
    ('balanced', 'low')
    """
    traits = _TRAITS.get(model.strip().lower())
    if latency == "low" and traits is not None and not traits.takes_low_latency:
        return "balanced"
    return latency


def prosody_for(model: str, speed: float, volume: float) -> tuple[float, float]:
    """Return the speed and volume to send ``model``: the defaults where Fish takes no others.

    Parameters
    ----------
    model : str
        A TTS model id. Compared after strip and lowercase.
    speed : float
        The configured or requested ``prosody.speed``.
    volume : float
        The configured or requested ``prosody.volume``, in dB.

    Returns
    -------
    tuple of float
        ``(speed, volume)``, except on ``s3-pro-free`` and ``s2.1-pro-free``, where it is
        ``(1.0, 0.0)``: Fish answers any other value there with an error and no audio. A
        model the catalog does not list keeps both.

    Examples
    --------
    >>> prosody_for("s3-pro-free", 1.2, 3.0), prosody_for("s3-pro", 1.2, 3.0)
    ((1.0, 0.0), (1.2, 3.0))
    """
    traits = _TRAITS.get(model.strip().lower())
    if traits is not None and not traits.takes_prosody:
        return _DEFAULT_PROSODY
    return speed, volume


_MP3_BITRATES: Final[dict[int, Literal[64, 128, 192]]] = {64: 64, 192: 192}


def known_mp3_bitrate(rate: int) -> Literal[64, 128, 192]:
    """Keep 64 and 192. Every other rate snaps to 128.

    Parameters
    ----------
    rate : int
        Requested MP3 bitrate.

    Returns
    -------
    Literal[64, 128, 192]
        A Fish-accepted MP3 bitrate.
    """
    return _MP3_BITRATES.get(rate, 128)


_OPUS_BITRATES: Final = frozenset({OPUS_AUTO, 24000, 32000, 48000, 64000})


def known_opus_bitrate(rate: int) -> int:
    """Keep -1000, 24000, 32000, 48000, or 64000. Anything else snaps to -1000.

    Parameters
    ----------
    rate : int
        Requested Opus bitrate. ``-1000`` means Fish chooses.

    Returns
    -------
    int
        A documented Opus bitrate, or ``-1000``.
    """
    if rate in _OPUS_BITRATES:
        return rate
    return OPUS_AUTO
