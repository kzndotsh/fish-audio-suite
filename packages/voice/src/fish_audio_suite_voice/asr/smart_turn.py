"""Smart Turn: a small local model that hears whether a speaker has finished their turn.

Pipecat's Smart Turn v3.2 (BSD-2-Clause, about 8 MB as int8 ONNX) takes the last 8 seconds
of a turn's audio and says how likely it is that the speaker is done. It hears intonation
and rhythm, not words, so it can judge a pause before anything is transcribed. It runs on
onnxruntime, from the ``turn`` extra, and is loaded on first use. The shadow end-of-turn
trial asks it as the ``smart-turn`` judge (``asr.shadow_judge``); nothing else does.

The model expects Whisper's log-mel features. They are computed here with numpy, as
``transformers.WhisperFeatureExtractor(chunk_length=8)`` computes them, so the model needs
no other library.
"""

from __future__ import annotations

import hashlib
import importlib
import shutil
import threading
import urllib.request
from functools import cache
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np
from numpy.typing import NDArray

from fish_audio_suite_voice.capture.pcm import SAMPLE_DTYPE, SAMPLE_RATE
from fish_audio_suite_voice.logutil.debug import debug

__all__ = [
    "MODEL_FILE",
    "MODEL_SHA256",
    "MODEL_URL",
    "AudioTurnJudge",
    "SmartTurn",
    "log_mel",
    "shared_smart_turn",
]

MODEL_FILE: Final = "smart-turn-v3.2-cpu.onnx"
# The fetched file must hash to this, so a changed or broken download is never loaded.
MODEL_SHA256: Final = "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"
MODEL_URL: Final = f"https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/{MODEL_FILE}"
# How long a stalled download may go without a byte before it fails.
_FETCH_TIMEOUT_S: Final = 30.0
# The model hears the last 8 s of the turn, zero-padded at the start when shorter.
_SECONDS: Final = 8
_SAMPLES: Final = _SECONDS * SAMPLE_RATE
# Whisper's front end.
_N_FFT: Final = 400
_HOP: Final = 160
_MELS: Final = 80
_MEL_FLOOR: Final = 1e-10
_DYNAMIC_RANGE: Final = 8.0
_NORM_EPS: Final = 1e-7
_FULL_SCALE: Final = 32768.0
# Slaney's mel scale: linear below 1 kHz, logarithmic above.
_LINEAR_HZ: Final = 1000.0
_MELS_PER_HZ: Final = 3.0 / 200.0
_LOG_STEP: Final = np.log(6.4) / 27.0


class AudioTurnJudge(Protocol):
    """Says how likely it is that a turn's audio so far is a finished turn."""

    def probability(self, pcm: bytes) -> float:
        """Return the chance, 0 to 1, that the speaker of ``pcm`` has finished.

        Parameters
        ----------
        pcm : bytes
            The whole turn so far, 16 kHz mono 16-bit.
        """
        ...


def _hz_to_mel(hz: NDArray[np.float64]) -> NDArray[np.float64]:
    log = _LINEAR_HZ * _MELS_PER_HZ + np.log(np.maximum(hz, _LINEAR_HZ) / _LINEAR_HZ) / _LOG_STEP
    return np.where(hz < _LINEAR_HZ, hz * _MELS_PER_HZ, log)


def _mel_to_hz(mel: NDArray[np.float64]) -> NDArray[np.float64]:
    edge = _LINEAR_HZ * _MELS_PER_HZ
    log = _LINEAR_HZ * np.exp(_LOG_STEP * (np.maximum(mel, edge) - edge))
    return np.where(mel < edge, mel / _MELS_PER_HZ, log)


@cache
def _mel_filters() -> NDArray[np.float64]:
    """Whisper's 80 triangular mel filters, Slaney-normalised, as (frequency bins, mels)."""
    fft_hz = np.linspace(0, SAMPLE_RATE / 2, _N_FFT // 2 + 1)
    edges = _mel_to_hz(np.linspace(0.0, float(_hz_to_mel(np.array(SAMPLE_RATE / 2))), _MELS + 2))
    widths = np.diff(edges)
    slopes = edges[None, :] - fft_hz[:, None]
    down = -slopes[:, :-2] / widths[:-1]
    up = slopes[:, 2:] / widths[1:]
    filters = np.maximum(0.0, np.minimum(down, up))
    return filters * (2.0 / (edges[2:] - edges[:-2]))


def log_mel(pcm: bytes) -> NDArray[np.float32]:
    """Return the model's input for one turn: (1, 80, 800) Whisper log-mel features.

    Parameters
    ----------
    pcm : bytes
        The turn so far, 16 kHz mono 16-bit. Only its last 8 s are heard.

    Returns
    -------
    numpy.ndarray
        Float32 features of the last 8 s, with silence padded in front of a shorter turn.
    """
    audio = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype=SAMPLE_DTYPE)[-_SAMPLES:]
    audio = np.pad(audio.astype(np.float64) / _FULL_SCALE, (_SAMPLES - audio.size, 0))
    audio = (audio - audio.mean()) / np.sqrt(audio.var() + _NORM_EPS)
    padded = np.pad(audio, _N_FFT // 2, mode="reflect")
    starts = np.arange(0, padded.size - _N_FFT + 1, _HOP)
    window = np.hanning(_N_FFT + 1)[:-1]  # periodic
    frames = padded[starts[:, None] + np.arange(_N_FFT)] * window
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    mel = np.log10(np.maximum(power @ _mel_filters(), _MEL_FLOOR)).T[:, :-1]
    mel = np.maximum(mel, mel.max() - _DYNAMIC_RANGE)
    return ((mel + 4.0) / 4.0).astype(np.float32)[None]


def _fetched(folder: Path) -> Path:
    """Return the model in ``folder``, fetching it from Hugging Face the first time."""
    path = folder / MODEL_FILE
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        debug("turn.model fetching {} once", MODEL_URL)
        partial = path.with_suffix(".part")
        with (
            urllib.request.urlopen(MODEL_URL, timeout=_FETCH_TIMEOUT_S) as response,
            partial.open("wb") as out,
        ):
            shutil.copyfileobj(response, out)
        digest = hashlib.sha256(partial.read_bytes()).hexdigest()
        if digest != MODEL_SHA256:
            partial.unlink()
            msg = f"the Smart Turn model from {MODEL_URL} does not match its checksum"
            raise RuntimeError(msg)
        partial.replace(path)
    return path


class SmartTurn:
    """Smart Turn v3.2 on onnxruntime, loaded on the first judgement.

    Parameters
    ----------
    path : Path or None, optional
        The ONNX file, ``~`` expanded. None fetches it into ``cache`` the first time.
    cache : Path or None, optional
        The folder for a fetched model, ``~`` expanded. None is ``~/.cache/fish-audio-suite``.

    Raises
    ------
    RuntimeError
        On the first judgement, when onnxruntime is not installed.
    """

    def __init__(self, path: Path | None = None, cache: Path | None = None) -> None:
        self._path = path.expanduser() if path is not None else None
        self._cache = (cache or Path("~/.cache/fish-audio-suite")).expanduser()
        self._session: Any = None
        self._lock = threading.Lock()

    def load(self) -> None:
        """Open the model, if it is not open yet. Safe to call from several threads.

        Raises
        ------
        RuntimeError
            When onnxruntime is not installed, or a fetched model fails its checksum.
        """
        with self._lock:
            if self._session is not None:
                return
            path = self._path or _fetched(self._cache)
            try:
                ort: Any = importlib.import_module("onnxruntime")  # optional, on first use
            except ImportError as exc:
                msg = "the smart-turn judge needs onnxruntime: install fish-audio-suite-voice[turn]"
                raise RuntimeError(msg) from exc
            options = ort.SessionOptions()
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.inter_op_num_threads = 1
            # One core is enough (about 50 ms a check) and leaves the rest to the audio.
            options.intra_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(str(path), sess_options=options)

    def probability(self, pcm: bytes) -> float:
        """Return the chance that the speaker of ``pcm`` has finished their turn.

        Parameters
        ----------
        pcm : bytes
            The whole turn so far, 16 kHz mono 16-bit.

        Returns
        -------
        float
            0 to 1. Above 0.5 the model calls the turn finished.
        """
        self.load()
        out = self._session.run(None, {"input_features": log_mel(pcm)})
        return float(np.asarray(out[0]).reshape(-1)[0])


@cache
def shared_smart_turn(path: str = "", cache: str = "") -> SmartTurn:
    """Return the process's one Smart Turn model for these settings, loaded once.

    Parameters
    ----------
    path : str, optional
        The ONNX file (``ShadowTune.smart_turn_model``). Empty fetches it into ``cache``.
    cache : str, optional
        The folder for a fetched model. Empty is ``~/.cache/fish-audio-suite``.

    Returns
    -------
    SmartTurn
        Not loaded yet until its first judgement.
    """
    return SmartTurn(Path(path) if path else None, Path(cache) if cache else None)
