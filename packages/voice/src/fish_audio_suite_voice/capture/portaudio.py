"""PortAudio through ``sounddevice``: loaded when a stream opens, for the mic and the speaker alike.

``sounddevice`` is imported only when a device is opened, so the package imports on a machine
without the PortAudio C library, and a missing library becomes one error with install hints.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

from fish_audio_suite_kit import cut_at_control
from fish_audio_suite_voice.logutil.debug import debug

__all__ = [
    "PORTAUDIO_HINT",
    "AudioDeviceError",
    "PortAudioMissingError",
    "describe_stream",
    "load_sounddevice",
    "missing_portaudio",
    "open_audio",
    "parse_device",
    "pcm_stream_kwargs",
]

PORTAUDIO_HINT: Final = """sounddevice needs the PortAudio C library (the Python wheel does not ship it).
  Debian/Ubuntu: sudo apt install libportaudio2
  Fedora: sudo dnf install portaudio
  macOS: brew install portaudio
  NixOS: nix run .#fish-audio-suite-voice   # flake prefixes LD_LIBRARY_PATH
          or ./packages/voice/dev.sh"""

_MONO: Final = 1


def parse_device(raw: str | None) -> str | int | None:
    """Read a PortAudio device as ``FISH_VOICE_DEVICE`` or ``--device`` gives it.

    Parameters
    ----------
    raw : str or None
        A device number or a device name. None or blank is the host default.

    Returns
    -------
    str or int or None
        The number (``"3"`` and ``"3.0"`` are device 3), else the name, else None.

    Examples
    --------
    >>> parse_device(" 3 "), parse_device("1.0"), parse_device("USB Mic"), parse_device("")
    (3, 1, 'USB Mic', None)
    """
    if raw is None:
        return None
    # A control character, such as a newline left by an env file, is not part of a
    # PortAudio name. Kept, it would match no device and the mic would not open.
    text = cut_at_control(raw.strip()).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        # "1.0" is device 1. As a name it would match no device.
        try:
            value = float(text)
        except ValueError:
            return text
        if value.is_integer():
            return int(value)
        return text


class PortAudioMissingError(OSError):
    """sounddevice imported, but libportaudio is not on the loader path."""


class AudioDeviceError(PortAudioMissingError):
    """PortAudio loaded, but the microphone or speaker would not open.

    A subclass of ``PortAudioMissingError``, so the session ends with this message wherever
    a missing PortAudio already does, instead of a traceback.
    """


def open_audio[T](sd: Any, opening: Callable[[], T], device: str | int | None, role: str) -> T:
    """Run ``opening`` and turn a device failure into an ``AudioDeviceError``.

    Parameters
    ----------
    sd : module
        The loaded ``sounddevice`` module.
    opening : Callable
        Opens or starts the stream.
    device : str or int or None
        ``FISH_VOICE_DEVICE`` as parsed; None is the system default.
    role : str
        ``microphone`` or ``speaker``, for the message.

    Returns
    -------
    T
        What ``opening`` returns.

    Raises
    ------
    AudioDeviceError
        When PortAudio refuses the device: none connected, a bad name or number, or a
        format it cannot do.
    """
    # A bad device name is a ValueError; everything else PortAudio reports is its own type.
    errors: tuple[type[Exception], ...] = (getattr(sd, "PortAudioError", ValueError), ValueError)
    try:
        return opening()
    except errors as exc:
        which = "the default device" if device is None else f"device {device!r}"
        raise AudioDeviceError(
            f"cannot open the {role} ({which}): {exc}. Check that one is connected, or set "
            "FISH_VOICE_DEVICE to another device."
        ) from exc


def missing_portaudio() -> PortAudioMissingError:
    """Build the error raised when libportaudio is not loadable.

    Returns
    -------
    PortAudioMissingError
        Carrying ``PORTAUDIO_HINT``.
    """
    return PortAudioMissingError(PORTAUDIO_HINT)


def pcm_stream_kwargs(
    sample_rate: int, device: str | int | None, *, latency: str | None = None
) -> dict[str, Any]:
    """Return RawStream kwargs for mono int16 PCM, with a buffer size when ``latency`` is given.

    Parameters
    ----------
    sample_rate : int
        Samples per second.
    device : str or int or None
        The PortAudio device. None is the host default.
    latency : str or None, optional
        ``"low"`` or ``"high"``. None leaves PortAudio's default.

    Returns
    -------
    dict
        Keyword arguments for ``sounddevice.RawInputStream`` or ``RawOutputStream``.
    """
    kwargs: dict[str, Any] = {
        "samplerate": sample_rate,
        "channels": _MONO,
        "dtype": "int16",
        "device": device,
    }
    if latency is not None:
        kwargs["latency"] = latency
    return kwargs


def load_sounddevice() -> Any:
    """Import sounddevice, mapping a missing library to ``PortAudioMissingError``.

    Returns
    -------
    module
        The ``sounddevice`` module.

    Raises
    ------
    PortAudioMissingError
        When the PortAudio C library cannot be loaded.
    """
    try:
        import sounddevice as sd  # noqa: PLC0415 - loaded only when a device opens
    except OSError as exc:
        raise missing_portaudio() from exc
    return sd


def describe_stream(sd: Any, stream: Any, role: str) -> None:
    """Log the device a stream opened on, its audio system and its real buffer.

    Parameters
    ----------
    sd : module
        The loaded ``sounddevice`` module.
    stream : object
        The open stream.
    role : str
        ``microphone`` or ``speaker``.

    Notes
    -----
    The buffer PortAudio actually gave (``latency``) can differ from the one asked for,
    and on Linux the host API says whether audio goes through ALSA, PulseAudio or JACK.
    A device that cannot be described is logged as far as it can be.
    """
    try:
        index = stream.device if isinstance(stream.device, int) else stream.device[-1]
        info = sd.query_devices(index)
        host = sd.query_hostapis(info["hostapi"])["name"]
        name = info["name"]
    except Exception:  # noqa: BLE001 - a description must never stop the stream
        host = name = "?"
    latency = getattr(stream, "latency", None)
    if isinstance(latency, tuple | list):
        latency = latency[-1]
    debug(
        "audio.{} device={!r} hostapi={!r} rate={} latency={} blocksize={}",
        role,
        name,
        host,
        getattr(stream, "samplerate", "?"),
        f"{latency * 1000:.0f}ms" if isinstance(latency, float) else "?",
        getattr(stream, "blocksize", "?"),
    )
