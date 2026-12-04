"""The ``fish-voice`` binary that PyInstaller builds.

With ``FISH_VOICE_SELFTEST=1`` it loads every native library the bundle needs and exits,
so CI can tell a binary that starts from one that is missing a library.
"""

import os
import sys


def _selftest() -> int:
    import importlib.resources

    import numpy
    import pysilero_vad
    import pywebrtc_audio
    import sounddevice
    import textual
    import webrtcvad

    import fish_audio_suite_voice

    webrtcvad.Vad(2)
    silero = pysilero_vad.SileroVoiceActivityDetector()
    assert pywebrtc_audio.AudioProcessor
    css = importlib.resources.files("fish_audio_suite_voice.cli") / "tui.tcss"
    assert css.is_file(), "tui.tcss is missing from the bundle"
    print("fish-voice", fish_audio_suite_voice.__name__, "ok")
    print("PortAudio", sounddevice.get_portaudio_version()[1])
    print("numpy", numpy.__version__, "textual", textual.__version__)
    print("silero chunk", silero.chunk_bytes(), "bytes")
    return 0


if __name__ == "__main__":
    if os.environ.get("FISH_VOICE_SELFTEST") == "1":
        sys.exit(_selftest())
    from fish_audio_suite_voice.cli.main import main

    sys.exit(main())
