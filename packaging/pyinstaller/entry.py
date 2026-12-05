"""The ``fish-voice`` binary that PyInstaller builds.

With ``FISH_VOICE_SELFTEST=1`` it loads every native library the bundle needs and exits,
so CI can tell a binary that starts from one that is missing a library.
"""

import os
import sys


def _selftest() -> int:
    import importlib.resources

    import numpy
    import pywebrtc_audio
    import sounddevice
    import textual
    import webrtcvad

    import fish_audio_suite_voice

    webrtcvad.Vad(2)
    # A build without the silero extra (Intel macOS) says so; every other build must have it.
    silero_chunk = "not bundled"
    if os.environ.get("FISH_VOICE_SELFTEST_NO_SILERO") != "1":
        import pysilero_vad

        silero_chunk = f"{pysilero_vad.SileroVoiceActivityDetector().chunk_bytes()} bytes"
    assert pywebrtc_audio.AudioProcessor
    css = importlib.resources.files("fish_audio_suite_voice.cli") / "tui.tcss"
    assert css.is_file(), "tui.tcss is missing from the bundle"
    # What a session reaches only at run time: TLS with certifi's authorities, the HTTP/2
    # LLM client, the OpenRouter SDK, the Fish sockets, rich's width tables (loaded by
    # name) and the full-screen app.
    import certifi
    import httpx
    import openrouter
    import rich.cells
    import websockets.asyncio.client

    from fish_audio_suite_voice.asr.turn_stream import tls_context
    from fish_audio_suite_voice.cli.tui import VoiceApp

    assert os.path.isfile(certifi.where()), "certifi's cacert.pem is missing from the bundle"
    tls_context()
    httpx.AsyncClient(http2=True)
    assert openrouter.OpenRouter(api_key="selftest").chat  # loaded by name, offline
    assert websockets.asyncio.client.connect and VoiceApp
    assert rich.cells.cell_len("▸→…") == 3
    print("fish-voice", fish_audio_suite_voice.__name__, "ok")
    print("PortAudio", sounddevice.get_portaudio_version()[1])
    print("numpy", numpy.__version__, "textual", textual.__version__)
    print("silero chunk", silero_chunk)
    return 0


if __name__ == "__main__":
    if os.environ.get("FISH_VOICE_SELFTEST") == "1":
        sys.exit(_selftest())
    from fish_audio_suite_voice.cli.main import main

    sys.exit(main())
