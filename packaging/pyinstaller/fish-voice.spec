# PyInstaller spec for the fish-voice binary: a folder with the app, Python and every
# native library, zipped or tarred per platform by .github/workflows/package.yml.
# Build from the repo root: pyinstaller packaging/pyinstaller/fish-voice.spec
import glob
import importlib.util
import os
import sys

from PyInstaller.utils.hooks import (
    collect_all,
    collect_data_files,
    collect_submodules,
    copy_metadata,
)

HERE = os.path.dirname(os.path.abspath(SPEC))  # noqa: F821 - PyInstaller defines SPEC

datas = collect_data_files("fish_audio_suite_voice") + collect_data_files("textual")
# certifi's cacert.pem: every Fish and LLM connection checks the server against it.
datas += collect_data_files("certifi")
# The installed versions, which fish-voice --version and kit.__version__ read.
datas += copy_metadata("fish-audio-suite-voice") + copy_metadata("fish-audio-suite-kit")
binaries = []
# Imported lazily inside functions, so the import scan alone would miss them.
hiddenimports = [
    *collect_submodules("fish_audio_suite_voice"),
    *collect_submodules("fish_audio_suite_kit"),
    *collect_submodules("openrouter"),
    *collect_submodules("fishaudio"),
    *collect_submodules("textual"),
    # rich loads its per-Unicode-version width tables by name.
    *collect_submodules("rich"),
    "sounddevice",
    "webrtcvad",
    "pywebrtc_audio",
]
# Silero's model file and native library sit next to its module. A build without the
# silero extra (Intel macOS) has no pysilero_vad to collect.
if importlib.util.find_spec("pysilero_vad") is not None:
    silero = collect_all("pysilero_vad")
    datas += silero[0]
    binaries += silero[1]
    hiddenimports += silero[2]

runtime_hooks = []
if sys.platform.startswith("linux"):
    # The sounddevice wheel ships PortAudio on macOS and Windows but not on Linux.
    found = sorted(glob.glob("/usr/lib*/libportaudio.so.2*") + glob.glob("/usr/lib/*/libportaudio.so.2*"))
    if not found:
        raise SystemExit("libportaudio.so.2 not found: install PortAudio before building")
    binaries.append((found[0], "."))
    runtime_hooks.append(os.path.join(HERE, "rthook_portaudio.py"))

a = Analysis(  # noqa: F821
    [os.path.join(HERE, "entry.py")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    runtime_hooks=runtime_hooks,
    excludes=["tkinter"],
)
# PortAudio reaches PipeWire and PulseAudio through the host's ALSA plugins, which must
# match the host's own libasound. A bundled one would load the plugins against the wrong
# library, so ALSA comes from the system, as every desktop Linux has it.
a.binaries = [entry for entry in a.binaries if not os.path.basename(entry[0]).startswith("libasound")]
# Install records hold the install time and the build machine's wheel path, and nothing
# reads them at run time; METADATA, which --version reads, stays.
_INSTALL_RECORDS = {"RECORD", "INSTALLER", "REQUESTED", "direct_url.json", "uv_cache.json"}
a.datas = [
    entry
    for entry in a.datas
    if not (".dist-info" in entry[0] and os.path.basename(entry[0]) in _INSTALL_RECORDS)
]
pyz = PYZ(a.pure)  # noqa: F821
exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="fish-voice",
    console=True,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, upx=False, name="fish-voice")  # noqa: F821
