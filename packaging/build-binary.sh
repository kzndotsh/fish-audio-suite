#!/usr/bin/env bash
# Build the fish-voice binary for this machine, test it, and pack it for a release.
#
#   packaging/build-binary.sh linux-x86_64
#
# Run from the repo root with uv on PATH. The name becomes part of each file name.
# Output goes to build/binary/release:
#   Linux:   fish-voice-<name>.tar.gz and fish-voice-<arch>.AppImage
#   macOS:   fish-voice-<name>.zip
#   Windows: fish-voice-<name>.zip
# The dependencies come from uv.lock, hash-checked, and the app from this checkout's wheels,
# or from the wheels in $WHEELS when it is set.
set -euo pipefail

NAME="${1:?usage: packaging/build-binary.sh <name, such as linux-x86_64>}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
PYINSTALLER_VERSION="6.22.3"
# The voice extras to bundle. pysilero-vad (silero) has no wheel for Intel macOS, so that
# build passes EXTRAS="cli tui" and uses the default WebRTC VAD only.
EXTRAS="${EXTRAS:-cli tui silero}"
WORK="build/binary"
# Reproducible: the same commit builds the same Linux archive, byte for byte. File times
# come from the commit, and a fixed hash seed fixes the order PyInstaller collects modules.
# In a CI container the checkout belongs to another user, which git refuses unless told
# this one folder is safe.
SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-$(git -c safe.directory="$PWD" log -1 --format=%ct)}"
export SOURCE_DATE_EPOCH PYTHONHASHSEED=0
OUT="$WORK/release"
rm -rf "$WORK"
mkdir -p "$OUT"

case "$(uname -s)" in
  Linux*) OS=linux ;;
  Darwin*) OS=macos ;;
  MINGW* | MSYS* | CYGWIN*) OS=windows ;;
  *) echo "unsupported OS: $(uname -s)" >&2; exit 2 ;;
esac

echo "::group::Wheels and locked dependencies"
if [ -n "${WHEELS:-}" ]; then
  # CI builds the wheels once and hands every job the same files.
  mkdir -p "$WORK/wheels"
  cp "$WHEELS"/fish_audio_suite_kit-*.whl "$WHEELS"/fish_audio_suite_voice-*.whl "$WORK/wheels/"
else
  uv build --package fish-audio-suite-kit --out-dir "$WORK/wheels"
  uv build --package fish-audio-suite-voice --out-dir "$WORK/wheels"
fi
extra_args=()
for extra in $EXTRAS; do extra_args+=(--extra "$extra"); done
# The dependencies come straight from uv.lock (--frozen), which checks each download against
# the lock's hash. The workspace members are left out here and installed from the wheels
# below, so the binary packs the same app files as every other build.
UV_PROJECT_ENVIRONMENT="$WORK/venv" uv sync --quiet --frozen --python "$PYTHON_VERSION" \
  --package fish-audio-suite-voice "${extra_args[@]}" --no-dev --no-install-workspace
if [ "$OS" = windows ]; then PY="$WORK/venv/Scripts/python.exe"; else PY="$WORK/venv/bin/python"; fi
uv pip install --quiet --python "$PY" --no-deps "$WORK"/wheels/*.whl
# Written now, while the environment holds only what ships, before the build tool is added.
"$PY" packaging/third_party_notices.py "$WORK/THIRD_PARTY_NOTICES.txt"
# The build tool alone is not in uv.lock: it never ships in the app.
uv pip install --quiet --python "$PY" "pyinstaller==$PYINSTALLER_VERSION"
echo "::endgroup::"

echo "::group::PyInstaller"
"$PY" -m PyInstaller --noconfirm --clean --log-level WARN \
  --distpath "$WORK/dist" --workpath "$WORK/pyinstaller" packaging/pyinstaller/fish-voice.spec
echo "::endgroup::"

APP="$WORK/dist/fish-voice"
# Next to the program in every archive and AppImage: its license and its dependencies'.
cp LICENSE "$WORK/THIRD_PARTY_NOTICES.txt" "$APP/"
BIN="$APP/fish-voice"
[ "$OS" = windows ] && BIN="$BIN.exe"
echo "::group::Self-test"
case " $EXTRAS " in *" silero "*) ;; *) export FISH_VOICE_SELFTEST_NO_SILERO=1 ;; esac
FISH_VOICE_SELFTEST=1 "$BIN"
"$BIN" --help >/dev/null
echo "::endgroup::"

case "$OS" in
  linux)
    tar --sort=name --mtime="@$SOURCE_DATE_EPOCH" --owner=0 --group=0 --numeric-owner \
      -C "$WORK/dist" -cf - fish-voice | gzip -n -9 > "$OUT/fish-voice-$NAME.tar.gz"
    packaging/build-appimage.sh "$APP" "$OUT"
    ;;
  macos)
    # ditto keeps the symlinks inside the bundled Python framework.
    ditto -c -k --keepParent "$APP" "$OUT/fish-voice-$NAME.zip"
    ;;
  windows)
    (cd "$WORK/dist" && 7z a -tzip -bso0 "../release/fish-voice-$NAME.zip" fish-voice)
    ;;
esac
ls -l "$OUT"
