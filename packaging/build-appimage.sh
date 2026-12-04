#!/usr/bin/env bash
# Wrap a PyInstaller folder of fish-voice in an AppImage.
#
#   packaging/build-appimage.sh build/binary/dist/fish-voice build/binary/release
#
# Uses the static type-2 runtime, so the AppImage starts without libfuse2. Where
# there is no FUSE at all (containers), set APPIMAGE_EXTRACT_AND_RUN=1 to run it.
set -euo pipefail

APP="${1:?usage: packaging/build-appimage.sh <pyinstaller folder> <output folder>}"
OUT="${2:?usage: packaging/build-appimage.sh <pyinstaller folder> <output folder>}"
ARCH="$(uname -m)"
WORK="$(dirname "$APP")/../appimage"
APPDIR="$WORK/AppDir"
# Pinned tool and runtime, each checked against the SHA-256 GitHub publishes for it, so a
# replaced download cannot run in a release build. To update, take a new release's assets
# and their digests from the GitHub API (.assets[].digest).
TOOL_VERSION="1.9.1"
RUNTIME_VERSION="20251108"
case "$ARCH" in
  x86_64)
    TOOL_SHA256="ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0"
    RUNTIME_SHA256="2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d"
    ;;
  aarch64)
    TOOL_SHA256="f0837e7448a0c1e4e650a93bb3e85802546e60654ef287576f46c71c126a9158"
    RUNTIME_SHA256="00cbdfcf917cc6c0ff6d3347d59e0ca1f7f45a6df1a428a0d6d8a78664d87444"
    ;;
  *) echo "no pinned appimagetool for $ARCH" >&2; exit 2 ;;
esac
TOOL_URL="https://github.com/AppImage/appimagetool/releases/download/$TOOL_VERSION/appimagetool-$ARCH.AppImage"
RUNTIME_URL="https://github.com/AppImage/type2-runtime/releases/download/$RUNTIME_VERSION/runtime-$ARCH"

rm -rf "$WORK"
mkdir -p "$APPDIR/usr/lib"
cp -a "$APP" "$APPDIR/usr/lib/fish-voice"
cp packaging/linux/AppRun packaging/linux/fish-voice.desktop packaging/linux/fish-voice.svg "$APPDIR/"
chmod +x "$APPDIR/AppRun"

curl --fail --silent --show-error --location --retry 4 --retry-connrefused --connect-timeout 30 --output "$WORK/appimagetool" "$TOOL_URL"
curl --fail --silent --show-error --location --retry 4 --retry-connrefused --connect-timeout 30 --output "$WORK/runtime" "$RUNTIME_URL"
echo "$TOOL_SHA256  $WORK/appimagetool" | sha256sum --check --strict
echo "$RUNTIME_SHA256  $WORK/runtime" | sha256sum --check --strict
chmod +x "$WORK/appimagetool"
export ARCH
APPIMAGE_EXTRACT_AND_RUN=1 "$WORK/appimagetool" --no-appstream --runtime-file "$WORK/runtime" \
  "$APPDIR" "$OUT/fish-voice-$ARCH.AppImage"

APPIMAGE_EXTRACT_AND_RUN=1 FISH_VOICE_SELFTEST=1 "$OUT/fish-voice-$ARCH.AppImage"
