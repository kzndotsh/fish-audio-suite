#!/usr/bin/env bash
# Wrap a PyInstaller folder of fish-voice in an AppImage.
#
#   packaging/build-appimage.sh build/binary/dist/fish-voice build/binary/release
#
# Uses appimagetool's static runtime, so the AppImage starts without libfuse2. Where
# there is no FUSE at all (containers), set APPIMAGE_EXTRACT_AND_RUN=1 to run it.
set -euo pipefail

APP="${1:?usage: packaging/build-appimage.sh <pyinstaller folder> <output folder>}"
OUT="${2:?usage: packaging/build-appimage.sh <pyinstaller folder> <output folder>}"
ARCH="$(uname -m)"
WORK="$(dirname "$APP")/../appimage"
APPDIR="$WORK/AppDir"
# appimagetool publishes only rolling builds, so this follows its latest one.
TOOL_URL="https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-$ARCH.AppImage"

rm -rf "$WORK"
mkdir -p "$APPDIR/usr/lib"
cp -a "$APP" "$APPDIR/usr/lib/fish-voice"
cp packaging/linux/AppRun packaging/linux/fish-voice.desktop packaging/linux/fish-voice.svg "$APPDIR/"
chmod +x "$APPDIR/AppRun"

curl --fail --silent --show-error --location --output "$WORK/appimagetool" "$TOOL_URL"
chmod +x "$WORK/appimagetool"
export ARCH
APPIMAGE_EXTRACT_AND_RUN=1 "$WORK/appimagetool" --no-appstream \
  "$APPDIR" "$OUT/fish-voice-$ARCH.AppImage"

APPIMAGE_EXTRACT_AND_RUN=1 FISH_VOICE_SELFTEST=1 "$OUT/fish-voice-$ARCH.AppImage"
