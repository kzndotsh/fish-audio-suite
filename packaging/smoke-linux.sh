#!/usr/bin/env bash
# Start a Linux build in clean distro containers, each with only ALSA installed, as a
# desktop has it. There is no FUSE in a container, so the AppImage extracts itself and runs.
#
#   packaging/smoke-linux.sh <release dir> <target, such as linux-x86_64> <arch> <image>...
set -euo pipefail

RELEASE="$(cd "${1:?usage: packaging/smoke-linux.sh <release dir> <target> <arch> <image>...}" && pwd)"
TARGET="${2:?missing target}"
ARCH="${3:?missing arch}"
shift 3
for image in "$@"; do
  echo "::group::$image"
  docker run --rm -v "$RELEASE:/release:ro" -e TARGET="$TARGET" -e ARCH="$ARCH" "$image" sh -c '
    set -e
    if command -v apt-get >/dev/null; then apt-get update -qq && apt-get install -y -qq libasound2 >/dev/null
    elif command -v dnf >/dev/null; then dnf install -y -q alsa-lib >/dev/null
    elif command -v pacman >/dev/null; then pacman -Sy --noconfirm -q alsa-lib >/dev/null
    fi
    mkdir /app && tar -xzf "/release/fish-voice-$TARGET.tar.gz" -C /app
    FISH_VOICE_SELFTEST=1 /app/fish-voice/fish-voice
    /app/fish-voice/fish-voice --help >/dev/null
    cp "/release/fish-voice-$ARCH.AppImage" /tmp/fish-voice.AppImage && chmod +x /tmp/fish-voice.AppImage
    cd /tmp && APPIMAGE_EXTRACT_AND_RUN=1 FISH_VOICE_SELFTEST=1 ./fish-voice.AppImage
  '
  echo "::endgroup::"
done
