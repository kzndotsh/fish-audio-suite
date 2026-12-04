# Changelog

The `.deb` ships this file, which Debian packages must include. Briefcase reads it from
next to `pyproject.toml`. Add a section when the app's version changes. The full notes for
each release are on its [GitHub release](https://github.com/kzndotsh/fish-audio-suite/releases).

## 0.1.0 (pre-release)

- First pre-release of `fish-voice`. Versions before 1.0.0 are pre-releases, and any of
  them may change settings or behavior from the one before.
- Ships for Linux (x86_64 and arm64, as a `.tar.gz`, an AppImage and a `.deb`), macOS
  (Apple silicon and Intel, as a `.zip` and a `.pkg`) and Windows (x86_64, as a `.zip`
  and an `.msi`), each with Python and its audio libraries inside.
- The Intel macOS build has no Silero VAD; it uses the default WebRTC VAD.
- Builds are not signed yet.
