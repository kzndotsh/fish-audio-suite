# Changelog

What changed in each release, newest first. GitHub's generated notes on each
[release](https://github.com/kzndotsh/fish-audio-suite/releases) list every pull request;
this file says what matters to users. Add a section in the commit that changes the version.
The `.deb` installer ships a copy, as every Debian package must.

## 0.1.0 (pre-release)

- First pre-release of `fish-voice`. Versions before 1.0.0 are pre-releases, and any of
  them may change settings or behavior from the one before.
- Ships for Linux (x86_64 and arm64, as a `.tar.gz`, an AppImage and a `.deb`), macOS
  (Apple silicon and Intel, as a `.zip` and a `.pkg`) and Windows (x86_64, as a `.zip`
  and an `.msi`), each with Python and its audio libraries inside.
- The Intel macOS build has no Silero VAD; it uses the default WebRTC VAD.
- Builds are not signed yet.
