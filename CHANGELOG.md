# Changelog

What changed in each release, newest first. GitHub's generated notes on each
[release](https://github.com/kzndotsh/fish-audio-suite/releases) list every pull request;
this file says what matters to users. Add a section in the commit that changes the version.
The `.deb` installer ships a copy, as every Debian package must.

## 0.1.0 (pre-release)

- First pre-release of `fish-voice`. Versions before 1.0.0 are pre-releases, and any of
  them may change settings or behavior from the one before.
- Ships for Linux (x86_64 and arm64, as a `.tar.gz` and an AppImage), macOS (Apple
  silicon and Intel, as a `.zip`) and Windows (x86_64, as a `.zip`), each with Python and
  its audio libraries inside.
- Also ships installers: a `.deb` for Ubuntu 24.04 on x86_64, a `.pkg` for Apple silicon
  Macs and an `.msi` for Windows x86_64.
- The Intel macOS build has no Silero VAD; it uses the default WebRTC VAD.
- Needs a Fish Audio API key, a voice id and an LLM; see the
  [first run](https://github.com/kzndotsh/fish-audio-suite/blob/main/docs/INSTALL.md#first-run-with-a-downloaded-build).
  `fish-voice --version` names the build.
- The proxy, the kit and the voice library are not on PyPI yet; install them from the
  repository.
- Builds are not signed yet.
- Every download carries `THIRD_PARTY_NOTICES.txt` with the license of each bundled
  library, PortAudio and the Python runtime.
