# Changelog

What changed in each release, newest first. GitHub's generated notes on each
[release](https://github.com/kzndotsh/fish-audio-suite/releases) list every pull request;
this file says what matters to users. Add a section in the commit that changes the version.
The `.deb` installer ships a copy, as every Debian package must.


## 0.2.0 (pre-release)

### Changed

- `fish-voice` now asks Fish for `FISH_LATENCY=balanced` by default. On s3-pro, `normal`
  held back all audio until the first chunk was spoken.
- A call now sounds like a VoIP call on the speaker, with a light call character
  (`FISH_VOICE_CALL_CHARACTER`, `auto` by default). Set it to `off` to hear the voice
  unchanged.
- Barge-in no longer lowers the reply's volume by default. Set
  `FISH_VOICE_BARGE_DUCK_DB` (try 6) to get the dip back. It now fades instead of jumping.

### Added

- `FISH_VOICE_HEAR_TONE=1`, experimental: the model is told how you sounded, such as
  laughing or sighing, on the realtime recogniser as well as the batch one.
- `FISH_VOICE_ROOM_TONE=1`: a quiet bed of room sound under the whole call, so the line
  never goes dead between replies.
- `FISH_VOICE_EAGER_TTS=1`: with `FISH_VOICE_EAGER_EOT_THRESHOLD` set, the early reply is
  also spoken, held until the turn is confirmed. `FISH_VOICE_EAGER_PLAY=1`, experimental,
  plays it at once and cuts it if you carry on.
- With `--debug`, the log now says why speech it heard was not answered.
- `FISH_VOICE_LOG_DIR` also writes a JSON log of each run, with per-turn timings, stalls
  and resource use. `scripts/turn_report.py` compares turn handoff across runs.
- A watchdog writes every stack to a file when the app hangs for 10 seconds.
- drama-3 replies use short two-to-four-word directions, such as `[soft, casual]`.
- Nix users get a dev shell (`nix develop`).

### Fixed

- Short answers from a loud voice ("yeah", "like what") are heard instead of being taken
  for a knock on the desk.
- The installers are named like the binaries.

### Faster

- The OpenRouter model check runs in the background, so the session starts at once.

### Removed

- The Nix flake no longer builds for Intel macOS, which nixpkgs no longer supports. The
  Intel macOS download is unchanged.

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
