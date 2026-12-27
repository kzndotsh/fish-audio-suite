# Changelog

What changed in each release, newest first. GitHub's generated notes on each
[release](https://github.com/kzndotsh/fish-audio-suite/releases) list every pull request;
this file says what matters to users. Add a section in the commit that changes the version.
The `.deb` installer ships a copy, as every Debian package must.



## 0.3.0 (pre-release)

### Breaking changes

- kit's public API is trimmed to what proxy and voice import (#168).
- The Nix module is renamed to `nixosModules.proxy`, and the flake adds an overlay (#157).

### Added

- A new package, `fish-audio-suite-daemon`: a per-user voice daemon (`fish-voice-daemon`) served over authenticated loopback HTTP, with an MCP server (`fish-voice-mcp`). `fish-voice-daemon doctor` checks the setup, `tail` prints what you say, and `service install` starts the daemon at login (systemd or launchd). It reads `FISH_*` values from a user-only `daemon.env`.
- The `fish-voice` Claude Code plugin, listed in this repo's marketplace: speech and listening tools, a setup skill, a `voice` output style, and an opt-in hands-free mod with `/fish listen`, `/fish mute` and `/fish quit`.
- voice: a headless `VoiceEngine` (listen, speak, stop) that the daemon runs on.
- voice: the TUI shows cues, and drama-3 is taught pauses (#172).
- voice: `FISH_VOICE_UNPROCESSED_TURN_AUDIO` sends Fish realtime speech recognition and the turn judges the mic before gain and noise suppression, keeping the processed mic for the gates (off by default).
- voice: the shadow end-of-turn trial adds a `smart-turn` judge, Pipecat's Smart Turn v3.2 audio model run on this machine with no key (the new `turn` extra). It only logs; turns end as before.

### Changed

- voice: recognition and speech stream by default, the reply starts early, and the cooldown is 0.3 s (#166).
- Follows Fish's December API docs changes (#167).

### Fixed

- Barge-in keeps 0.6 s of audio from before the speech that trips it, however many frames `FISH_VOICE_BARGE_FRAMES` counts, so the first words of an interruption aren't clipped.
- daemon: `start`, which the plugin's hooks run, restarts a daemon still running old code after a plugin update or a branch switch in a `FISH_VOICE_SOURCE` checkout. `/v1/status` reports the code's `build`.
- voice: a Fish speech socket that drops mid-reply is resumed instead of cutting the reply.
- voice: a turn Fish goes silent on now ends.
- voice: Ctrl+C no longer hangs while waiting for a TTS turn (#169).
- voice: an empty LLM reply shows in the transcript, and a token cap names the reasoning setting (#165).
- voice: `FISH_ASR_LANGUAGE` reaches Fish's realtime speech to text (#164).
- `s3-pro-free` and `s2.1-pro-free` with `FISH_SPEED`, `FISH_VOLUME` or a request `speed` speak at the defaults instead of failing: Fish now refuses any other value on its free models.
- Text that is only `<|speaker:0|>`-style tokens is treated as silence, since Fish now answers it with an error.


## 0.2.0 (pre-release)

### Changed

- `fish-voice` now asks Fish for `FISH_LATENCY=balanced` by default. On s3-pro, `normal`
  held back all audio until the first chunk was spoken.
- A call now sounds like a VoIP call on the speaker, with a light call character
  (`FISH_VOICE_CALL_CHARACTER`, `auto` by default). Set it to `off` to hear the voice
  unchanged.
- Barge-in no longer lowers the reply's volume by default. Set
  `FISH_VOICE_BARGE_DUCK_DB` (try 6) to get the dip back. It now fades instead of jumping.
- The session starts at once: the OpenRouter model is checked in the background.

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
