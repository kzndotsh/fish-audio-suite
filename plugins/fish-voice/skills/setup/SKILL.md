---
name: setup
description: Set up the fish-voice plugin on this machine: check uv and PortAudio, run the doctor, explain the key and voice settings, start the voice daemon and test it.
disable-model-invocation: true
---

# Set up fish-voice

Walk the user through these steps in order. Run each check yourself and stop at the first thing
that needs the user. Keep it short.

## 1. uv

The plugin's MCP server and hooks run through `uvx`. Run `uv --version`. If it is missing, tell the
user to install it (`curl -LsSf https://astral.sh/uv/install.sh | sh`, `brew install uv`, or
`winget install astral-sh.uv`), then restart Claude Code. Do not run an installer for them.

## 2. PortAudio

The daemon opens the microphone and speaker through PortAudio. Windows and macOS wheels bundle it;
on Linux it is a system package: `sudo apt install libportaudio2` (Debian, Ubuntu),
`sudo dnf install portaudio` (Fedora). Step 3 reports whether it loads.

## 3. The doctor

Run:

```sh
sh "${CLAUDE_PLUGIN_ROOT}/scripts/fish-voice-daemon.sh" doctor
```

The first run downloads and builds the daemon, which takes a minute. Read the `fix:` line under
each `FAIL`. Two lines can fail here and still be fine: `FISH_API_KEY` and `voice id` read this
shell's environment, but the plugin passes its saved settings to the daemon itself (step 4).

## 4. The key and the voice

The plugin asks for these when it is enabled, and `/plugin` (Installed, fish-voice, Configure
options) changes them later:

- **Fish Audio API key** (`fish_api_key`): from fish.audio. It is stored in the system credential
  store, not in settings.json, and is used for speech and for speech to text.
- **Fish voice id** (`voice_id`): the reference id of the voice, the last part of its URL on
  fish.audio.
- **Listening** (`listen_mode`): `toggle` opens the microphone only when Claude asks you something;
  `always-on` makes the daemon keep listening in the background once it is armed: the hands-free
  mod arms it when it connects and when you press the talk key.
- **What Claude speaks** (`speak_mode`): `all` narrates and sums up, `final` reads the last answer
  of each turn aloud, `off` speaks only when asked.

After a change, run `/reload-plugins`. A daemon that is already running keeps its old key, voice and
listening mode: stop it with `sh "${CLAUDE_PLUGIN_ROOT}/scripts/fish-voice-daemon.sh" stop` and it
starts again on the next voice call.

## 5. Start and test

Call `voice_status`. If the daemon is not running, call `speak` with "Voice is ready." That starts
the daemon, using the plugin's settings. Then run
`sh "${CLAUDE_PLUGIN_ROOT}/scripts/fish-voice-daemon.sh" play ready` and ask the user whether
they heard the speech and the chime. If a tool reports an error, read it to the user: it names
the fix (a rejected key, no audio device). The daemon's log is `daemon.log` in
`$XDG_RUNTIME_DIR/fish-voice/`, or `~/.local/state/fish-voice/` when that is not set.

When both work, say what the user can do now: ask you something out loud, or switch to the
`voice` output style with `/output-style voice` for shorter, speakable replies.
