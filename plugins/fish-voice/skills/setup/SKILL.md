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

On Windows the MCP server and hooks also start through `sh`. Run `sh -c "echo ok"`. If it fails, tell
the user to install Git for Windows and add its `usr\bin` folder (usually
`C:\Program Files\Git\usr\bin`) to PATH, then restart Claude Code.

## 2. PortAudio

The daemon opens the microphone and speaker through PortAudio. Windows and macOS wheels bundle it;
on Linux it is a system package: `sudo apt install libportaudio2` (Debian, Ubuntu),
`sudo dnf install portaudio` (Fedora). On NixOS the plugin finds it through nix-ld: set `programs.nix-ld.enable = true`, add
`portaudio` to `programs.nix-ld.libraries`, and have `binutils` or `gcc` installed (Python finds the library
through `ld`), then rebuild and log in again so Claude Code sees `NIX_LD_LIBRARY_PATH`. Step 3
reports whether it loads.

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

Both may be left empty when `FISH_API_KEY` and `FISH_VOICE_ID` are in the environment or in
`daemon.env` in the daemon's config folder; the doctor reports either one that is still missing.
- **Listening** (`listen_mode`): `toggle` opens the microphone only when Claude asks you something;
  `always-on` makes the daemon keep listening in the background once it is armed: the hands-free
  mod arms it when it connects and when you press the talk key.
- **What Claude speaks** (`speak_mode`): `all` narrates and sums up, `final` reads the last answer
  of each turn aloud, `off` speaks only when asked.

After a change, run `/reload-plugins`. A daemon that is already running keeps its old key, voice and
listening mode: stop it with `sh "${CLAUDE_PLUGIN_ROOT}/scripts/fish-voice-daemon.sh" stop` and it
starts again on the next voice call.

## 4b. A key for a daemon Claude Code did not start (optional)

The plugin passes the key to a daemon that its MCP server starts. A daemon started any other way
(by hand, at login as a user service, or by the hands-free mod's setup) has no key, unless it can
read an env file. Offer to create one, `daemon.env` in `${XDG_CONFIG_HOME:-~/.config}/fish-voice`
(`%APPDATA%\fish-voice` on Windows), which the daemon reads on its own when it exists. Ask first, and skip this when the user
only uses the MCP tools.

The key is a secret, and everything in this conversation is kept in its transcript: the user's
messages, every command you run (a heredoc's body included), what the Write and Edit tools
write, and command output. So the key never passes through you:

- Do not ask the user to paste the key here. Never write it into a file or a command yourself,
  with a heredoc, `echo`, `printf` or the Write or Edit tool, and never put it in an argument.
- Never show the file or the key: no `cat`, `head`, `less`, `grep`, `source`, `env` or `printenv`.
- If the user pastes the key anyway, do not repeat it and do not write it into the file. Tell
  them it is now in this conversation's history, suggest they make a new key on fish.audio, and
  go on as below.

Create the file private, with both values left blank, and without touching one that already
exists (it may hold a key). Run this exactly as written: put nothing the user typed into it, not
even the voice id, since a quote in it would end the shell's string. On Windows, skip it: the
daemon reads `%APPDATA%\fish-voice\daemon.env`, not `~/.config`, so ask the user to create that
file themselves with the same two lines.

```sh
dir="${XDG_CONFIG_HOME:-$HOME/.config}/fish-voice"
umask 077 && mkdir -p "$dir"
[ -e "$dir/daemon.env" ] || printf 'FISH_API_KEY=\nFISH_VOICE_ID=\n' > "$dir/daemon.env"
```

`umask 077` already creates it as mode 600. Then tell the user to open that file in their own
editor, outside Claude Code, and paste the key after `FISH_API_KEY=` and their voice id after
`FISH_VOICE_ID=`. Do not open an editor for them. When they say it is done, check only the mode
(Linux and macOS), never the contents:
`stat -c %a "${XDG_CONFIG_HOME:-$HOME/.config}/fish-voice/daemon.env"` (`stat -f %Lp` on macOS)
must print `600`. The daemon refuses a file that group or others can read, and the doctor says so
with the `chmod` that fixes it. Run the doctor again (step 3): its `env file` line should pass,
and its `FISH_API_KEY` line says only `set` or `not set`, never the key. A running daemon does
not re-read the file: stop it as in step 4. On Windows the file is
`%APPDATA%\fish-voice\daemon.env`; Windows has no mode bits for the daemon to check, so tell
the user to keep it in their own profile folder.

To have the daemon up at login without a Claude Code session, offer the user service once the file
exists: `sh "${CLAUDE_PLUGIN_ROOT}/scripts/fish-voice-daemon.sh" service install --print` shows what
it would write, and the same command without `--print` installs it (systemd on Linux, launchd on
macOS; Windows is not supported yet). Stop a daemon that is already running first (step 4).
`service uninstall` removes it again. Only offer it when the user asks for a daemon that is
always there: the plugin starts one on the first voice call anyway.

## 5. Start and test

Call `voice_status`. If the daemon is not running, call `speak` with "Voice is ready." That starts
the daemon, using the plugin's settings. Then run
`sh "${CLAUDE_PLUGIN_ROOT}/scripts/fish-voice-daemon.sh" play ready` and ask the user whether
they heard the speech and the chime. If a tool reports an error, read it to the user: it names
the fix (a rejected key, no audio device). The daemon's log is `daemon.log` in
`$XDG_RUNTIME_DIR/fish-voice/`, or `~/.local/state/fish-voice/` when that is not set.

When both work, say what the user can do now: ask you something out loud, or switch to the
`voice` output style with `/output-style voice` for shorter, speakable replies.
