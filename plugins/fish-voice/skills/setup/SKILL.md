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

## 4b. A key for a daemon Claude Code did not start (optional)

The plugin passes the key to a daemon that its MCP server starts. A daemon started any other way
(by hand, at login as a user service, or by the hands-free mod's setup) has no key, unless it can
read an env file. Offer to write one, `~/.config/fish-voice/daemon.env` (`%APPDATA%\fish-voice` on
Windows), which the daemon reads on its own when it exists. Ask first, and skip this when the user
only uses the MCP tools.

The key is a secret: do not repeat it in your replies, and do not print it or the file with
`echo`, `printf`, `cat` or `grep`. Never put it in a command line argument. When the user gives
you the key and voice id, make the file private before the key goes into it, then fill it from a
heredoc (or the Write tool) so the key is not in a command's arguments:

```sh
mkdir -p ~/.config/fish-voice && umask 077
: > ~/.config/fish-voice/daemon.env && chmod 600 ~/.config/fish-voice/daemon.env
cat > ~/.config/fish-voice/daemon.env <<'EOF'
FISH_API_KEY=<the key>
FISH_VOICE_ID=<the voice id>
EOF
```

If the user would rather not paste the key into the conversation, create the file with only the
`FISH_API_KEY=` and `FISH_VOICE_ID=` names (same steps) and tell them to open it and fill in the
values. Then check only the mode, never the contents: `stat -c %a ~/.config/fish-voice/daemon.env`
(`stat -f %Lp` on macOS) must print `600`. The daemon refuses a file that group or others can
read, and the doctor says so with the `chmod` that fixes it. Run the doctor again (step 3): its
`env file` line should pass, and the key and voice lines should pass in a shell that has neither.
A running daemon does not re-read the file: stop it as in step 4.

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
