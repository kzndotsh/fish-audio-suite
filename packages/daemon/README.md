# fish-audio-suite-daemon

A per-user voice daemon for Claude Code. One process owns the mic and the speaker through a single `VoiceEngine`, and many Claude Code sessions share it over local HTTP.

Part of [fish-audio-suite](../../README.md). Unofficial.

The daemon has no LLM and no screen. A session asks it to speak, to listen, or to do both, and the daemon serializes them on the one mic. It uses Fish for speech and for speech to text (no Whisper). Its runtime code is the standard library plus the [voice](../voice/README.md) package.

```bash
export FISH_API_KEY=...
export FISH_VOICE_ID=...
uv run --package fish-audio-suite-daemon fish-voice-daemon doctor
uv run --package fish-audio-suite-daemon fish-voice-daemon start
uv run --package fish-audio-suite-daemon fish-voice-daemon say "Tests are green."
uv run --package fish-audio-suite-daemon fish-voice-daemon stop
```

## Discovery and auth

The daemon binds `127.0.0.1` on a free port and writes `daemon.json` (`protocol`, `port`, `token`, `pid`, `started_at`) into a folder only you can open (mode 0700; the file is 0600):

| Where | Folder |
| --- | --- |
| `$XDG_RUNTIME_DIR` is set | `$XDG_RUNTIME_DIR/fish-voice/` |
| otherwise | `$XDG_STATE_HOME/fish-voice/`, or `~/.local/state/fish-voice/` (`%LOCALAPPDATA%\fish-voice` on Windows) |

The daemon and `start` refuse a folder that another user owns or that is a symbolic link, and `stop` and `DaemonClient.from_state` also refuse one other users can open (`unsafe_state`). The file is removed on a clean exit. `serve` refuses to run when a state file points at a daemon that answers `/v1/status`, and `start` leaves that daemon running unless it runs other code (see `start` below); a stale file is replaced.

Every request needs `Authorization: Bearer <token>`, compared in constant time. A request that carries an `Origin` header, or a `Host` other than `127.0.0.1:<port>` or `localhost:<port>`, is refused with 403 before the token is looked at, which keeps browsers and DNS-rebinding pages out. Bodies are limited to 1 MiB (413). Unknown routes are 404, a wrong method (`GET`, `POST`, `PUT`, `PATCH`, `DELETE` or `OPTIONS`) 405, bad JSON or a bad field 400; other verbs, such as `HEAD`, are 501.

## HTTP API

JSON in and out. Protocol version `1` (`PROTOCOL`), returned by `/v1/status`. An error is `{"error": code, "message": text, "fatal": bool}`.

| Method | Path | Body | Returns |
| --- | --- | --- | --- |
| `GET` | `/v1/status` | | `state` (`idle`, `listening`, `speaking`, `muted`), `listen_mode`, `armed`, `muted`, `voice_id`, `floor`, `mods`, `protocol`, `version`, `build` (the version plus a hash of the daemon, voice and kit source as the daemon started), `pid` |
| `POST` | `/v1/speak` | `text`, `session?`, `wait?` (default true), `final?` (default false), `unless_mod?` (default false) | `completed`, `heard`, `interrupted_by` (`barge_in`, `stop`, null), `error`. With `wait: false`: 202 `{"accepted": true}` at once, and a `speak_done` event later. `final` is the end-of-turn reading of a session's answer: it is skipped, with `skipped: true`, when that `session` called `speak` or `converse` since its last final speech, or since a `stop`, or when its hands-free mod speaks every reply (`/v1/mod`). `unless_mod` skips the speech, also with `skipped: true`, when that mod does (the MCP `speak` tool asks for it) |
| `POST` | `/v1/speak/stream` | `session`, `stream`, `text?`, `end?` (default false) | 202 `{"accepted": true, "active": bool}` at once. Speaks a reply as it is written: the first piece with a new `stream` name opens a stream, more pieces add to it, `end` closes it, and the engine starts after the first sentence and speaks what was sent to the end. `active: false` means the stream had already ended (it closed, `stop` cut it off, or it was idle for 60 s) and the piece was dropped, so the client can stop sending. Streams speak one after another in the order they opened, and the words that cut one off are heard before the next speaks. The engine is kept for that listen, so another session's `speak` or `converse` cannot come in between and drop the words. At most 8 streams are open (429). A stream counts as the session speaking this turn |
| `POST` | `/v1/mod` | `session`, `attached`, `speak_mode?` (`all`, `final`, `off`), `aliases?` (a list of ids) | `attached`, `speak_mode`. A hands-free mod says it is attached to a session; the note lasts 120 s, so the mod repeats it while it runs. `aliases` are later ids of the mod's conversation (after a `/resume` or `/clear`, hooks name the one now bound while the mod keeps its first): a `/v1/working` or `/v1/stop` naming one is taken as the mod's session, so holding phrases and Esc reach it; at most 8, gone with the note. Only `speak_mode: all` makes the end-of-turn reading and `unless_mod` speech stay quiet for that session. `/v1/status` lists the sessions in `mods` |
| `POST` | `/v1/listen` | `session?`, `timeout_s?` | `{"text", "duration_s"}`, or `{"text": null}` for nothing heard. `{"text": null, "muted": true}` at once when muted |
| `POST` | `/v1/converse` | `text`, `session?`, `listen?` (default true), `timeout_s?` | `{"speak": ..., "listen": ...}`. After a barge-in the listen starts from the speech that interrupted. `listen` is null when it was off, or the speech was stopped or failed |
| `POST` | `/v1/play` | `sound` | 202 `{"accepted": true}` at once. Plays an earcon (`ready`, `done`, `attention` or `error`) through the engine, so the echo canceller hears it. It is dropped while a `speak`, `listen` or `converse` runs, and when anything else keeps the engine busy for more than 1.5 s. Another sound is a 400 |
| `POST` | `/v1/stop` | `session?` | Ends the speech or listen in progress, and a toggle listen. An always-on loop stays armed. With `session` it ends only that session's calls and speech streams (including its audible speech), and a toggle listen only when that session holds the floor; other sessions' running and queued speech is left alone. Without it, everything |
| `POST` | `/v1/mute` | `muted` | Muted means no listening: a listen in progress ends, a toggle `arm` is disarmed, `listen` returns null at once, the always-on loop pauses. Only listening stops: speech, including what other sessions have queued, carries on |
| `POST` | `/v1/working` | `session`, `tool?`, `input?` (an object: `file_path`, `command`, `pattern`, `query`, `url`, `description`), `done?` (default false), `at?` (epoch seconds the hook started), `tool_id?` (pairs a tool's start and end), `finished?` (default false: the tool ended, from `PostToolUse`) | `holding`: whether holding phrases may be said for the session's turn. What Claude is doing, from the plugin's `PreToolUse` hook (`tool`) and `Stop` hook (`done`). While a tool runs (from its `PreToolUse` to its `PostToolUse`) and nothing has been said or heard for 4 s, the daemon speaks a short phrase that names the work ("One sec, reading engine.py."), then again after 30 and 60 s more of silence ("Still running the tests."), never the same wording twice in a row. Claude writing between tools is not a wait, and Claude's reply opening (`speak/stream`) stops a phrase. `FISH_VOICE_HOLDING_FIRST_S` and `FISH_VOICE_HOLDING_NEXT_S` (in `daemon.env`) change the 4 and 30 s. `FISH_VOICE_HOLDING_PHRASES=off` turns them off for every session, whatever the plugin's `holding_phrases` says. Only for a session whose hands-free mod is attached and speaks (`speak_mode` not `off`). A hook's `session` that is one of a mod's `aliases` (`/v1/mod`) is that mod's; one that names no mod stands for the one speaking mod when exactly one is attached, for a mod too old to send aliases. A phrase does not count as the session speaking, so it never skips the end-of-turn reading, and it does not take the floor. `done`, or a `/v1/stop` for the session, ends the turn's phrases, and stops one being said. A turn says at most three. Hooks run in the background, so with `at` a tool that started before the turn ended starts nothing, and an end from before the turn's latest tool ends nothing; a turn with no tool for 10 minutes ends on its own. Words said over a phrase are listened for and sent as an `utterance` with `barge_in`, as for a streamed reply. The voice plugin's own tools get none |
| `POST` | `/v1/voice` | `voice_id` | The voice in effect |
| `POST` | `/v1/listen-mode` | `mode` (`toggle`, `always-on`) | `listen_mode` in effect and `armed`. Switches the mode without a restart and ends the background listen the old mode had running; it never arms, so `arm` afterwards to start the always-on loop. A bad `mode` is a 400 |
| `POST` | `/v1/floor` | `session` | The floor holder |
| `POST` | `/v1/arm`, `/v1/disarm` | `timeout_s?` (arm, toggle mode) | See below |
| `POST` | `/v1/shutdown` | | The daemon exits after replying |
| `GET` | `/v1/events` | | A Server-Sent Events stream |
| `GET` | `/v1/events/poll` | query `after?`, `timeout_s?` (default 20, at most 25) | `{"events": [...], "seq", "lost"}`. For a client that cannot hold a stream open (a Claude Code mod, whose `fetch` returns only when the body is complete). Without `after` it returns at once with the latest `seq`, to start a cursor. With it, it returns the events after that `seq`, oldest first, waiting up to `timeout_s` when there are none (an `after` past the latest `seq`, from an earlier daemon, returns at once). The daemon keeps the last 512 events; `lost` counts any that fell out of that window since `after` |

**Code said as words.** Text from `speak`, `converse` and `speak/stream`, and the holding phrases of `/v1/working`, has its paths, file names, code names, flags and `NAME=value` settings said the way a person reads them aloud before Fish gets it: `hooks/lib/speech.js` is "hooks slash lib slash speech dot J S", a path of more than three parts is its file and folder ("service dot pie, in fish audio suite daemon"), `speak_stream()` is "speak stream", `--dry-run` is "dash dash dry run", `FISH_VOICE_VAD=2` is "fish voice VAD equals 2". Prose is left alone (`and/or`, `e.g.`, `well-known`, `3.12`, `12/13/2026`), as are links, Fish cues, tags and fenced code. A stream holds a piece's last token until the next piece, so a path cut across two pieces is still said whole. `heard` reports the words as spoken.

**Floor.** Utterances heard in the background are addressed to the floor holder. The holder is the last session that claimed it with `/v1/floor`, or called `speak`, `listen` or `converse` with a `session`. A call without a `session` leaves it alone.

**Listen modes** (`listen_mode` in the config). With `toggle` (default), `arm` starts one background listen (the press of a talk key) and publishes its utterance as an `utterance` event; a second `arm` while listening stops it (`toggled_off: true`), muting ends it, and arming while muted is a 409. Its `timeout_s` counts time paused for a foreground call; `always-on` ignores `timeout_s`. With `always-on`, `arm` starts a loop that listens continuously, publishes every utterance, pauses while muted or while a `speak`, `listen` or `converse` runs, and ends on `disarm`. A foreground call takes the mic from a background listen at once.

**Errors from Fish.** A `RecognitionError` is a 502 with `error: "recognition_failed"` and `fatal: false` (the network, a Fish outage: listen again). A refused API key is also a 502, with `error: "fish_key_rejected"` and `fatal: true`: fix the key first. 502 is used for both, so a 401 only ever means the daemon's own token. No audio device or PortAudio is a 503 `audio_unavailable`. In the background loop these arrive as `error` events; a fatal one ends the loop, and the always-on loop retries a `recognition_failed` after 1 s, doubling the wait up to 30 s while failures repeat.

**Events.** `GET /v1/events` sends `event: <type>` and `data: <json>` frames, starting with `hello`, and a `: keepalive` comment every 15 s. Every event has `type`, `seq` and `at` (epoch seconds), except two that belong to one client rather than to the daemon's sequence: `hello` has neither `seq` nor `at`, and `overflow` has no `seq`:

| `type` | Fields |
| --- | --- |
| `hello` | `protocol` |
| `state` | `state` |
| `utterance` | `text`, `duration_s`, `session` (the floor holder), and `barge_in`: true for the words that cut a streamed speech off, which the daemon listens for itself because no `converse` call is waiting for them (addressed to the session whose speech it was) |
| `speak_done` | `completed`, `heard`, `interrupted_by`, `error`, `session` (the session that spoke, or the floor holder when it named none) |
| `barge_in` | `heard`, `session` |
| `holding` | `session`, `text`: a holding phrase was heard (`/v1/working`), as written, before its code was put into words |
| `resumed` | `session`: a barge-in on streamed speech held no words (a key click, a cough), only a backchannel ("mm-hmm"), or failed recognition, so the rest of the reply is spoken again and the stream goes on |
| `listening`, `speaking` | (from the engine) |
| `interim` | `text`, while the user is still speaking, when the recogniser streams |
| `dropped` | `reason`, `chars`: speech heard and not answered |
| `muted`, `armed`, `floor`, `voice` | the new value, and `listen_mode` for `armed` |
| `listen_mode` | the mode now in effect |
| `error` | `code`, `message`, `fatal?` |
| `overflow` | `dropped`: this client was too slow and missed that many events |

Each client has a queue of 256 events; when it is full the oldest is dropped. A client that stops reading for 30 s is disconnected, as is one that takes longer than that to send a request.

## Config

`daemon.toml` in `$XDG_CONFIG_HOME/fish-voice/` (`~/.config/fish-voice/`; `%APPDATA%\fish-voice` on Windows). Every key is optional and an unknown key is an error:

```toml
listen_mode = "toggle"   # or "always-on"
voice_id = "your-fish-reference-id"   # used when FISH_VOICE_ID is not set
idle_exit_s = 0          # exit after this many idle seconds; 0 never exits
env_file = "~/.config/fish-voice/daemon.env"   # FISH_* values to load; see below
```

The Fish key, base, models and the audio tunes come from the environment exactly as `fish-voice` reads them (`FISH_API_KEY`, `FISH_VOICE_ID`, and the `FISH_VOICE_*` settings in the [voice README](../voice/README.md)). Start the daemon from an environment that has them. Two defaults differ from `fish-voice`, because the daemon speaks while you type and has no Fish judge for barge-in: `FISH_VOICE_VAD` is 2 and `FISH_VOICE_BARGE_RMS` is 800 unless the environment or the env file sets them. `serve` and `start` take `--listen-mode`, `--idle-exit` and `--env-file` to override the file.

**Env file.** A daemon that no Claude Code session started (by hand, from a user service, from a script) has no `FISH_API_KEY`. `env_file` names a dotenv file the daemon reads before it builds the engine; `--env-file FILE` overrides it, and with neither the daemon reads `daemon.env` in the config folder when that exists. A relative path in `daemon.toml` is relative to the config folder, and `~` is your home. It is parsed as the voice package's `load_dotenv` parses a file, so a variable already in the environment always wins, and it takes only keys that start with `FISH_`: a line setting `PATH` is ignored. The daemon opens the file once and checks the open file, so a file swapped in after the check is never read (a symlink to a private file is fine). It refuses a file that group or others can read, that another user owns, that is not a regular file or is over 64 KiB, and a named file that is missing (Windows has no mode bits, so there only the file's presence is checked); `start` says so before spawning, and `doctor` prints the `chmod 600` that fixes it. `/fish-voice:setup` offers to create `daemon.env` (mode 0600, the key left for you to paste in your own editor). The file is read when the daemon starts.

## Command line

`fish-voice-daemon [--state-dir DIR] COMMAND`:

| Command | Does |
| --- | --- |
| `serve` | Run in the foreground. SIGINT and SIGTERM exit cleanly |
| `start` | Spawn a detached `serve` (its log is `daemon.log` in the state folder; a running daemon empties it past 10 MB, and `start` moves one left over 10 MB to `daemon.log.1`), wait until `/v1/status` answers, print the port. A running daemon whose `build` differs from the code `start` runs (a new release, or a branch switch in a `FISH_VOICE_SOURCE` checkout), or that is too old to report one, is shut down and replaced; one running the same code, or one that rejects the state file's token, is left alone |
| `stop` | Stop speech and listening, ask the daemon to exit, wait until it has |
| `status [--json]` | One line, or the raw status. Exit 1 when no daemon runs |
| `hush [--session S] [--hook-stdin]` | Stop the speech and the listen in progress, and end a toggle listen, but leave the daemon running. With `--session` it stops only session `S`'s calls (see `/v1/stop`). `--hook-stdin` takes the session from the `session_id` of a Claude Code hook's JSON on stdin, as the plugin's Interrupt hook does; input that is not JSON, has no `session_id`, or does not arrive within a second hushes everything. Exit 0 when none runs, and quickly (0.3 s timeout), so a hook can run it |
| `play SOUND` | Play an earcon (`ready`, `done`, `attention`, `error`) through the daemon, so the echo canceller hears it. Exit 0 when no daemon runs, or it is slow (0.3 s timeout), so a hook never fails or waits |
| `say [--session S] [--final] TEXT...` | Speak and wait. `--final` skips it when session `S` spoke during the turn (see `final` above). Exit 2 when it was cut off, 1 on an error |
| `listen [--timeout S]` | Print one utterance. Exit 3 when nothing was heard |
| `working` | For a Claude Code hook: reads its JSON on stdin and passes a `PreToolUse` (the tool and a few short fields of its input) or the end of a turn (`Stop`, `StopFailure`, `SessionEnd`) to `/v1/working`. Quiet, quick (0.3 s timeout) and exit 0 whatever happens, as the plugin's hooks need |
| `tail [--session S] [--unless-mod]` | Follow the event stream and print each utterance addressed to session `S` (every session's when omitted) as one line, `heard: <text>`, and nothing else. With `--session`, each time it connects it takes the floor for `S` if nobody holds it, since background utterances are addressed to the floor holder. It reconnects quietly when the daemon is down or restarts, and runs until interrupted. `--unless-mod` prints nothing for a session that has a hands-free mod attached (the daemon's `mods` list, which the mod keeps fresh through `/v1/mod`), so the mod and the tail do not both send the same words. That check is best effort: when the daemon does not answer it, the line is printed. It is meant for a Claude Code monitor, see the [plugin README](../../plugins/fish-voice/README.md#without-the-mod-wsl-and-ssh-sessions) |
| `service install [--print] [--env-file FILE]` | Run the daemon as a user service so it is up at login with the key from an env file (default `env_file` in `daemon.toml`, else `daemon.env` in the config folder). Linux writes `~/.config/systemd/user/fish-voice-daemon.service` (under `$XDG_CONFIG_HOME` when that is set), then runs `systemctl --user daemon-reload`, `enable` and `restart`, so a reinstall replaces the service's running daemon. macOS writes `~/Library/LaunchAgents/sh.kzn.fish-voice-daemon.plist` and runs `launchctl bootstrap gui/$UID`. Windows prints that it is not supported yet (exit 1). The service runs `serve --env-file` with the absolute path of the interpreter that ran the command (`sys.executable -m fish_audio_suite_daemon`), and a global `--state-dir` is passed on. `--print` shows the unit or plist and installs nothing. It refuses, before writing, an env file that is missing or that others can read. A daemon already running keeps the port: `fish-voice-daemon stop` first, or the service's `serve` exits |
| `service uninstall` | Stop and disable the service and remove its file (`systemctl --user disable --now`, `launchctl bootout`). If the manager cannot stop it, the file is kept and the error is printed (exit 1); a launchd agent that was not loaded is fine |
| `service status` | One line: the file, and what systemd or launchd says. Exit 1 when not installed |
| `doctor` | Check PortAudio, the default microphone and speaker (it names them and warns when the microphone is a Bluetooth headset's, which drops it to phone-call quality), on macOS a microphone permission hint, `uvx` on `PATH` (the plugin's hooks and MCP server start the daemon through it; whether its cache is warm is not checked, since that needs the network), `daemon.toml`, the env file's permissions, `FISH_API_KEY`, a voice id, the state folder's permissions, whether the user service is installed (never a failure) and whether the daemon answers, with a `fix:` line per failure. No network calls |

## Python client

```python
from fish_audio_suite_daemon import DaemonClient

client = DaemonClient.from_state()  # reads the state file
reply = client.converse("Shall I run the tests?", session="repo-a", timeout_s=15)
print(reply["listen"]["text"])
for event in client.events():  # hello first, then each event
    ...
```

`DaemonClient` has a method per route, raises `DaemonError` (with `status`, `code` and `fatal`) when a request fails or the daemon is not running, and uses `urllib` only. `launch.start_background(directory)` starts a detached daemon from code, as `start` does. The package imports the voice engine only when a daemon runs, so `play` and `hush` start in about 0.1 s.

## MCP server

`fish-voice-mcp` is a stdio MCP server for Claude Code, in the optional `mcp` extra (`pip install 'fish-audio-suite-daemon[mcp]'`); the daemon never imports it. The [fish-voice plugin](../../plugins/fish-voice/README.md) runs it. It forwards to the daemon through `DaemonClient`, naming the session (`CLAUDE_CODE_SESSION_ID`, else `ppid-<parent pid>`) so the floor works. It has six tools: `converse(message, listen=true, timeout_s?)`, `speak(message)` (does not wait), `listen(timeout_s?)`, `voice_status()`, `set_voice(voice_id)` and `stop()` (which stops only this session's speech and listening). `timeout_s` defaults to 30 and is held to 1 to 300 seconds. `converse` returns the transcript, and `(user interrupted after: "...")` after it when the user talked over the speech.

When the daemon is not running, `converse`, `speak`, `listen` and `set_voice` start it (with this server's environment, so the Fish key and voice reach it) and try once more; `voice_status` and `stop` never start one. Only a call that surely reached no daemon (no state file, or a refused connection) is sent again: one that timed out or was cut off may already be playing, and would be said twice. Failures reach Claude as tool errors that say what to do: a rejected Fish key (do not retry), no audio device, a failed recognition (try once more), a daemon that will not start, all pointing to `/fish-voice:setup`. A muted microphone is reported in the answer. The server reads `FISH_VOICE_DAEMON_LISTEN_MODE` (`toggle` or `always-on`, passed to a daemon it starts) and `FISH_VOICE_SPEAK_MODE` (`all`, `final` or `off`, which changes the instructions it gives Claude).

## Testing

`Daemon` takes anything that fits the `EnginePort` protocol, so the tests drive a fake engine over real loopback sockets, with no audio and no network.
