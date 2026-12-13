# fish-voice

A Claude Code plugin that lets you talk to Claude out loud. Claude speaks with a Fish Audio voice,
listens for your answer, and stops mid-sentence when you talk over it. Part of
[fish-audio-suite](../../README.md). Unofficial: not affiliated with Fish Audio.

You need [uv](https://docs.astral.sh/uv/), PortAudio on Linux (`sudo apt install libportaudio2`),
a [Fish Audio](https://fish.audio) API key and a voice id.

## Install

From a Claude Code session:

```text
/plugin marketplace add kzndotsh/fish-audio-suite
/plugin install fish-voice@fish-audio-suite
```

Or from your shell: `claude plugin marketplace add kzndotsh/fish-audio-suite`, then
`claude plugin install fish-voice@fish-audio-suite`. Claude Code asks for the four
[settings](#settings) when the plugin is enabled. Then run `/fish-voice:setup`: it checks uv and
PortAudio, runs the doctor, and starts the daemon with a spoken test.

## Settings

Claude Code asks for these when you enable the plugin. Change them later in `/plugin`
(Installed, fish-voice, Configure options) and run `/reload-plugins`.

| Setting | Values | What it does |
| --- | --- | --- |
| `fish_api_key` | a Fish API key | Speech and speech to text. Sensitive: it goes to the system credential store, not `settings.json`, and reaches only the MCP server and the daemon it starts |
| `voice_id` | a Fish voice reference id | The voice Claude speaks in |
| `listen_mode` | `toggle` (default), `always-on` | `toggle`: the microphone opens only inside `converse` and `listen`. `always-on`: an `arm` (a talk key, or a client of the daemon's `/v1/arm`) starts a background listener that keeps going until `disarm`, instead of one listen. The plugin never arms the daemon itself, so it changes nothing on its own. Applies when the daemon starts |
| `speak_mode` | `all` (default), `final`, `off` | `all`: Claude narrates short progress lines and sums up. `final`: a hook reads the last answer of each turn aloud, and Claude speaks only to ask. `off`: Claude speaks only when asked or when it needs an answer |

A daemon that is already running keeps the key, voice and listening mode it started with. Stop it
with `sh "$CLAUDE_PLUGIN_ROOT/scripts/fish-voice-daemon.sh" stop` (the setup skill does this for you),
and the next voice call starts a new one. STT is Fish-only: there is no Whisper option.

## How it works

```text
Claude Code session
  |  MCP (stdio)           hooks (shell)
  v                        v
fish-voice-mcp        fish-voice-daemon play / hush / say
  |  DaemonClient (local HTTP + token)        |
  v                                           v
fish-voice-daemon: one VoiceEngine owning the mic and the speaker, shared by all sessions
```

- **One daemon per user.** It owns the microphone and the speaker, so two sessions never fight
  over audio. The MCP server starts it on first use, detached, and every call names the Claude
  Code session so the daemon knows whom you are talking to. Audio (speech, and the earcons too)
  always goes through the daemon, so echo cancellation knows what the speaker played.
- **MCP tools** (server `voice`): `converse(message, listen=true, timeout_s?)` speaks and then
  listens for one reply, noting when you interrupted; `speak(message)` speaks without waiting;
  `listen(timeout_s?)`; `voice_status()`; `set_voice(voice_id)`; `stop()`.
- **Hooks** (all quiet, offline and always exit 0, so they cannot fail Claude Code; all run
  async except `Interrupt`, which runs in step so speech stops at once, and can hold Claude Code
  for up to its 5-second timeout):

  | Event | Does |
  | --- | --- |
  | `Notification` (`idle_prompt`, `elicitation_dialog`, `elicitation_url_dialog`, `agent_needs_input`) | `attention` earcon |
  | `PermissionRequest` | `attention` earcon |
  | `Stop` | `done` earcon; and when `speak_mode` is `final`, reads `last_assistant_message` aloud (`scripts/speak_final.py`, which leaves out code, tables and links), unless Claude already used `converse` or `speak` that turn, so nothing is said twice. After `/clear` the MCP server keeps its first session id, so this check misses and a turn can be heard twice |
  | `StopFailure` | `error` earcon |
  | `Interrupt` | `fish-voice-daemon hush`: cuts off speech and a listen, and leaves the daemon running (`fish-voice-daemon stop` would end it) |

  The hooks run `scripts/fish-voice-daemon.sh`, which runs the same pinned release as the MCP
  server through `uvx` with `UV_OFFLINE=1`. They need the MCP server to have started once so the
  release is cached; before that they do nothing.
- **Skill** `fish-voice`: when to use `converse` or `speak`, keeping spoken replies short, putting
  code on screen. **Skill** `setup` (`/fish-voice:setup`). **Output style** `voice`, opt in with
  `/output-style voice`: conversational, one short line before tool calls, code on screen with a
  spoken summary.

## The pinned release

`.mcp.json` and `scripts/fish-voice-daemon.sh` install the daemon from this repository at one git
ref, `@v0.2.0`, shown in three `git+https://...@v0.2.0#subdirectory=packages/...` specs (the daemon
with its `mcp` extra, then kit and voice, which are not on PyPI yet) and in the wrapper's `REF=`
line. The ref is the release tag, and equals `version` in `.claude-plugin/plugin.json`.
`just release-prep X.Y.Z` moves all of them together with the package versions; you then tag
`vX.Y.Z` after the merge, so the plugin at a tag installs exactly the code at that tag.
`tests/test_plugin.py` fails when the refs and the version disagree. When the packages are on PyPI
the three specs become one `fish-audio-suite-daemon[mcp]==X.Y.Z`.

## Develop it

From a checkout, with `uv sync --all-packages --extra cli --extra mcp --group dev --group test`
done once:

```sh
# The hooks and the setup skill run your checkout instead of the pinned release:
export FISH_VOICE_SOURCE="$PWD"
claude --plugin-dir ./plugins/fish-voice --mcp-config ./plugins/fish-voice/dev.mcp.json
```

`dev.mcp.json` starts `fish-voice-mcp` with `uv run` from the checkout as the server
`fish-voice-dev`, and takes `FISH_API_KEY` and `FISH_VOICE_ID` from your shell, since a plugin's
settings reach only the plugin's own server. The plugin's pinned `voice` server starts too (and
fails while the tag has no `fish-voice-mcp`); turn it off in `/mcp`. Check the plugin with
`claude plugin validate plugins/fish-voice` and `claude plugin validate .`;
`uv run pytest tests/test_plugin.py tests/test_plugin_scripts.py` runs the same checks and more.
The plugin has no top-level `bin/`: claude.ai refuses a plugin that has one.
