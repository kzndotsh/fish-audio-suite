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
`claude plugin install fish-voice@fish-audio-suite`. Claude Code asks for the
[settings](#settings) when the plugin is enabled. Then run `/fish-voice:setup`: it checks uv and
PortAudio, runs the doctor, and starts the daemon with a spoken test.

## Settings

Claude Code asks for these when you enable the plugin. Change them later in `/plugin`
(Installed, fish-voice, Configure options) and run `/reload-plugins`. `fish_api_key` and `voice_id`
may be left empty: the daemon then takes `FISH_API_KEY` and `FISH_VOICE_ID` from its environment or
from `daemon.env` in its config folder.

| Setting | Values | What it does |
| --- | --- | --- |
| `fish_api_key` | a Fish API key | Speech and speech to text. Sensitive: it goes to the system credential store, not `settings.json`, and reaches only the MCP server and the daemon it starts |
| `voice_id` | a Fish voice reference id | The voice Claude speaks in |
| `listen_mode` | `toggle` (default), `always-on` | `toggle`: the microphone opens only inside `converse` and `listen`. `always-on`: an `arm` starts a background listener that keeps going until `disarm`, instead of one listen. The hands-free mod arms the daemon when it connects and when you press the talk key (`/fish off` disarms it); without the mod, only a client of the daemon's `/v1/arm` does, so the setting changes nothing on its own. Set to `always-on`, the mod also switches a running daemon over when it connects; `/fish listen` changes the mode live for the session |
| `speak_mode` | `all` (default), `final`, `off` | `all`: Claude narrates short progress lines and sums up. `final`: a hook reads the last answer of each turn aloud, and Claude speaks only to ask. `off`: Claude speaks only when asked or when it needs an answer |
| `holding_phrases` | `on` (default), `off` | `on`: while Claude works without speaking, a short line says what it is doing ("One sec, reading engine.py.", "Running the tests."), and on a long wait it says so again after 30 s and then 60 s ("Still running the tests."), three times at most a turn. Only while a tool runs, never while Claude is writing. To change the gaps, set `FISH_VOICE_HOLDING_FIRST_S` (default 4) and `FISH_VOICE_HOLDING_NEXT_S` (default 30) in the daemon's `daemon.env`; `FISH_VOICE_HOLDING_PHRASES=off` there turns them off for every client of the daemon. The wording changes every time and is never added to the conversation. Needs the hands-free mod, and says nothing with `speak_mode` `off`. `off`: silence while Claude works |
| `barge_in` | `stop-audio` (default), `abort-turn` | Hands-free mod only. `stop-audio`: talking over Claude stops the speech and your words join the turn; a stop phrase or a change of task also ends the turn. `abort-turn`: talking over Claude always ends the turn |
| `talk_key`, `stop_key` | a key such as `meta+h` (defaults `meta+h`, `meta+k`) | Hands-free mod only: the keys that open the microphone and stop the speech. `meta` is Alt, or Option when your terminal sends Option as Meta. A chord such as `ctrl+x v` also works. A key needs `ctrl` or `meta`, or is F1 to F24: one you type with, such as `h` or `shift+h`, is not used |

A daemon that is already running keeps the key, voice and listening mode it started with. Stop it
with `sh "$CLAUDE_PLUGIN_ROOT/scripts/fish-voice-daemon.sh" stop` (the setup skill does this for you),
and the next voice call starts a new one. STT is Fish-only: there is no Whisper option.

## Hands-free mode

The plugin carries a [mod](https://code.claude.com/docs/en/plugins/mods/overview.md) that makes
voice work without tool calls. It needs Claude Code 2.1.333 or later (for keys) and a terminal
session, and it quietly does nothing in `claude -p` runs, in the SDK, or where mods are turned
off (for example by an organization's managed settings), where the MCP tools above still work.
It also needs a running daemon: `/fish-voice:setup` starts one, and it stays up between sessions.

- **Speaks as Claude writes** (`speak_mode` `all`). Claude's text goes to the daemon a sentence
  at a time while it streams, in the main conversation only. Code blocks and tables are left
  out ("The details are on screen."). With `final` the mod leaves speaking to the Stop hook, and
  with `off` nothing is spoken unasked. The mod tells the daemon it speaks everything, so the MCP
  `speak` tool and the Stop hook stay quiet for that session and nothing is said twice.
- **Hears you without a tool call.** What you say becomes a prompt, starting with `[voice]` so
  Claude can tell your speech from typing: your own words when Claude is idle, and added to the
  running turn when Claude is working. With `listen_mode` `toggle` you press
  the talk key first; with `always-on` the daemon listens in the background.
- **Talking over Claude.** The speech stops at once. By default Claude carries on and reads your
  words at its next step. If you open with a stop phrase (`stop`, `wait`, `hold on`, `cancel`,
  `never mind`, `no`, `not that`) or a change of task (`actually`, `instead`, `don't`, `change of
  plan`), the turn is ended and your words, if there are more than the stop phrase, start the next
  one. A bare stop phrase sends nothing, even after `actually` (`actually, no`). With `barge_in`
  `abort-turn` any talking over Claude ends the turn. The phrase lists are in
  `hooks/lib/phrases.js`.
- **Band and status.** A row above the prompt shows `voice idle`, `listening`, `speaking` or
  `muted`, what is being heard, and Mute and Stop buttons. The same state is mirrored on the status
  line under the prompt, because you can collapse the band (the mod cannot reopen it). The status
  line shows nothing while voice is idle. When the daemon is offline (after `/fish quit`, say) the band says `voice offline` and what starts it again, with no buttons, and the status line stays clear.
- **Keys** (terminal only, key presses only): `meta+h` opens the microphone and a second press
  closes it (it cuts off Claude's speech first when it is speaking); `meta+k` stops the speech and
  keeps Claude quiet for the rest of the turn (only this session's speech: another session's
  queued speech goes on, and so it does for `/fish stop` and for talking over Claude). Both are settings. There is no hold to talk:
  Claude Code's key events carry no release. The built-in `/voice` dictation holds Space and does
  not clash. A tiling window manager that uses Alt as its modifier (Sway, i3,
  Hyprland) takes `meta+h` and `meta+k` first: set `talk_key` and `stop_key` to F-keys such as
  `f9` and `f10`, or a chord, or use `/fish talk` and `/fish stop`.
- **`/fish`** (not `/voice`, which is Claude Code's own dictation) runs at once, even while Claude
  works, and starts no turn: `/fish on`, `off`, `mute`, `unmute`, `talk`, `stop`, `status`,
  `voice <id>`, `quit` and `listen [always-on|toggle]`, which switches the listening mode in the running daemon
  (`always` also works): always-on starts listening at once unless muted, and with no argument it reports the mode. `stop` cuts off speech and a toggle listen but leaves the daemon running; `quit` stops the daemon, and your next message or voice tool call starts it again with the current settings (a command cannot start it, so `on` after `quit` waits for that message). `off` also silences the daemon and detaches, so the MCP tools speak again.

**Esc.** When you press Esc, Claude Code refuses work a plugin starts until you type something. A
spoken prompt refused that way is kept, the status line says `type anything to resume voice`, and
the words are sent again when you type (they join your turn). A notification, a scheduled prompt
or another session's message does not count as typing. Up to 20 things said are kept; past that,
what you say is dropped and the log says so.
Ending a turn by voice goes through `$.turn.abort`, which is not meant to cause the lockout.

**Limits.** Keys need a terminal and Claude Code 2.1.333 or later, and a 50 ms budget. Only text
Claude writes in the main conversation is spoken, not subagents' or thinking. A mod cannot read the
folder's permissions, so unlike the MCP server it checks only that the state folder is not a link.
`@file` mentions in spoken words are not expanded. Spoken prompts arrive from the plugin, so hooks
see them as the plugin's, and a prompt entered into a running turn is framed as the plugin's
message. The mod reads the daemon's state file, so it connects once a daemon is running, retrying
after 1 s, 2 s, and so on up to 30 s.

## Without the mod: WSL and SSH sessions

Mods do not run in Claude Code Desktop's WSL or SSH sessions, and get no input in `claude -p` or
SDK runs. There the MCP tools still work, and a plugin **monitor** can bring in what you say
without a tool call: a monitor is a command that runs for the whole session, and each line it
prints reaches Claude as a notification. `fish-voice-daemon tail` prints one line,
`heard: <text>`, for each thing you say to the session, and
`monitors/monitors.example.json` runs it:

```json
[
  {
    "name": "fish-voice-heard",
    "command": "if [ -n \"$CLAUDE_CODE_SESSION_ID\" ]; then exec env UV_OFFLINE=1 sh \"${CLAUDE_PLUGIN_ROOT}/scripts/fish-voice-daemon.sh\" tail --session \"$CLAUDE_CODE_SESSION_ID\" --unless-mod; fi",
    "description": "What the user says out loud to this session (fish-voice), where the hands-free mod does not run"
  }
]
```

It ships as an example, not as `monitors/monitors.json`, for two reasons from the Claude Code
docs: a monitor runs in **every** session, and it **cannot read the plugin's settings**
(`userConfig` is not available to it, so it cannot ask whether you want it). To turn it on, make a
copy of the plugin folder, rename `monitors/monitors.example.json` to `monitors/monitors.json`, and
start Claude Code with `claude --plugin-dir /path/to/that/copy` in place of the installed plugin
(a copy of the installed one is under `~/.claude/plugins/`; a checkout of this repository works
too). Plugin monitors do not start with `-p`.

- **Nothing is printed for a session with a mod attached.** `--unless-mod` asks the daemon,
  per utterance, whether the session has a mod (the mod notes it through `/v1/mod`), so where the
  mod runs it sends your words as a prompt and the monitor stays silent. This is best effort: if
  the daemon does not answer that question, the line is printed anyway. The monitor also stays
  silent when `CLAUDE_CODE_SESSION_ID` is not set in its environment, rather than print another
  session's words.
- **Something must be listening.** The tail only reports utterances the daemon heard in the
  background, and only something that arms it (`POST /v1/arm`, which the mod does on connect and
  with its talk key) starts that listen. With `listen_mode` `always-on` one arm keeps it going
  until a disarm; with `toggle` each arm is one listen. The mod is not there to arm it, so use
  `always-on` in these sessions and arm it through `/v1/arm`. Background words go to the session
  holding the floor: the tail takes it for its session when nobody holds it, and any voice call
  from a session takes it.
- **It is a notification, not your typing.** Claude reads `heard: ...` as an event, and this
  build has not checked whether a notification wakes an idle session, so treat it as best effort.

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
  | `SessionStart` (`startup`, `resume`) | `scripts/fish-voice-start.sh`: `fish-voice-daemon start` with the plugin's key, voice and `listen_mode`, so `/fish` and the mod have a daemon before Claude calls a voice tool. A running daemon is left alone unless it runs other code than the plugin's (after an update, or a branch switch in a `FISH_VOICE_SOURCE` checkout): then it is restarted, which cuts off any speech or listen in progress in other sessions |
  | `UserPromptSubmit` | the same start, so a daemon stopped with `/fish quit` or by its idle exit comes back with your next message, and one left on old code is restarted. The mod cannot start a process, so `/fish on` alone does not |
  | `PreToolUse` | unless `holding_phrases` is `off`, `fish-voice-daemon working`: tells the daemon which tool is starting and on what (a file name, a command's kind, a search), for the holding phrases. Only a few short fields of the tool's input are sent |
  | `PostToolUse`, `PostToolUseFailure` | unless `holding_phrases` is `off`, `fish-voice-daemon working`: tells the daemon the tool ended, so no phrase is said while Claude writes its reply |
  | `Notification` (`idle_prompt`, `elicitation_dialog`, `elicitation_url_dialog`, `agent_needs_input`) | `attention` earcon |
  | `PermissionRequest` | `attention` earcon |
  | `Stop` | ends the turn's holding phrases (`working`, whatever `holding_phrases` is, so turning it off mid-turn also ends them); `done` earcon; and when `speak_mode` is `final`, reads `last_assistant_message` aloud (`scripts/speak_final.py`, which leaves out code, tables and links), unless Claude already used `converse` or `speak` that turn, so nothing is said twice. After `/clear` the MCP server keeps its first session id, so this check misses and a turn can be heard twice |
  | `StopFailure` | ends the turn's holding phrases; `error` earcon |
  | `SessionEnd` | ends the session's holding phrases, so quitting Claude Code mid-turn leaves the daemon quiet (a turn also stops after three phrases, in case no end arrives) |
  | `Interrupt` | `fish-voice-daemon hush --hook-stdin`, which reads `session_id` from the hook's JSON input: cuts off that session's speech and listen only, so another session's queued speech goes on, and leaves the daemon running (`fish-voice-daemon stop` would end it). Without an id (input that is not JSON, or none within a second) it hushes everything. After `/clear` the MCP server still names its first session id, so Esc no longer reaches the speech of its tools: use `/fish stop` or `fish-voice-daemon hush` |

  The hooks run `scripts/fish-voice-daemon.sh`, which runs the same pinned release as the MCP
  server through `uvx` with `UV_OFFLINE=1`. They need the MCP server to have started once so the
  release is cached; before that they do nothing.
- **Skill** `fish-voice`: when to use `converse` or `speak`, keeping spoken replies short and
  complete, and spotting `[voice]` prompts. **Skill** `setup` (`/fish-voice:setup`). **Output style** `voice`, opt in with
  `/output-style voice`: conversational, one short line before tool calls, and answers you can
  follow without looking (code and logs summed up, not read out).

Test the mod with `just mod` (or `claude plugin validate plugins/fish-voice` and, in
`plugins/fish-voice`, `claude plugin test`): no session, network or audio. The tests cannot press a
key, so the key hooks share their functions with `/fish talk` and `/fish stop`, which they drive.

## The pinned release

`scripts/fish-voice-daemon.sh` installs the daemon from this repository at one git ref, its `REF=`
line (`v0.2.0`), through three `git+https://...@REF#subdirectory=packages/...` specs (the daemon
with its `mcp` extra, then kit and voice, which are not on PyPI yet). `.mcp.json` runs
`scripts/fish-voice-mcp.sh`, which starts the MCP server through the same wrapper, so the server and
the hooks always run the same code. The ref is the release tag, and equals `version` in `.claude-plugin/plugin.json`.
`just release-prep X.Y.Z` moves it together with the package versions; you then tag
`vX.Y.Z` after the merge, so the plugin at a tag installs exactly the code at that tag.
`tests/test_plugin.py` fails when the ref and the version disagree. When the packages are on PyPI
the three specs become one `fish-audio-suite-daemon[mcp]==X.Y.Z`.

## Develop it

From a checkout, with `uv sync --all-packages --extra cli --extra mcp --group dev --group test`
done once:

```sh
# The MCP server, the hooks and the setup skill run your checkout instead of the pinned release:
export FISH_VOICE_SOURCE="$PWD"
claude --plugin-dir ./plugins/fish-voice
```

`FISH_API_KEY` and `FISH_VOICE_ID` from your shell reach the server when the plugin's own
settings are blank (an inline plugin is not asked for them). Check the plugin with
`claude plugin validate plugins/fish-voice` and `claude plugin validate .`;
`uv run pytest tests/test_plugin.py tests/test_plugin_scripts.py` runs the same checks and more.
The plugin has no top-level `bin/`: claude.ai refuses a plugin that has one.
