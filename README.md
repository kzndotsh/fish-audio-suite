<div align="center">

<h1>🐟&nbsp;&nbsp;fish-audio-suite</h1>

<b>——&nbsp;&nbsp;&nbsp;an opinionated python toolkit for fish audio tts, asr, and live speech&nbsp;&nbsp;&nbsp;——</b>

<a href="https://github.com/kzndotsh/fish-audio-suite/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/kzndotsh/fish-audio-suite/ci.yml?branch=main&label=CI&logo=github&style=for-the-badge"></a>
<a href="https://www.python.org/downloads/"><img alt="Python" src="https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-3776AB?logo=python&logoColor=white&style=for-the-badge"></a>
<a href="https://docs.astral.sh/uv/"><img alt="uv" src="https://img.shields.io/badge/uv-workspace-DE5FE9?logo=uv&logoColor=white&style=for-the-badge"></a>
<a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-MIT-lightgrey?style=for-the-badge"></a>
<a href="https://scorecard.dev/viewer/?uri=github.com/kzndotsh/fish-audio-suite"><img alt="OpenSSF Scorecard" src="https://img.shields.io/ossf-scorecard/github.com/kzndotsh/fish-audio-suite?label=openssf%20scorecard&style=for-the-badge"></a>

</div>

> [!NOTE]
> Unofficial. Not affiliated with, endorsed by, or a product of Fish Audio.
>
> **Warning**: Pre-1.0 and under active development. Anything could change at any moment and nothing is guaranteed. This notice will be left here until a stable release is published.

```text
you ▸  I'm just testing how fast you can reply.
llm ▸  [quick, light] Pretty much instant, right? Hope that passes the test.
  ↳ since you stopped 1.01s · first audio 0.98s · asr 0.80s · ttft 0.00s · tts first audio 0.53s · total 5.22s
```
<sub>One turn from a real session, at the session's median, with Fish's realtime speech to text (`FISH_VOICE_STT=fish-realtime`), its early end of turn (`FISH_VOICE_EAGER_EOT_THRESHOLD`) with the reply spoken early and held (`FISH_VOICE_EAGER_TTS=1`), `drama-3`, and Kimi K2.6 on OpenRouter. The reply was written and spoken while Fish was still confirming the turn, so `ttft` is 0 and `asr`, Fish's 0.8 s to confirm, is most of the wait. `tts first audio` counts from Fish's early guess. Your numbers depend on your network, model and settings. That turn used `drama-3` and Kimi; on the defaults (`s3-pro`, your own model) the gap depends most on the model's first token.</sub>

## <a href="./#gh-dark-mode-only" target="_blank"><img height="18" src="https://octicons-col.vercel.app/package/ffffff" alt="packages-dark"></a><a href="./#gh-light-mode-only" target="_blank"><img height="18" src="https://octicons-col.vercel.app/package/000000" alt="packages"></a>&nbsp;&nbsp;What Is in the Box

> • <img height="14" src="https://octicons-col.vercel.app/typography/22D3EE"> **[`kit`](packages/kit/README.md)**: Pure text. Cue tags, markdown and thought scrubbing, sentence cuts, caption files, the Fish error types. No network, no audio, no dependencies. Reach for it when you build your own Fish client and want the text handling right.<br />
> • <img height="14" src="https://octicons-col.vercel.app/server/22D3EE"> **[`proxy`](packages/proxy/README.md)**: An OpenAI-compatible speech and transcription server in front of Fish, on `127.0.0.1:8849`. Reach for it with Open WebUI, or any app that already speaks the OpenAI audio API.<br />
> • <img height="14" src="https://octicons-col.vercel.app/comment-discussion/22D3EE"> **[`voice`](packages/voice/README.md)**: Fish speech over a websocket kept open between turns, playback sinks, and `fish-voice`. Reach for it when you want to talk to a model, or play one Fish turn from Python.<br />
> • <img height="14" src="https://octicons-col.vercel.app/broadcast/22D3EE"> **[`daemon`](packages/daemon/README.md)**: One per-user process that owns the mic and speaker, shared by many Claude Code sessions over authenticated local HTTP. Reach for it when a coding agent should speak and listen. The [`fish-voice` Claude Code plugin](plugins/fish-voice/README.md) is built on it: `/plugin marketplace add kzndotsh/fish-audio-suite`, then `/plugin install fish-voice --marketplace kzndotsh/fish-audio-suite`.

## <a href="./#gh-dark-mode-only" target="_blank"><img height="18" src="https://octicons-col.vercel.app/rocket/ffffff" alt="rocket-dark"></a><a href="./#gh-light-mode-only" target="_blank"><img height="18" src="https://octicons-col.vercel.app/rocket/000000" alt="rocket"></a>&nbsp;&nbsp;Getting Started

#### <img height="14" src="https://octicons-col.vercel.app/download/22D3EE">&nbsp;&nbsp;Install

> To only talk to a model, download `fish-voice` for Linux, macOS or Windows from the
> [releases](https://github.com/kzndotsh/fish-audio-suite/releases), with Python and the
> audio libraries inside, and follow
> [the first run](docs/INSTALL.md#first-run-with-a-downloaded-build). For everything else:
>
> ```sh
> git clone https://github.com/kzndotsh/fish-audio-suite
> cd fish-audio-suite
> uv sync --all-packages --extra cli
> ```

#### <img height="14" src="https://octicons-col.vercel.app/comment-discussion/22D3EE">&nbsp;&nbsp;Talk to a Model

> ```sh
> cp .env.example .env              # add FISH_API_KEY, FISH_VOICE_ID, an LLM key and model
> ./packages/voice/dev.sh --smoke   # writes a WAV, no speakers or mic needed
> ./packages/voice/dev.sh           # the live loop
> ./packages/voice/dev.sh --debug   # same, with VAD, barge-in and LLM events
> ```
>
> <details>
> <summary><em>&nbsp;From Python, when your app already owns the mic and the LLM  →</em></summary>
>
> ##
>
> ```python
> from pathlib import Path
> from fish_audio_suite_voice import FileSink, FishSpeaker
>
> tts = FishSpeaker(api_key=key, voice_id=voice_id)
> result = tts.speak("Hello there.", FileSink(Path("turn.wav")))
> ```
>
> `speak` runs the websocket on a thread and event loop of its own, so it is safe under `asyncio.run`.
>
> </details>
>
> There is no default voice id: you bring your own. Speakers and the microphone need PortAudio, which `uv` does not install ([how](packages/voice/README.md#portaudio)).

#### <img height="14" src="https://octicons-col.vercel.app/server/22D3EE">&nbsp;&nbsp;Serve It to OpenAI Clients

> ```sh
> export FISH_API_KEY=...           # the proxy reads the process env, not .env
> uv run --package fish-audio-suite-proxy fish-audio-suite-proxy
> curl -s http://127.0.0.1:8849/health
> ```
>
> Point any client at `http://127.0.0.1:8849/v1`. The Fish key stays on the proxy.
>
> | Method | Path | Returns |
> | --- | --- | --- |
> | `POST` | `/v1/audio/speech` | audio bytes |
> | `POST` | `/v1/audio/transcriptions` | JSON, plain text, or an `srt` / `vtt` file |
> | `GET` | `/v1/models` | the OpenAI model list |
> | `GET` | `/health` | process up, works with no key |
>
> `tts-1` and `whisper-1` map onto Fish models. Open WebUI settings and the full field map are in the [proxy README](packages/proxy/README.md).

> [!WARNING]
> With no `FISH_PROXY_API_KEYS` the proxy accepts any client, so anyone who can reach the port spends your Fish credits. Keep the default loopback bind, or set the keys before you listen on another address.

#### <img height="14" src="https://octicons-col.vercel.app/typography/22D3EE">&nbsp;&nbsp;Use the Text Helpers

> Clean what an LLM wrote, then cut it into pieces Fish can speak one at a time:
>
> ```python
> from fish_audio_suite_kit import CueStyle, split_tts_piece
>
> llm_text = "**Oh** really? (happy) That's [laugh] great. <think>hmm</think> Dr. Smith agrees."
>
> spoken = CueStyle().shape(llm_text)
> # 'Oh really? [happy] That's [laughing] great. Dr. Smith agrees.'
>
> pieces, rest = [], spoken
> while rest:
>     piece, rest = split_tts_piece(rest, 40, flush_rest=True)
>     pieces.append(piece)
> # ['Oh really? ', "[happy] That's [laughing] great. ", 'Dr. Smith agrees.']
> ```
>
> `CueStyle.shape` strips markdown, `<think>` blocks and URLs but keeps Fish `[cue]` tags, and rewrites `(happy)` to `[happy]` and `[laugh]` to `[laughing]`. A cut falls at a sentence end, and `Dr.` is not one.
>
> For a reply that is still streaming, use `FishSpeaker.speak_stream` from the voice package: it also holds back half-finished spans such as an open `**` or a URL that has not ended. The [kit README](packages/kit/README.md) lists every helper, including the ASR ones (`scrub_asr`, `is_asr_hallucination`) and caption output (`format_as_srt`).

## <a href="./#gh-dark-mode-only" target="_blank"><img height="18" src="https://octicons-col.vercel.app/terminal/ffffff" alt="claude-code-dark"></a><a href="./#gh-light-mode-only" target="_blank"><img height="18" src="https://octicons-col.vercel.app/terminal/000000" alt="claude-code"></a>&nbsp;&nbsp;Using fish-voice with Claude Code

Talk to Claude Code out loud: it speaks in a Fish voice, hears you, and stops when you talk over it. You need [uv](https://docs.astral.sh/uv/), PortAudio on Linux (`sudo apt install libportaudio2`), a Fish API key and a voice id.

#### <img height="14" src="https://octicons-col.vercel.app/rocket/22D3EE">&nbsp;&nbsp;Quick Start

> 1. In Claude Code, add the marketplace and install the plugin, then fill in the key and voice when it asks:
>
>    ```text
>    /plugin marketplace add kzndotsh/fish-audio-suite
>    /plugin install fish-voice@fish-audio-suite
>    ```
>
> 2. Run `/fish-voice:setup`. It checks uv and PortAudio, runs the doctor, starts the daemon and plays a spoken test. It can also create `~/.config/fish-voice/daemon.env`, a private file (mode 0600) that gives the key to a daemon Claude Code did not start; you paste the key into it in your own editor, so it never enters the conversation.
> 3. Ask Claude something. In a terminal session the hands-free mod speaks as Claude writes and listens without a tool call.

#### <img height="14" src="https://octicons-col.vercel.app/keyboard/22D3EE">&nbsp;&nbsp;Hands-Free Keys

> • **`meta+h`** (Alt+H, or Option+H when your terminal sends Option as Meta): open the microphone; press again to close it. With the default `toggle` listening it opens for one utterance.<br />
> • **`meta+k`**: stop the speech and keep Claude quiet for the rest of the turn.<br />
> • **Talking over Claude** stops the speech at once. Opening with "stop", "wait" or "actually ..." also ends the turn.<br />
> • **`/fish`** runs at once, even while Claude works: `/fish on | off | mute | unmute | talk | stop | status | voice <id>`.
>
> Keys need a terminal session and Claude Code 2.1.333 or later. Where mods do not run (WSL and SSH sessions in Desktop, `claude -p`) the MCP tools still work, and the plugin has an [opt-in monitor](plugins/fish-voice/README.md#without-the-mod-wsl-and-ssh-sessions) that brings in what you say.

#### <img height="14" src="https://octicons-col.vercel.app/gear/22D3EE">&nbsp;&nbsp;Plugin Settings

Change them in `/plugin` (Installed, fish-voice, Configure options), then run `/reload-plugins`. A running daemon keeps the values it started with: `fish-voice-daemon stop` (the setup skill does it) and the next voice call starts a new one.

| Setting | Default | What it does |
| --- | --- | --- |
| `fish_api_key`, `voice_id` | empty | The Fish key (kept in the system credential store) and the voice Claude speaks in. Left empty, the daemon takes `FISH_API_KEY` and `FISH_VOICE_ID` from its environment or `daemon.env` |
| `listen_mode` | `toggle` | `toggle`: the mic opens only when asked, by the talk key or by Claude. `always-on`: one arm starts a background listener that keeps going until disarmed. The hands-free mod arms it when it connects and when you press the talk key; without the mod nothing arms it |
| `speak_mode` | `all` | `all`: Claude narrates and sums up. `final`: the last answer of a turn is read aloud. `off`: only when asked |
| `barge_in` | `stop-audio` | `stop-audio`: talking over Claude stops the audio and joins the turn. `abort-turn`: it ends the turn |
| `talk_key`, `stop_key` | `meta+h`, `meta+k` | The hands-free keys. A key needs `ctrl` or `meta`, or is F1 to F24 |

Speech to text is Fish's only: there is no Whisper option. The [plugin README](plugins/fish-voice/README.md) has the details, and [`fish-voice-daemon service install`](packages/daemon/README.md#command-line) keeps the daemon up from login.

#### <img height="14" src="https://octicons-col.vercel.app/tools/22D3EE">&nbsp;&nbsp;When It Does Not Work

Run `sh "${CLAUDE_PLUGIN_ROOT}/scripts/fish-voice-daemon.sh" doctor` (or `fish-voice-daemon doctor`): it checks each item below offline and prints a `fix:` line for each failure.

| Symptom | Likely cause and fix |
| --- | --- |
| Nothing is spoken, and a tool says audio is unavailable | PortAudio or an audio device is missing. Linux: `sudo apt install libportaudio2`. Check the doctor's `PortAudio` and `audio devices` lines |
| "Fish rejected the API key" | The key is wrong or revoked. Fix the `fish_api_key` setting, then stop the daemon so it restarts with it |
| The key works in Claude Code but a daemon started by hand or at login says it is not set | That daemon has no plugin settings. Write `~/.config/fish-voice/daemon.env` (`FISH_API_KEY=...`, mode 0600; `/fish-voice:setup` creates it for you to fill in). A group- or world-readable file is refused, and the doctor prints the `chmod 600` |
| Earcons and the end-of-turn reading never play | The hooks run `uvx` offline and need the MCP server to have started once. Check the doctor's `uvx` line, then use `/mcp` to see that the `voice` server started |
| The keys do nothing | Keys need a terminal session on Claude Code 2.1.333 or later. On macOS send Option as Meta. In WSL or SSH sessions no mod runs: use the monitor above |
| The band says `muted` | `/fish unmute`. Muting stops only listening, never another session's speech |
| A second session cut off the first | Stopping (Esc, `/fish stop`, the stop tool) ends only the session it came from. Upgrade both the plugin and the daemon so they agree on the version, and stop the old daemon |
| Speech sounds thin, or listening starts late, with a Bluetooth headset | Its microphone switches it to phone-call quality. Use a wired or built-in microphone. The doctor names the devices in use |
| macOS never hears you | Allow the app that started the daemon under System Settings > Privacy & Security > Microphone, then restart the daemon |
| After Esc the status line says `type anything to resume voice` | Claude Code refuses plugin-started work after Esc until you type. Type anything |

## <a href="./#gh-dark-mode-only" target="_blank"><img height="18" src="https://octicons-col.vercel.app/sync/ffffff" alt="loop-dark"></a><a href="./#gh-light-mode-only" target="_blank"><img height="18" src="https://octicons-col.vercel.app/sync/000000" alt="loop"></a>&nbsp;&nbsp;The Voice Loop

```mermaid
flowchart LR
    mic["microphone"] --> ear["mic cleanup: echo cancel, gain, noise suppression<br/>then voice detection"]
    ear --> asr["Fish ASR<br/>or Fish realtime, streamed while you speak"]
    asr --> llm["LLM<br/>OpenRouter, Experiential, or any OpenAI-compatible server"]
    llm --> kit["kit: scrub, cues, sentence cuts"]
    kit --> tts["Fish TTS websocket"]
    tts --> spk["speakers"]
    spk -. "you talk over it: barge-in" .-> ear
```

#### <img height="14" src="https://octicons-col.vercel.app/zap/22D3EE">&nbsp;&nbsp;Streamed Replies

> By default (`FISH_VOICE_STREAM_TTS=1`) the first sentence goes to Fish as soon as it is complete, so you hear it while the model is still writing. The flush waits for the end of the sentence, because a flush earlier makes Fish speak half a sentence as if it were finished. `FISH_VOICE_STREAM_TTS=0` waits for the model to finish before speaking.

#### <img height="14" src="https://octicons-col.vercel.app/unmute/22D3EE">&nbsp;&nbsp;Barge-In

> You can talk over it. One mic stream stays open for the whole session, and every frame is cleaned with automatic gain, noise suppression and, while the bot speaks, echo cancellation that removes the speaker from the mic signal. A barge-in stops the reply and keeps the audio that tripped it, so your interruption becomes the next turn. The chat history records a word-aligned estimate of the part that was played, not the full reply you cut off.

<a href="docs/PERFORMANCE.md"><img src="https://img.shields.io/badge/Where_Each_Second_Goes-%E2%86%92-22D3EE?style=flat-square&labelColor=2b2b2b" alt="Where Each Second Goes"></a>

## <a href="./#gh-dark-mode-only" target="_blank"><img height="18" src="https://octicons-col.vercel.app/hubot/ffffff" alt="llm-dark"></a><a href="./#gh-light-mode-only" target="_blank"><img height="18" src="https://octicons-col.vercel.app/hubot/000000" alt="llm"></a>&nbsp;&nbsp;Pick Your LLM

`fish-voice` works with any OpenAI-compatible chat server. Two providers are built in, and each reads only its own key, so a provider's key is never sent to another host. `FISH_LLM_API_KEY` and `FISH_LLM_MODEL`, when set, apply to any provider.

> | `FISH_LLM_PROVIDER` | Key variable | Model variable |
> | --- | --- | --- |
> | `openrouter` (default) | `OPENROUTER_API_KEY` | `FISH_LLM_MODEL_OPENROUTER` |
> | `experiential` | `EXPLABS_API_KEY` | `FISH_LLM_MODEL_EXPERIENTIAL` |
> | anything else, with `FISH_LLM_BASE` | `OPENAI_API_KEY` | `FISH_LLM_MODEL` |
>
> Keep both in one `.env` and switch with a single line. Provider notes, reasoning effort and privacy are in the [voice README](packages/voice/README.md#llm-providers).

> [!TIP]
> Some providers keep prompts and replies. Your spoken conversation is the prompt, so read a provider's data policy before you use a free tier for anything private.

## <a href="./#gh-dark-mode-only" target="_blank"><img height="18" src="https://octicons-col.vercel.app/gear/ffffff" alt="settings-dark"></a><a href="./#gh-light-mode-only" target="_blank"><img height="18" src="https://octicons-col.vercel.app/gear/000000" alt="settings"></a>&nbsp;&nbsp;Settings

The ones you touch first. Every package lists its full table.

> | Variable | Used by | Default |
> | --- | --- | --- |
> | `FISH_API_KEY` | proxy, voice | none |
> | `FISH_VOICE_ID` | voice | none, bring your own |
> | `FISH_TTS_MODEL` | proxy, voice | `s3-pro` |
> | `FISH_ASR_MODEL` | proxy, voice | `transcribe-2-pro` |
> | `FISH_LATENCY` | proxy, voice | proxy `normal`, voice `balanced` |
> | `FISH_BASE` | proxy, voice | `https://api.fish.audio` |
> | `FISH_PROXY_HOST` / `FISH_PROXY_PORT` | proxy | `127.0.0.1` / `8849` |
> | `FISH_PROXY_API_KEYS` | proxy | none, any client key accepted |
> | `FISH_VOICE_STREAM_TTS` | voice | on (`0` waits for the whole reply) |
>
> `FISH_SPEED` is the default speech speed. The proxy multiplies a `speed` the client sends by it. `s3-pro-free` and `s2.1-pro-free` take only the default speed.
>
> Self-hosted [fish-speech](https://github.com/fishaudio/fish-speech) is `FISH_BASE=http://127.0.0.1:8080`. Full tables: [proxy](packages/proxy/README.md#settings), [voice](packages/voice/README.md#settings).

## <a href="./#gh-dark-mode-only" target="_blank"><img height="18" src="https://octicons-col.vercel.app/container/ffffff" alt="service-dark"></a><a href="./#gh-light-mode-only" target="_blank"><img height="18" src="https://octicons-col.vercel.app/container/000000" alt="service"></a>&nbsp;&nbsp;Run It as a Service

#### <img height="14" src="https://octicons-col.vercel.app/container/22D3EE">&nbsp;&nbsp;Docker

> Docker runs the proxy as a non-root user:
>
> ```sh
> docker build -t fish-audio-suite-proxy:latest .
> docker run --rm -p 127.0.0.1:8849:8849 -e FISH_PROXY_HOST=0.0.0.0 \
>   --env-file /path/to/env --stop-timeout 130 fish-audio-suite-proxy:latest
> ```

#### <img height="14" src="https://octicons-col.vercel.app/cpu/22D3EE">&nbsp;&nbsp;NixOS

> ```nix
> inputs.fish-audio-suite.url = "github:kzndotsh/fish-audio-suite";
> # ...
> services.fish-audio-suite-proxy = {
>   enable = true;
>   environmentFiles = [ "/path/to/fish.env" ];  # FISH_API_KEY lives here, never in the store
> };
> ```
>
> The module runs a hardened systemd service on `127.0.0.1:8849`. Options for `host`, `port`, `autoStart`, `openFirewall`, `gracefulShutdownSeconds` and an `oci` backend are in [`nix/module.nix`](nix/module.nix). The voice app is a package, not a service: `nix run github:kzndotsh/fish-audio-suite#fish-audio-suite-voice`, or install it with `nix profile install`, `environment.systemPackages` or the flake's overlay ([Install](docs/INSTALL.md#with-nix)).

<a href="docs/INSTALL.md"><img src="https://img.shields.io/badge/Compose,_Reverse_Proxies,_Updating-%E2%86%92-22D3EE?style=flat-square&labelColor=2b2b2b" alt="Compose, Reverse Proxies, Updating"></a>

## <a href="./#gh-dark-mode-only" target="_blank"><img height="18" src="https://octicons-col.vercel.app/shield-check/ffffff" alt="reliability-dark"></a><a href="./#gh-light-mode-only" target="_blank"><img height="18" src="https://octicons-col.vercel.app/shield-check/000000" alt="reliability"></a>&nbsp;&nbsp;Reliability

> • <img height="14" src="https://octicons-col.vercel.app/code-square/22D3EE"> **Typed**: Type checked with basedpyright in strict mode, and each package's public API is fully typed. Fish errors are classes such as `FishAuthError` and `FishRateLimitError`, so you catch by type instead of comparing status numbers.<br />
> • <img height="14" src="https://octicons-col.vercel.app/key/22D3EE"> **Quiet Keys**: Keys are left out of `repr()` and `/health`, and nothing reads them at import.<br />
> • <img height="14" src="https://octicons-col.vercel.app/shield-lock/22D3EE"> **Safe Defaults**: A set-but-blank `FISH_PROXY_API_KEYS` stops the proxy from starting instead of silently turning auth off, and a plain-`http` remote Fish base logs a warning.<br />
> • <img height="14" src="https://octicons-col.vercel.app/beaker/22D3EE"> **Strict Tests**: Random order, warnings as errors, network sockets disabled, and CI enforces branch-coverage floors.<br />
> • <img height="14" src="https://octicons-col.vercel.app/milestone/22D3EE"> **Public API**: The names in each package's root `__all__`, plus the proxy's HTTP API. Until 1.0.0 names change freely, with no deprecation period. Details are in [CONTRIBUTING](CONTRIBUTING.md#the-public-api).

## <a href="./#gh-dark-mode-only" target="_blank"><img height="18" src="https://octicons-col.vercel.app/book/ffffff" alt="docs-dark"></a><a href="./#gh-light-mode-only" target="_blank"><img height="18" src="https://octicons-col.vercel.app/book/000000" alt="docs"></a>&nbsp;&nbsp;Documentation

> • <img height="14" src="https://octicons-col.vercel.app/download/22D3EE"> **[Install](docs/INSTALL.md)**: Every way to install and run it: a clone, `uv tool`, Docker, Compose, NixOS.<br />
> • <img height="14" src="https://octicons-col.vercel.app/plug/22D3EE"> **[Integrations](docs/INTEGRATIONS.md)**: Open WebUI, SillyTavern, RisuAI, AIRI, OpenAI SDKs, and the Python library.<br />
> • <img height="14" src="https://octicons-col.vercel.app/stopwatch/22D3EE"> **[Performance](docs/PERFORMANCE.md)**: Where each second of a turn goes, and the settings that make replies come sooner.<br />
> • <img height="14" src="https://octicons-col.vercel.app/code/22D3EE"> **[Examples](examples/README.md)**: Short runnable scripts for the kit, the voice library and the proxy.<br />
> • <img height="14" src="https://octicons-col.vercel.app/tools/22D3EE"> **[Troubleshooting](docs/TROUBLESHOOTING.md)**: Symptoms, the log lines that explain them, and the fixes.<br />
> • <img height="14" src="https://octicons-col.vercel.app/workflow/22D3EE"> **[Architecture](docs/ARCHITECTURE.md)**: How the packages fit together, with diagrams.<br />
> • <img height="14" src="https://octicons-col.vercel.app/list-unordered/22D3EE"> **[Glossary](docs/GLOSSARY.md)**: Barge-in, cues, flushes, AEC and the other terms the docs use.

<a href="docs/INDEX.md"><img src="https://img.shields.io/badge/Docs_Index-%E2%86%92-22D3EE?style=flat-square&labelColor=2b2b2b" alt="Docs Index"></a>

## <a href="./#gh-dark-mode-only" target="_blank"><img height="18" src="https://octicons-col.vercel.app/git-pull-request/ffffff" alt="contributing-dark"></a><a href="./#gh-light-mode-only" target="_blank"><img height="18" src="https://octicons-col.vercel.app/git-pull-request/000000" alt="contributing"></a>&nbsp;&nbsp;Contributing

> ```sh
> uv sync --all-packages --extra cli --extra mcp --group dev --group test
> just check        # every Python gate CI runs: lint, docstrings, types, import contracts, tests with coverage floors
> ```
>
> The same gates without `just`, and what each one checks, are in [CONTRIBUTING.md](CONTRIBUTING.md#run-the-checks).
>
> ```text
> packages/     kit, proxy, voice, daemon
> plugins/      the fish-voice Claude Code plugin (plugins/fish-voice/README.md)
> nix/          NixOS module        Dockerfile    proxy image
> scripts/      developer tools: model and voice evals, mic and VAD checks (scripts/README.md)
> ```
>
> Before you change code, read the [invariants](docs/ARCHITECTURE.md#9-invariants) for the boundaries between the packages, and [CONTRIBUTING.md](CONTRIBUTING.md) for commits and pull requests. Report vulnerabilities privately, as described in [SECURITY.md](SECURITY.md).

## <a href="./#gh-dark-mode-only" target="_blank"><img height="18" src="https://octicons-col.vercel.app/law/ffffff" alt="license-dark"></a><a href="./#gh-light-mode-only" target="_blank"><img height="18" src="https://octicons-col.vercel.app/law/000000" alt="license"></a>&nbsp;&nbsp;License

This project is licensed under the [MIT License](LICENSE). Created by [@kzndotsh](https://github.com/kzndotsh).
