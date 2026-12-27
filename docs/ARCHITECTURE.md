# Architecture

How fish-audio-suite is put together: the four packages, how data moves through them, and where to look when you change something. For setup and usage, see the [README](../README.md). For the rules contributors follow, see [CONTRIBUTING.md](../CONTRIBUTING.md) and the [invariants](#9-invariants) below. For latency, see [PERFORMANCE.md](PERFORMANCE.md).

> [!NOTE]
> Update this file when a module is added, renamed or split, or when a boundary between packages moves.

## 1. Project structure

A uv workspace with four Python packages. The repository root is not a package.

```
fish-audio-suite/
├── packages/
│   ├── kit/                       # pure text and types, no I/O
│   │   ├── src/fish_audio_suite_kit/    # tts, asr, types, http, config, text
│   │   └── tests/                 # incl. golden/kit_api.json (API snapshot)
│   ├── proxy/                     # OpenAI-compatible HTTP server
│   │   ├── src/fish_audio_suite_proxy/
│   │   └── tests/
│   ├── voice/                     # live TTS library + fish-voice CLI
│   │   ├── src/fish_audio_suite_voice/  # tts, asr, capture, session, llm, config, logutil, cli
│   │   ├── tests/
│   │   └── dev.sh                 # runs fish-voice from the checkout
│   └── daemon/                    # per-user voice daemon + fish-voice-daemon CLI
│       ├── src/fish_audio_suite_daemon/
│       └── tests/
├── plugins/fish-voice/            # Claude Code plugin: MCP server config, hooks, skills, output style
├── .claude-plugin/marketplace.json  # lists the plugin for /plugin marketplace add
├── tests/                         # repo-wide: env docs, repo rules, scripts
├── scripts/                       # dev tools: vad_compare, mic_levels, evals
├── docs/                          # INDEX.md lists them all
├── nix/module.nix                 # NixOS module for the proxy service
├── flake.nix, flake.lock          # Nix packages, apps, checks
├── Dockerfile                     # proxy container image
├── .github/
│   ├── workflows/                 # ci, package, release, audit, scorecard, dependency-submission, rerun-stuck, skills
│   ├── actions/gates/             # the shared lint, type and test steps
│   ├── scripts/verifytypes.py     # public API type completeness
│   └── verifytypes-floors.json    # its floors, one per package
├── pyproject.toml, uv.lock        # workspace, tool config, import contracts
├── justfile                       # just check, just layers, ...
├── .env.example                   # every setting, documented
├── .agents/skills/               # finalize (ours); fish-audio-api, fish-audio-sdk (vendored, skills-lock.json)
├── AGENTS.md, CONTRIBUTING.md, SECURITY.md, README.md
```

Each package has `py.typed` and a curated `__init__.py`. The names in a package root's `__all__` are its public API; everything else is internal.

## 2. High-level system diagram

Three programs sit on one shared library. The proxy and `fish-voice` never talk to each other. The daemon sits on top of voice: it drives one `VoiceEngine` for many Claude Code sessions over local HTTP.

```mermaid
flowchart TB
    client["OpenAI-style client<br/>Open WebUI · SillyTavern · SDKs"]
    sessions["Claude Code sessions"]
    mic(["microphone"])
    speakers(["speakers"])
    subgraph suite["fish-audio-suite"]
        direction TB
        proxy["<b>proxy</b><br/>FastAPI + uvicorn<br/>127.0.0.1:8849"]
        voice["<b>voice</b><br/>FishSpeaker library<br/>+ fish-voice CLI"]
        daemon["<b>daemon</b><br/>one VoiceEngine<br/>127.0.0.1, free port"]
        kit["<b>kit</b><br/>text rules · defaults<br/>errors · captions"]
        proxy -. imports .-> kit
        voice -. imports .-> kit
        daemon -. imports .-> voice
    end
    fish["Fish Audio<br/>TTS + ASR"]
    llm["LLM<br/>OpenRouter · OpenAI-compatible · Ollama"]

    client -- "HTTP /v1/audio/*" --> proxy
    sessions -- "MCP tools + hooks, then HTTP /v1/* + SSE" --> daemon
    mic --> voice
    voice --> speakers
    proxy -- "REST" --> fish
    voice -- "REST + websocket" --> fish
    voice -- "streamed chat" --> llm
```

### The voice turn

`fish-voice` runs one loop: listen, transcribe, answer, speak, repeat.

```mermaid
sequenceDiagram
    actor You
    participant Mic as listen + AEC
    participant ASR as Fish ASR
    participant LLM
    participant TTS as Fish TTS<br/>(TTS loop)
    participant Out as speakers

    You->>Mic: speech, in 30 ms frames
    Mic->>ASR: WAV clip, after the end-of-speech silence
    ASR-->>Mic: transcript, judged by asr/outcome.py
    Mic->>LLM: chat history + the new line
    par while the model is still writing
        LLM-->>TTS: tokens, scrubbed and cut into sentences
    and
        TTS-->>Out: audio chunks, played on a worker thread
    end
    You-)Out: talking over the reply stops its voice (barge-in)
```

With `FISH_VOICE_STT=fish-realtime` the first two arrows change: the speech is streamed to Fish's realtime speech to text while it is spoken, and Fish ends the turn, so there is no clip and no upload and transcribe step.

```mermaid
sequenceDiagram
    actor You
    participant Mic as capture.listen.stream_utterance
    participant Fish as Fish realtime
    participant Hear as asr/pipeline.py + asr/outcome.py

    Note over Mic,Fish: no audio sent until there is voice; the first connection opens then and stays open between turns
    You->>Mic: speech, in 30 ms frames
    Mic->>Fish: pre-roll, then each frame, once speech has started
    Fish-->>Hear: the words so far (Interim events)
    Fish-->>Hear: EndOfTurn, or after the silence limit a forced end asks for it
    Hear->>Hear: judged by the same heard_line as a Fish transcript
```

Module by module:

```mermaid
flowchart LR
    dev([microphone]) --> mic["capture.mic + capture.aec"] --> listen["capture.listen"] --> asr["asr.transcribe"] --> hearing["asr.pipeline"] --> history["session.conversation"] --> llm["llm.client / llm.transports"] --> reply["llm.reply"]
    subgraph capture[mic thread]
        mic
    end
    subgraph main[main event loop]
        listen
        asr
        hearing
        history
        llm
        reply
    end
    reply --> scrub
    subgraph tts[fish-tts thread]
        scrub["tts.text"] --> wire["tts.speaker / tts.live_socket / tts.websocket"]
    end
    wire --> playback["tts.playback"] --> spk([speakers])
    playback -. far end .-> mic
    mic --> barge["capture.barge_in"]
    barge -. cancel .-> wire
    wire -. heard text .-> spoken["tts.played_text"] -.-> history
```

| Module | Job |
| --- | --- |
| `session.duplex` | The session loop: asks the turn source for the next line, answers it, settles before the next listen, and reports every step as an event (it prints nothing). Between turns it applies the changes to the chat the turn source passes on, saves, and sends the record as `ChatShown` |
| `session.state` | What a turn and a reply share: `TurnInput` (the session's flags, the mic, the carried clip and the mute switch), `Chat` (the backend, the `Conversation` record, the `HistoryView` that builds each request from it, and a reply written ahead) and `DuplexContext`, which `session_context` assembles from the settings and what the session holds open (the tests build theirs with it too); `session_speaker` builds the speaker from the settings |
| `session.inputs` | Where a turn comes from: `TurnSource`, and `LiveInput`, which adds typed lines, mute, interrupt, changes to the chat (`send`) and whether the user is typing (`note_typing`, `typing`) for the full-screen app |
| `session.commands` | `ChatCommand`, the closed set of changes a display can ask for: `EditReply`, `EditMessage`, `DeleteTurn`, `SetHidden`, `TryAgain`, `Undo`, `OpenChat`, `NewChat`, `RenameChat`, `DeleteChat` |
| `session.signals` | `DuplexSession`: the quit flag and the current turn's cancel flags (`TurnSignals`); quit is sticky, so a turn bound after it starts cancelled |
| `session.events` | `EVENTS`, the bus every step reports on, the typed events (`ChatShown` carries the record and which turns the model is sent), `ExitCode` and `EventQueue` for a display that runs on its own thread |
| `session.cancel` / `session.pause` | Stop flags and telling our own cancellation from an error; cancellable waits and `fish_retries`, the one Fish retry loop for TTS and ASR, which alone decides when the attempts run out |
| `capture.pcm` | The mic format: 16 kHz mono int16 in 30 ms frames (`SAMPLE_RATE`, `FRAME_MS`, `FRAME_BYTES`), and `pcm_rms`, `even_pcm`, `take_frames` and `write_mono_wav`, which writes mono int16 at any rate (`FileSink` saves TTS audio at the TTS rate) |
| `capture.portaudio` | Loads `sounddevice` when a device opens, for the mic and the speakers alike, and turns a missing PortAudio library into `PortAudioMissingError` with install hints |
| `capture.aec` | WebRTC's processor cleans every mic frame: a high-pass filter, automatic gain and noise suppression, plus AEC3 removing the bot's own voice while `tts.playback` sends it as the reference |
| `capture.mic` | The one microphone: `SessionMic` opens PortAudio on the first read and keeps it open until mute or the end of the session. A `mic` thread cleans each 30 ms frame with the echo canceller as it arrives, numbers it and keeps the last two seconds. Listen, streaming and barge-in all read it, and a reader can pick up where another stopped (`position`, `frames(since=...)`) |
| `capture.listen` | Starts and ends an utterance on the frames `capture.scoring` measures, logs what the mic heard in the post-reply cooldown (`cooldown_report`), and turns a mic that cannot open into a fatal `NoTurn` (`mic_failure`) |
| `capture.scoring` | `FrameScorer`, the one per-frame measure every gate uses: each frame's loudness, the voice detector's verdict and the adaptive floor (`capture.energy_floor`) as it stood, plus the throttled `MicLevel` meter. Each gate keeps its own rule on top |
| `capture.vad` | The `Vad` interface (`is_speech(frame, sample_rate)`), the named engines (`webrtc`, `silero`) and `package.module:factory` plugins, chosen by `FISH_VOICE_VAD_ENGINE`. Listen, barge-in and the cooldown log each open a fresh detector through `open_vad` |
| `asr.result` | What every recogniser returns (`Recognised`: the words as a `Transcript`, a `NoTurn` reason, or a `StreamFallback`), and the speech a listen can start from, each saying where it came from: a `BargeIn` clip with the level its gate admitted it at, or a `StreamFallback` |
| `asr.transcribe` | Sends the WAV clip to Fish ASR (`fish_asr`, which returns the cleaned text and, with `FISH_VOICE_HEAR_TONE`, the tone marks Fish heard as an `AsrResult`; the realtime path gets the same from Fish's sound tags, split off by `split_sound_tags`). `transcribe_clip` is the batch recogniser: it times the request, gives it the trace id the reply shares, and turns each failure into a `NoTurn` |
| `asr.turn_stream` | What a streaming recogniser declares (`Recogniser`: its settings name, log label, extra, key, how it opens, the least local silence it needs and its `problem` check), what it says about a turn (`TurnStarted`, `TurnUpdate`, `TurnEnded`, `EagerTurnEnd`, `TurnResumed`, `TurnDropped`), the `TurnStream` interface and the socket reading and closing they share (`SocketStream`) |
| `asr.fish_realtime` | Fish's realtime speech to text (`transcribe-stream-2`): MessagePack frames in both directions, read into the same turn messages; `FishRealtimeSession`, the one connection a session keeps across turns and tells the conversation; and its `Recogniser` (`FISH_REALTIME`) |
| `asr.backends` | The registry: each streaming recogniser by its `FISH_VOICE_STT` name |
| `asr.streaming` | One turn streamed to the recogniser the registry names: the mic gate feeds frames to the connection, and the recogniser says when the turn is over |
| `llm.speculate` | A reply written ahead of time for a turn the recogniser thinks is probably over: held back, then used if the same words are confirmed (kit's `is_same_utterance`), or thrown away |
| `asr.pipeline` | Runs one listen: the streaming recogniser or a clip for Fish ASR, the carried clip it starts from, the hand-over to Fish ASR when a stream fails, and, with the turn check on, the loop that carries a turn across clips |
| `asr.outcome` | Judges every recogniser's outcome the same way (`heard_line`): quit (`is_quit_utterance`, whole-utterance goodbyes from `DEFAULT_QUIT_PHRASES`), failures, hallucinations, fillers, a "yeah" said over the reply, stale repeats. Builds the `HeardLine` the loop acts on |
| `asr.turn_check` | The end-of-turn check on the Fish path: `OpenTurn` (the words so far across clips), the short and long silence tunes, and `Reopened`, the mic listening for a continuation while a clip is transcribed |
| `session.conversation` | `Conversation`: the record of a session, the system prompt and every `Turn` (an id, the user line, the heard `Reply` and a hidden flag). Merges unanswered user lines, records a reply (`add_reply`): whole when its voice was stopped, else what the model wrote of the heard part, and takes edits, hides and deletes, each undoable; it converts to and from JSON. `HistoryView` builds each request from it: the last visible turns, dropped a quarter of `FISH_VOICE_HISTORY_TURNS` at a time, with the cues stripped from replies older than `FISH_VOICE_HISTORY_CUE_TURNS`, and, for one request, the tone note and a note naming the exclamation the last two replies both opened with |
| `session.chat_store` | Saved chats, one JSON file each: `ChatFile` names a new chat's file and writes the record atomically (a temporary file, fsync, rename), `load_chat` reads one back, `list_chats` summarizes a folder newest first (with each chat's title and newest reply), `chat_title` names a chat (the name the user gave it, else its first line), `rename_chat` and `delete_chat` change another chat's file for the session loop, and `find_chat` resolves `--resume`. `Chat.save` in `session.state` writes after each turn, off the event loop |
| `llm.client` / `llm.transports` | Streams tokens from the chat model, with retry. `llm.client` is the same for every provider except that it picks the backend; `llm.transports` holds each provider's wire format and OpenRouter's `:nitro` routing, model check and usage report. A request no retry can fix (401, 402, 404, no providers) raises `ChatUnusableError` and ends the session |
| `llm.reply` | Asks the model for the reply and speaks it. `_TokenPipe` hands tokens to the TTS thread. Starts and drops a reply written ahead of time (`start_speculation`, `drop_speculation`), built the way the reply's own request is |
| `tts.text` | The text events Fish is sent: a whole reply cut into pieces, or a streamed one held, shaped with the turn's `CueStyle` and cut as it arrives. Each piece gets the carried mood unless the model is directed |
| `tts.speaker` / `tts.turn` / `tts.live_socket` / `tts.websocket` | One Fish session per turn, on a socket kept open between turns: text and flush out, audio chunks back. The speaker asks Fish for the format the sink declares (`audio_format`, PCM when a sink does not say) |
| `tts.audio_chain` / `tts.loudness` | `AudioChain` fades each sentence's edges (`tts.declick`), gives it the call character when one is set (`tts.call_character`), and then levels it; `LoudnessMatch` is one smoothed gain and a soft limiter that bring a reply's speech to a target level as it streams |
| `tts.playback` | Writes ~30 ms slices to the speakers on a worker thread. The sink names `FISH_VOICE_PLAYBACK` takes are in `config.playback_kind`, beside the settings |
| `capture.barge_in` | Watches the mic on its own thread while audio plays; loud voiced frames cancel the turn, unless they ring down from a peak far over the need the way a knock on the mic does (the listen's `IMPULSE_*` ratios against a peak that fades each frame), and `BargeGate.clip()` is the `BargeIn` the next listen starts from. With a `BargeJudge` (`FISH_VOICE_BARGE_JUDGE=fish`) it passes every watched frame on, and a trip waits for the judge's verdict before cancelling. Decides how long to wait out speaker bleed: `BargeTune.aec_bleed_delay_s` when `EchoCanceller.available()`, `BargeTune.bleed_delay_s` otherwise |
| `tts.played_text` | Estimates what was heard (`spoken_so_far`), maps it back to what the model wrote (`heard_written`) for the record of a failed or quit reply, and cuts the unheard rest for a resume (`unheard`) |

> [!TIP]
> Two threads matter. The LLM streams on the main asyncio loop. Every Fish TTS turn runs on one loop of its own in a `fish-tts` thread, so a slow or cancelled Fish stream can never stall the LLM, and the socket a finished turn leaves open is still usable by the next: a socket belongs to the loop that opened it. Around them, PortAudio's callback only queues raw blocks, and the `mic` thread cleans and keeps every frame. A recording runs in a worker thread that the main loop awaits, and the barge-in gate watches the mic on a thread of its own.

### The proxy request

```
POST /v1/audio/speech (OpenAI JSON)
  → body_limit.py: cap the body before any route reads it
  → server.py: client key check (FISH_PROXY_API_KEYS), a route dependency
  → speech.py read_speech: parse the body, resolve the model once, shape the
    text with its CueStyle, and decide junk
  → junk text? return local silence (audio.py), never call Fish
  → no FISH_API_KEY? 503
  → speech.py fish_tts: the Fish TTS body (JSON, or MessagePack with clips)
  → upstream.py fish_send: shared httpx client, bounded retry with Retry-After
  → stream Fish's audio back to the client as it arrives

POST /v1/audio/transcriptions (multipart or JSON)
  → transcribe.py read_asr_request: parse the upload, options and reply format
  → no FISH_API_KEY? 503
  → transcribe.py fish_asr_request: model, pro-field gating, language hint
  → upstream.py fish_send → Fish /v1/asr
  → transcribe.py transcription_reply: kit clean_transcript, phrases.py
    caption cues → json | text | verbose_json | srt | vtt
```

Every refusal on the way is raised as a `ProxyError` (`errors.py`); the app's one exception handler turns it into the OpenAI error envelope.

## 3. Core components

There is no frontend. The user-facing parts are an HTTP API (the proxy) and a terminal program (`fish-voice`).

### 3.1. fish-audio-suite-kit

- **Description:** shared, pure functions and types. It holds every rule that both programs need, so it is written once: scrubbing markdown and thoughts out of TTS text, Fish `[cue]` tags, sentence cuts and stream holds for streaming TTS, ASR cleanup and hallucination checks, whether a transcript looks like a finished turn, the tone marks Fish ASR leaves in a transcript, the Fish error shape and retry policy, settings defaults and env readers, caption formatting, and W3C trace headers.
- **Technologies:** Python 3.12+, standard library only (no runtime dependencies).
- **Deployment:** a wheel. Proxy and voice pin kit to its current minor release (`>=0.2,<0.3` for 0.2.x), which `just release-prep` moves; in the workspace the local source is used.
- **Layout:** the root holds `__init__.py`, whose `__all__` is the only supported import path, and `_version.py`. Every other module sits in one of six subpackages, keeping its name; each subpackage's `__init__.py` says what it holds and exports nothing.
- **Key modules by subpackage:**
  - `tts`: `cue_style` (`CueStyle`: how cues are shaped for one model, and the one call that shapes text), `scrub_tts`, `stream_holds`, `cuts`, `cues`, `dialogue`, `junk`.
  - `asr`: `asr_text`, `turn`, `captions`.
  - `types`: `catalog` (the models, modes and Fish ranges, with each model's traits in one table), `defaults` (`SuiteDefaults`), `literals`, `payloads`.
  - `http`: `http_errors`, `trace_context`, `urls`.
  - `config`: `env`, and the private `_values` (number and on/off parsing).
  - `text`: `timing` (`elapsed_ms`), and the private helpers `_charsets` (every stop, closer and emphasis mark), `_single_pass` and `_speech_floor` (the one "too little speech" floor).

### 3.2. fish-audio-suite-proxy

- **Description:** an OpenAI Audio API in front of Fish Audio, so apps that speak OpenAI's TTS and speech-to-text APIs can use Fish voices without code changes. It maps model names (`tts-1`, `whisper-1`) onto Fish models, scrubs text, retries politely and streams audio back.
- **Technologies:** FastAPI, uvicorn (with uvloop and httptools), httpx, ormsgpack (reference-audio bodies), python-multipart.
- **Deployment:** `fish-audio-suite-proxy` on `127.0.0.1:8849` by default; the Docker image; or the NixOS module (`nixosModules.proxy`, a native systemd service or an OCI container).
- **Key modules:** `server` (app, lifespan, routes, client key and Fish key checks), `settings` (one validated settings object, read once; `/health` is derived from it), `speech` (a speech request end to end), `transcribe` (a transcription end to end), `upstream` (`fish_send` with retry, and the trace and model headers), `phrases` (Fish word segments grouped into caption cues), `request_body` (the JSON object, loose fields and base64 audio of a request), `audio` (the formats a client may ask for, and silence), `models` (model ids and aliases), `errors` (`ProxyError` and the error envelope), `body_limit`.

### 3.3. fish-audio-suite-voice

- **Description:** two things in one package.
  - A **library**: `FishSpeaker.speak(text, sink)` and `speak_stream(tokens, sink)` run one Fish TTS websocket turn on the shared `fish-tts` thread and loop, and write audio to a `PlaybackSink` (speakers, a file, stdout or mpv).
  - **`fish-voice`**: a full-duplex voice chat built on the library, with mic cleanup (echo cancellation, automatic gain, noise suppression), a voice detector, Fish ASR or Fish realtime, an LLM, streamed Fish TTS and barge-in.
- **Technologies:** websockets (the Fish TTS socket, kept open between turns, in the SDK's message format), fish-audio-sdk (its request and event types, errors and ASR), httpx (ASR, OpenAI-compatible SSE), numpy, loguru. The `cli` extra adds sounddevice (PortAudio), webrtcvad-wheels, pywebrtc-audio (WebRTC's audio processor) and the openrouter SDK. The `silero` extra adds pysilero-vad (`FISH_VOICE_VAD_ENGINE=silero`), the `tui` extra adds textual, and the `fish-realtime` extra names the streaming recogniser (Fish realtime speech to text); websockets is a base dependency, and an adapter imports it when a connection opens.
- **Deployment:** runs on the user's machine: `uv run --package fish-audio-suite-voice --extra cli fish-voice`, `./packages/voice/dev.sh`, or the flake app `fish-audio-suite-voice`.
- **Layout:** the package root holds `__init__.py`, whose `__all__` is the public API, and the `engine` module (the headless API). Every other module sits in one of eight subpackages, one per domain, and each subpackage's `__init__.py` says what it holds and exports nothing.
- **Key modules by subpackage** (the import order between them is the `voice-direction` contract in `pyproject.toml`; see [the invariants](#package-boundaries)):

| Subpackage | Modules |
| --- | --- |
| `engine` (a root module, the headless API) | `VoiceEngine`, with `Utterance`, `SpeakResult` and the `Transcriber` seam: `listen(timeout_s)` records one VAD utterance (`capture.listen.record_utterance`), hears it with Fish batch ASR and judges it with `asr.outcome.classify_transcript`; `speak(text or chunks)` plays through `FishSpeaker` with a `BargeGate` watching the shared mic, and a barge-in keeps its clip for the next `listen`; `play(pcm, sample_rate=)` plays a short sound through the same sink, so the echo canceller hears it; `stop()` is thread-safe and never takes the lock that serializes `listen`, `speak` and `play`. It has no LLM, history or screen, reports through `session.events.EVENTS` (one engine per process) and sits above `capture` and `tts` in the `voice-direction` contract, for a daemon to drive |
| `tts` (speech out) | `speaker` (`FishSpeaker`, and the one place the SDK `TTSConfig` is built), `turn` (one turn through the shared retry loop, `turn_failure` which decides what is retried, and `run_on_tts_loop`, the one loop every turn runs on), `live_socket` (`LiveSocket`, the Fish realtime socket behind the `FishSocket` seam, and `FishLink`, which keeps it open between turns), `websocket` (`TurnSpec`, `FishSocket`, websocket pump, `TtsResult` and the heard text), `text` (the text events for a whole or streamed reply), `tune` (`TtsTune`, the Fish TTS settings `FishSpeaker` takes as one value), `audio_chain` (fade, call character, then level, before the sink), `call_character` (`CallCharacter`, a small room, gentle levelling and no rumble, so a reply sounds like a VoIP call), `declick` (fades the start and end of each sentence that meets silence), `loudness` (levels the reply), `playback` (the sinks and the format each takes), `played_text` (what was heard of a reply), `reply_mark` (`ReplyMark`, when the reply's own voice last played, which the speaker sink marks and barge-in reads), `room_tone` (`RoomTone`, the quiet bed of room sound), `speaker_line` (`SpeakerLine`, the speaker output kept open for the session with room tone under it) |
| `asr` (speech recognition) | `transcribe` (the clip sent to Fish ASR, and the batch recogniser), `pipeline` (runs a listen), `outcome` (judges what was heard), `result` (what a recogniser returns, and carried clips), `turn_check` (end-of-turn check), `turn_stream` (the `Recogniser` spec, the turn messages, the `TurnStream` interface and the shared socket), `fish_realtime` (Fish realtime adapter), `backends` (the registry), `streaming` (one turn streamed to the chosen one) |
| `capture` (audio in) | `pcm` (the format and its helpers), `portaudio` (the device loader), `mic` (`SessionMic`), `aec` (`EchoCanceller`), `vad`, `scoring` (`FrameScorer`, the per-frame measure every gate shares), `energy_floor` (`AdaptiveFloor`), `listen`, `barge_in` (`BargeGate`) |
| `session` (the duplex loop) | `duplex` (the loop; it only emits), `state` (by who uses what: `TurnInput`, the mic side a turn source gets; `Chat`, the backend, the `Conversation`, its `HistoryView` and a reply written ahead; `DuplexContext`, what the ASR pipeline and the reply get; `CarryOver`), `inputs` (`TurnSource`, and `LiveInput` for typed lines, mute and changes to the chat), `commands` (the changes a display can ask for), `signals` (cancel and quit flags; quit is sticky, so a turn bound after it starts cancelled), `events` (`EVENTS`, the typed events a display follows, `ExitCode` beside `Bye`, `EventQueue`, the keys and actions), `conversation`, `cancel` (stop flags, `any_of`, telling our own cancellation from errors, and the two exception-group walks: `all_cancel_noise`, `first_real_error`), `pause` (cancellable waits and `fish_retries`, the Fish retry loop TTS and ASR share; an attempt returns `Retry` with what it gives up as, and the loop decides when no attempt is left), `latency` (`LatencySnapshot`, and the turn and session summary lines) |
| `llm` (the chat model) | `client` (`ChatBackend`, the 429 retry, the cut-off continuation, stats; it only picks the backend, and `transports` owns the OpenRouter specifics), `transports` (OpenRouter SDK or httpx SSE, each event read into one `ChatChunk`; a refused request raises `ChatHttpError`, and one no later turn could pass `ChatUnusableError`; OpenRouter's `:nitro` route, model check, provider and cost report), `reply` (answer and speak), `speculate` (a reply written ahead of time), `messages` (`ChatMessage`, one chat message as OpenAI-style APIs take it, and `ChatRole`), `prompt` (the default system prompts, built from the kit's cue tables and picked with `CueStyle`), `tune` (`LlmTune`, whose backend follows its base's host; the provider table `LLM_PROVIDERS`) |
| `config` (settings) | `settings` (`VoiceCliConfig`, the tunes plus the settings only the CLI uses; `VoiceCliConfig.prompt`, the system prompt text, decided where the prompt is read; `sink_latency`, which alone decides `auto`), `tune` (listen, barge, turn, AEC and STT tunes, and the impulse constants the listen tune and `capture.listen` share), `env` (the one family of environment readers, `check_range`, and `IntSetting`, `FloatSetting` and `ChoiceSetting`, which declare a setting's variable, default and bounds once for both `from_env` and the tune's own check), `dotenv` (`load_dotenv`), `playback_kind` (the sink names) |
| `logutil` (logging) | `debug` (what every step logs through: the debug level, `debug`, `trace`, `warn`, the turn clock, and `on_terminal_line`, which lets the plain display close its reply line first), `format` (the tag, the time columns and the colours of a line), `file` (the run's file), `setup` (`configure_voice_logging`, `forward_logs` for a display's log pane, `mirror_conversation` for the file), `meta` (what a log line may show of a payload) |
| `cli` (the `fish-voice` command) | `main` (start-up: the preflight checks, then one runtime both run modes use), `console_sink` (the plain terminal display, one subscriber that `main` attaches; it owns the open reply line), `session_view` (`reduce_view` folds the state, the reply, the recent turns' timings, how much of the chat the model is sent and the exit code into one immutable `SessionView`; `SpeechScale` and the drawing helpers), `tui` (the Textual app, `fish-voice --tui`, with `tui.tcss`; needs the `tui` extra: the title line, the state line with its level meter, the composer with its typed-line recall, the app keys and the command palette), `history_pane` (its conversation pane: the recorded turns and the turn in progress as heard, without cues, each message a `Bubble`, yours on the right and the reply on the left; selection, the edit keys, and clicks on a recorded turn's bubbles and its action hint, which carry the action in their style's meta; `fade_at` fades the rows in view toward the top of the pane, recomputed only when it scrolls, resizes or the selection changes), `turn_editor` (the editor the pane opens in place of a reply or the user's line), `chat_screens` (its dialogs: the saved chats, with search, rename and delete, and the keys; `printable` and `spoken`, how untrusted text and a reply are shown), `diagnostics` (the F12 screen: timings, the log, the reply as Fish read it, the session's models and how much of the chat the model is sent), `wording` (`with_detail`, `short_model`, `transport_failure`) |

### 3.4. fish-audio-suite-daemon

- **Description:** the backend of the `fish-voice` Claude Code plugin (`plugins/fish-voice/`). One daemon per user owns the mic and the speaker through a single `VoiceEngine`, and many sessions share it: they speak, listen or converse over authenticated loopback HTTP, and follow what happens on a Server-Sent Events stream. It has no LLM, no history and no screen.
- **Technologies:** the standard library only (`http.server.ThreadingHTTPServer`, `json`, `secrets`, `threading`, `urllib`, `argparse`, `tomllib`), on kit and voice. The one exception is the MCP server, behind the optional `mcp` extra (`fish-audio-suite-daemon[mcp]`, the `mcp` SDK 2.x): the daemon never imports it, and it is a module of this package rather than another package because it only forwards to `DaemonClient` and shares the daemon's release.
- **Deployment:** runs on the user's machine: `fish-voice-daemon start` spawns `serve` detached, which binds `127.0.0.1` on a free port and writes `daemon.json` (port, bearer token, pid) into a user-only folder (`$XDG_RUNTIME_DIR/fish-voice/`, else the user state folder). Clients read that file.
- **Key modules** (the import order is the `daemon-direction` contract in `pyproject.toml`): `cli` (the `fish-voice-daemon` commands, including `play` and `hush`, which hooks run and which exit 0 quickly when no daemon runs) and `mcp_server` (`fish-voice-mcp`: `VoiceBridge` words each daemon answer for Claude, starts the daemon and retries once when it is not running, and turns daemon errors into advice; `build_server` registers the six tools), `doctor` (local checks, no network), `runner` (`Daemon`: bind, publish the state file, serve, idle exit, clean up; the single-instance check) and `launch` (`start_background`: spawn a detached `serve` and wait for it, for `start` and the MCP server), `server` (`DaemonHttpServer`: Origin and Host rejection, the bearer check, routes, the event stream and the `/v1/events/poll` long poll) and `client` (`DaemonClient` and `DaemonError`, `find_running`, used by the CLI and the MCP server), `service` (`DaemonService`: speak, streamed speech, listen, converse, play, mute, the floor, the toggle and always-on listening, and the notes of attached hands-free mods, with no HTTP), `hub` (`EventHub`, a bounded queue per client that drops the oldest, and a 512-event replay window for `poll`), `engine_port` (`EnginePort`, the Protocol a fake engine satisfies in tests), `config` (`daemon.toml` and the folders), `state` (the state file and its permissions), `protocol` (`PROTOCOL`, the limits and the closed sets) and `earcons` (the four tones, made from sine waves; `play` sends them through the engine, so the echo canceller hears them). The package root and the CLI import the voice engine only when a daemon runs, so a hook's `play` starts in about 0.1 s.
- **Boundaries:** it never imports the proxy, and neither kit nor voice imports it. The protocol version is `PROTOCOL` in `protocol.py`; a change a client can see bumps it.

### 3.5. The fish-voice plugin

- **Description:** a Claude Code plugin in `plugins/fish-voice/`, listed by `.claude-plugin/marketplace.json`. It adds little code of its own, a few scripts and the hands-free mod: it wires Claude Code to the daemon. `.mcp.json` runs `scripts/fish-voice-mcp.sh`, which starts `fish-voice-mcp` through `scripts/fish-voice-daemon.sh`: `uvx` from a pinned git ref of this repository (the daemon with its `mcp` extra, with kit and voice from the same ref), or the checkout that `FISH_VOICE_SOURCE` names; `plugins/fish-voice/hooks/hooks.json` starts the daemon on `SessionStart` and on each `UserPromptSubmit` (`scripts/fish-voice-start.sh`; the mod cannot start a process), plays earcons on `Notification`, `PermissionRequest`, `Stop` and `StopFailure`, hushes on `Interrupt`, tells the daemon which tool runs on `PreToolUse` and that the turn ended on `Stop` and `StopFailure` (`fish-voice-daemon working`, for the spoken holding phrases of `packages/daemon/src/fish_audio_suite_daemon/holding.py`), and reads the last answer aloud on `Stop` when `speak_mode` is `final` (`plugins/fish-voice/scripts/speak_final.py`); the skills `fish-voice` and `setup`, and the opt-in output style `voice`, tell Claude how to talk.
- **Settings:** `userConfig` (`fish_api_key` sensitive, `voice_id`, `listen_mode`, `speak_mode`) reaches the MCP server's environment as `FISH_API_KEY`, `FISH_VOICE_ID`, `FISH_VOICE_DAEMON_LISTEN_MODE` and `FISH_VOICE_SPEAK_MODE`, and the hooks as `CLAUDE_PLUGIN_OPTION_*`.
- **The hands-free mod** (`plugins/fish-voice/hooks/hands-free.js`, listed under `modules` in `plugins/fish-voice/hooks/hooks.json`; pure helpers in `plugins/fish-voice/hooks/lib/`, tests in `plugins/fish-voice/tests/`) runs inside Claude Code and reaches the daemon only through `$.http.fetch`, after finding its port and token in the state file through `$.fs`, in the folder the daemon's `state_dir` (`packages/daemon/src/fish_audio_suite_daemon/config.py`) picks, refusing a folder that is a link as `state.py` does. A mod's fetch returns once the body is complete, so it cannot read the SSE stream: a `$.clock.every` timer drives one long poll at a time on `GET /v1/events/poll` (reconnecting with a doubling wait, 1 s to 30 s), and the session start hook never waits on it. A `turn.step` generator (main conversation only) hands each text chunk to a sentence buffer that drops code and tables, and a queue drains to `POST /v1/speak/stream` in order, so the stream never waits on the network; one daemon stream per model request, so the microphone is free between tool steps. An `utterance` event for the session becomes `$.prompt.submit({ asUser: true })` when Claude is idle and `{ wait: false }` while a turn runs; a submit refused after Esc is kept, shown as "type anything to resume voice", and sent again on the next turn. A barge-in cuts the audio in the daemon (which then listens for the words itself and publishes them as an `utterance` with `barge_in`); the mod ends the turn with `$.turn.abort` when the words open with a stop or change-of-task phrase, or on every barge-in with `barge_in: abort-turn`. The mod also tells the daemon it is attached (`POST /v1/mod`, repeated every minute) so the MCP `speak` tool and the end-of-turn reading stay quiet for a session whose mod speaks everything.
- **Boundaries:** all audio goes through the daemon, never a hook's own process, because echo cancellation only knows what the daemon played. Hooks are quiet, offline and always exit 0. The plugin has no top-level `bin/`, which claude.ai refuses. The ref in `scripts/fish-voice-daemon.sh` is the release tag, moved by `just release-prep` and checked against `plugin.json` by `tests/test_plugin.py`.

## 4. Data stores

> [!IMPORTANT]
> There is no database. `fish-voice` saves each chat to a JSON file (`FISH_VOICE_SAVE_CHATS=0` turns it off). Nothing else is written to disk unless you ask for it: a log file per run with `FISH_VOICE_LOG_DIR`, or audio through a library `FileSink`.

- **Chat history:** a `Conversation` in memory (on the session's `Chat`) that keeps every turn, hidden ones included. Each request is built from it by `HistoryView`: the system prompt pinned, then the last visible turns up to `FISH_VOICE_HISTORY_TURNS`, dropped a quarter at a time so the cached start of the prompt survives several turns.
- **Saved chats:** one JSON file per chat (`session.chat_store`) in `FISH_VOICE_CHAT_DIR`, by default `$XDG_DATA_HOME/fish-audio-suite/chats`: `Conversation.to_json` (with the name the user gave the chat, if any) plus the `started` and `updated` times, written whole after each turn and each change the user asks for by the session loop, its only writer. The write goes to a temporary file in the same folder, is flushed to disk and renamed over the old file, so a crash leaves the last good copy. The folder is 0700 and each file 0600. `--resume` reads one back and goes on writing to it, under the system prompt set now. The undo history is not saved.
- **Settings:** read from the environment and an optional `.env` file once at startup. Voice keeps them in frozen tunes gathered on one `VoiceCliConfig`, and the proxy in one object on `app.state.settings`.
- **Audio:** streamed through memory. A `FileSink` writes a file only when a library caller asks for one.

## 5. External integrations

| Service | Purpose | Method |
| --- | --- | --- |
| Fish Audio TTS | Speech for both programs | Proxy: REST `POST /v1/tts` (JSON, or msgpack with reference audio). Voice: the live websocket `/v1/tts/live`, opened with `websockets` and spoken in `fish-audio-sdk`'s message types (minimum 1.9.0) |
| Fish Audio ASR | Speech-to-text | REST `POST /v1/asr`, multipart. Voice can instead stream to the websocket `/v1/asr/realtime` (`transcribe-stream-2`). Model `transcribe-2-pro` or `transcribe-1-pro` (`transcribe-1` retires on December 31, 2026) |
| OpenRouter | Default LLM for `fish-voice` | The `openrouter` SDK, streamed; sends `provider.sort` (latency by default) and attribution headers |
| Any OpenAI-compatible server | Alternative LLM (Experiential, a self-hosted server, Ollama) | httpx Server-Sent Events against `/chat/completions` |

Keys stay with their own host. Each named LLM provider reads only its own key variable, a known provider's key goes only to its own host, and the automatic key is sent only over https.

## 6. Deployment and infrastructure

- **Hosting:** self-hosted only, with no cloud provider required. The proxy runs wherever Python, Docker or NixOS runs. `fish-voice` runs on a desktop with a microphone and speakers.
- **Packaging:** wheels built with `uv build --all` (hatchling); a Docker image (`python:3.12-slim-bookworm`, non-root user, `/health` healthcheck); and Nix packages, apps and a NixOS module from `flake.nix`.
- **Releases:** 0.x releases are pre-releases; 1.0.0 is the first stable one. A `v*` tag makes `package.yml` build, test and attach the binaries and installers to a GitHub release (marked pre-release for 0.x). `release.yml` publishes the wheels to PyPI only when the repository variable `PYPI_PUBLISH` is `true`.
- **CI/CD:** GitHub Actions.
  - `ci.yml` runs the shared gates on Python 3.12, 3.13 and 3.14: ruff, pydoclint, basedpyright, type-completeness floors, the import-linter contracts, and pytest with coverage floors.
  - It also tests the lowest supported dependency versions, lints the workflows with zizmor, builds the wheels (`twine check`), runs `nix flake check`, and builds the Docker image and checks `/health`.
  - Separately, CodeQL scans the code, and `scorecard.yml` runs the OpenSSF Scorecard. `audit.yml` runs pip-audit on the exported lock for pull requests that touch it, and weekly. `dependency-submission.yml` feeds GitHub's dependency graph on a push to `main` when `uv.lock` changes. Dependabot updates actions, uv, Docker and Nix with a 7-day cooldown.
  - `rerun-stuck.yml` reruns the failed jobs of a CI or Package run, at most twice, when its only failures are jobs GitHub cancelled without ever giving them a runner. Hosted macOS jobs hit this ([actions/runner#4833](https://github.com/actions/runner/issues/4833)).
  - `skills.yml` updates the vendored Fish Audio skills (with their `references/` pages) from the fishaudio/docs repository every Monday with the `skills` CLI and opens a pull request when they changed, dispatching CI on it, since a pull request the workflow token opens starts no workflows itself.
- **Monitoring and logging:**
  - The proxy logs through Python logging (uvicorn access log plus two lines per speech request) and exposes `GET /health`. Request text is logged only with `FISH_PROXY_LOG_TEXT`.
  - `fish-voice` logs through loguru: `--debug` for events and `--trace` for mic heartbeats, websocket events and HTTP lines. `FISH_VOICE_LOG_DIR` (or `--log-dir`) also writes every line at the most detailed level, plus what was said, to a private file per run, whatever the screen shows: `logutil.debug.debug` and `logutil.debug.trace` write straight to it (`logutil.file`) when the screen is not showing them, and sinks for the screen skip records marked file-only. `logutil.setup.configure_voice_logging` chooses the sinks once at start-up; `logutil.format` lays out every line, on the terminal and in the file, the same way. `logutil.resources` writes `proc.*` lines while a session runs (every `FISH_VOICE_LOG_RESOURCES_S`, at each turn's end and at the session's end): CPU, memory, threads, event-loop lag and GC pauses, from the standard library. Every line also goes, as a JSON object, to a `.jsonl` beside the log (`logutil.jsonlog`): its event name, the run's session id, the turn number and trace id (`logutil.format.set_turn_trace`), and each `key=value` number as a field with its unit in the key. `logutil.boot` logs start-up phases once each until the first listen, `session.latency.LatencySnapshot.metrics_line` gives each turn `turn.metrics` under the names LiveKit and Pipecat use (`eou_delay`, `llm_ttft`, `tts_ttfb`, `e2e`), and `logutil.resources.watched_process` re-arms `faulthandler`'s watchdog from the loop, so a stuck loop dumps every thread's stack to `<log>.stacks.txt`.
  - Each turn has one W3C trace id. It goes to Fish ASR in the `traceparent` header, and to OpenRouter in the request's `trace` field, so a turn can be followed across services. Fish TTS gets it on the socket's upgrade, so a socket kept open between turns carries the trace of the turn that opened it.

## 7. Security considerations

> [!CAUTION]
> The proxy spends your Fish credits for any client that can reach it. Without `FISH_PROXY_API_KEYS`, keep it on loopback.

- **The daemon:**
  - It listens on loopback only. Every request needs the bearer token from the state file (mode 0600, in a mode 0700 folder), compared in constant time. A request with an `Origin` header, or a `Host` that is not `127.0.0.1` or `localhost` with the daemon's port, is refused first, so a web page cannot reach it, even by DNS rebinding. Bodies are capped at 1 MiB.
  - The token never leaves the machine and is not logged; the client ignores proxy environment variables so it cannot be sent through one.
- **Authentication:**
  - The proxy has optional client keys (`FISH_PROXY_API_KEYS`, sent as a Bearer token). A set but empty value refuses to start, rather than silently turning authentication off.
  - Without keys it accepts any client, so it binds to loopback by default.
  - It sends upstream with the operator's `FISH_API_KEY`, which is read in the lifespan, never at import.
- **Authorization:** none beyond the client key; every valid key has full access.
- **Data in transit:** https to Fish and to LLM providers. A plain `http` base on a non-loopback host only warns, because self-hosting on a LAN is legitimate.
- **Secrets:** key fields use `repr=False` and are never logged or shown in `/health`. Debug metadata strips `Authorization`, cookies and message bodies.
- **Hostile input:**
  - Request bodies and text length are capped.
  - Multipart forms are always closed.
  - Text helpers run in linear time on adversarial input, with regression tests that time them.
  - Deeply nested JSON is a 400, not a crash.
  - A transport error never reaches a client; it gets a fixed 502 or 504 message.
- **Supply chain:** pinned lockfile, pip-audit, CodeQL, zizmor, CycloneDX SBOM on release. See [SECURITY.md](../SECURITY.md) for reporting.

## 8. Development and testing

- **Setup:** `uv sync --all-packages --extra cli --group dev --group test`. Details in [CONTRIBUTING.md](../CONTRIBUTING.md).
- **All gates:** `just check` runs lint, docstrings, types, public API types, the import contracts (`just layers`) and tests with the CI coverage floors.
- **Testing:**
  - pytest with random ordering, warnings as errors, and the network blocked (`--disable-socket`; Unix sockets are allowed for asyncio).
  - Hypothesis property tests for streaming and spoken-prefix logic.
  - Doctests run in kit docstrings.
  - Timing guards are marked `perf` and can be skipped with `-m 'not perf'`.
- **Code quality:**
  - ruff (lint and format, including docstring rules).
  - pydoclint for NumPy-style docstrings.
  - basedpyright in strict mode, plus `verifytypes.py`, which keeps public API type completeness at 100%.
  - import-linter, which checks the package and module import order in `pyproject.toml`.
  - The golden file `packages/kit/tests/golden/kit_api.json` makes every kit API change visible in review.
- **Changing the full-screen app:** `textual run --dev` reloads the CSS on save, and `textual console` shows prints and logs, which stdout cannot while the app owns the terminal. It needs a modern terminal: macOS's Terminal.app is limited to 256 colors and misaligns box characters, so use iTerm2, Kitty, WezTerm or Ghostty there.
- **Without hardware:** tests fake the microphone, speakers, Fish and the LLM. `scripts/vad_compare.py` plays a saved recording through the barge-in gate with each voice detector, and with `--process` runs it through the app's mic cleanup first. `fish-voice --smoke` synthesizes one line with Fish into a WAV file, which checks the key, voice and network without a microphone or speakers.

## 9. Invariants

The rules most easily broken, each with its reason. Rules enforced by a check live in that check (`tests/test_repo_rules.py`, `tests/test_docs_env.py`, the import contracts) and are not repeated here; what follows depends on review, or carries a why a test name does not.

### Package boundaries

- **Imports point one way, and a module goes in the lowest row it fits.** The layering is the `[tool.importlinter]` contracts in `pyproject.toml` (`just layers`). The rows cut across subpackages: a subpackage groups modules by domain, and a row says what a module may import.

### Listening

- **One mic stream for the session, and every reader goes through it.** `SessionMic` opens the input on the first read and keeps it open between readers. Listen, streaming, the turn check's continuation, barge-in and the cooldown log all read its frames, picking up by `position` where another stopped. Opening a stream per read lost the audio between readers, such as the start of the words that tripped a barge-in. Do not open a second input stream.
- **Every frame is cleaned once, in order, as it arrives.** The `mic` thread runs `EchoCanceller.clean` on each frame whether or not anyone is reading, so AEC3 sees the mic and the speaker in step and the gain and noise estimates follow the room between replies. A reader never cleans a frame again. Every level a gate measures (`FISH_VOICE_BARGE_RMS`, the listen floor) is therefore after automatic gain, and changing `FISH_VOICE_AGC` moves them (issue #58). With `FISH_VOICE_UNPROCESSED_TURN_AUDIO` and gain or noise suppression on, `clean` runs two processors (high-pass and echo cancellation, then gain and noise suppression) and returns a `MicFrame`: bytes that are the processed frame, carrying the frame before gain and noise suppression. Otherwise, or when the second processor fails on a frame, it returns plain bytes, and `turn_audio` gives the frame itself. Readers that detect turns (the stream to Fish realtime, the Fish barge-in judge, the prosody shadow judge) take it with `capture.pcm.turn_audio`, and every other reader is unchanged. A barge-in clip keeps both (`BargeIn.turn_pcm`).
- **Each listen and each barge-in watch opens a fresh detector.** A `Vad` may keep state between frames (Silero rebuffers 30 ms frames into its own chunks and keeps the last score), so `open_vad` returns a new one each time and none is shared. Listen and the cooldown log ask about every frame. Barge-in asks only about frames at its level (`detect_from`), so both engines hear just the loud parts of a watch: asked about every frame, they interrupted sooner on recorded speech and webrtc interrupted on typing, so the gaps stay until that is weighed on a real mic.
- **With a streaming recogniser, nothing is sent before a turn's speech starts.** Nothing connects until the turn has `min_voiced_frames` voiced frames; from then on the held pre-roll and every frame of the turn, quiet ones included, are sent. An open connection is billed, and one that streamed all the time would send a room's worth of audio nobody meant to share. The one opt-in exception is `FISH_VOICE_BARGE_JUDGE=fish`, which sends the mic while a reply plays.
- **A bad or missing streaming key is fatal at startup**, because falling back to the batch path would hide it. An outage falls back.
- **A carried clip says where it came from.** The listen and `asr.outcome` branch on the type of the clip (`BargeIn` or `StreamFallback`), never on whether there is audio. Reading `bool(pcm)` as "barge-in" once sent a fallback down the barge-in path.
- **Do not add a mic reader that ignores the mute switch.** Mute closes every mic path.
- **No turn starts while the user types.** Key clicks are loud and pass the voice detector, so a listen started from them opened a recogniser and drew words no one said.
- **Nothing else may read a speculative reply, and its history messages are copied.** A reply written ahead of time stays inside `llm.speculate.Speculation` until the confirmed words match, or a turn the user was still speaking would be answered twice. `llm.reply.start_speculation` asks with a copy of every history message, because sharing the message once wrote the guessed words into the session's history.
- **A streaming recogniser is an adapter that declares its own facts.** Each adapter module declares a `Recogniser`, and `asr.streaming`, `asr.pipeline` and `cli.main` look it up in `asr.backends.RECOGNISERS` and never name a provider. Adding one is one adapter module, one registry entry, its name in `config.tune.STREAMING_STT_PROVIDERS`, its extra in `pyproject.toml`, and the docs.
- **Fish's realtime recogniser is one connection across turns.** Fish commits a turn that runs about 52 s with the reason `max_turn_duration` and opens the next for the rest, so the adapter's `_Stitch` joins them and what Fish heard is recorded as one user line. A turn that ends without Fish committing it closes the connection, so nothing Fish says about it reaches the next turn. The protocol details live in `asr/fish_realtime.py`.

### Speaking

- **Every turn runs on the one TTS loop, in its own thread, and a turn's socket is kept only after Fish finished its session.** A socket belongs to the loop that opened it, so a loop per turn could never reuse one. A barge-in, an error, or any session that did not reach `finish` closes the socket. The LLM's loop must never wait on the socket.
- **History records what the model wrote, not what Fish was sent.** Fish gets cues the model never wrote (the default `[calm]` lead, the mood `MoodCarry` adds); kept in history, they taught the model to open nearly every reply with the same cue.
- **Playback never blocks the TTS loop.** A blocked loop stalls text going to Fish and audio coming back.
- **Ctrl+C must cancel the TTS turn** (`tts.turn.run_turn` re-raises `KeyboardInterrupt` and `SystemExit`), not only the mic.
- **The reply is levelled between the fade and the sink, in the order fade, call character, loudness.** The Fish websocket `TTSConfig` has no `normalize_loudness`, so this cannot be left to Fish.
- **Cues are shaped before Fish sees them, by one `CueStyle`.** Keep the stem table (`cues._CUE_STEMS`) in kit; never copy it. Only the whole reply gets the junk check (`is_tts_junk`), and no reply is given a cue the model did not write.
- **A sink's error reaches the caller; a Fish failure does not.** `speak`, `speak_shaped` and `speak_stream` re-raise what the sink raises when it opens, writes or closes (the pump wraps a write error in `tts.websocket.SinkError` so the retry loop does not report it as Fish's); a Fish failure comes back in `TtsResult`. Fish's standalone `error` event is a `WebSocketError`, and `turn_failure` does not retry it unless its reason mentions concurrency.

### Events

- **New output goes through an event, not a direct print**, or a full-screen display would miss it or be corrupted by it. The display owns the reply line it streams; a log line asks it to close that line first through `logutil.debug.on_terminal_line`.
- **A subscriber runs on the thread that emitted the event**, which can be the event loop or an audio thread, so it has to return quickly. A consumer that works at its own pace uses `EventQueue`.

### The full-screen app

`fish-voice --tui` (`cli/tui.py`, `cli/history_pane.py`, `cli/turn_editor.py`, `cli/chat_screens.py`, `cli/diagnostics.py`, `cli/tui.tcss`, the `tui` extra) runs the same session inside a Textual app. These are the rules that keep it working:

- **The chat screen answers what a person asks while talking.** Is it listening, is it my turn, what did it say, how do I fix that. The one exception is the chat model and the TTS model, named at the right of the title line. Everything else (timings, the provider and voice, cues, the log, how much of the chat the model is sent) goes to the Diagnostics screen (F12). A state is never told by colour alone: the state line always has a symbol and a word.
- **The session loop is the chat's only writer.** The app never changes the `Conversation`: each edit, hide, delete, undo, chat switch or new chat is a `session.commands.ChatCommand` that `LiveInput.send` queues, and the loop applies it between turns and emits `ChatShown`. Which turns the model is sent comes from `HistoryView.sent`, never a copy of its rules.
- **It only follows the event bus.** Everything it shows is an event on `session.events.EVENTS`, folded into one `SessionView` by `reduce_view`, which returns a new value instead of mutating. The one exception is the chat list (Ctrl+O), which reads the chat folder itself because saved chats are files on disk; it never writes them, and a rename or a delete is a `RenameChat` or `DeleteChat` the loop applies.
- **Events cross threads through `EventQueue`.** The `wake` callback runs on the emitting thread and may only call thread-safe things such as `post_message`; everything else touches widgets from the app's own thread.
- **It shares a process with playback, so it protects it.** Drawing holds Python's lock and can starve the playback thread until the sound card runs dry, which is heard as clicks. So `cli.main.run_tui` shortens the thread switch interval and collects garbage less often, the app redraws only when the title, state line or footer changes, and nothing adds a thread or timer to the audio path. An underrun log line with `chunk_wait`, `in_python` and `write` timings says which of the causes it was.

### Text rules

- **The user's tone is context for one request, never history and never speech.** `HistoryView.messages` appends it to a copy of the last user message for that request only; the hint never reaches the TTS cue path.
- **Roleplay helpers are opt-in.** `CueStyle(lead=True)` (its `shape` and `hold_at`) and `is_tts_junk(drop_narration=True)` rewrite or drop ordinary-looking English, so nothing in the default path may match it.
- **`Retry-After` is parsed in one place** (`retry_after_s`). Other packages must not write their own.

### Settings

- **Each group of settings a library class takes is a frozen `*Tune` dataclass with `from_env()`.** `VoiceCliConfig` gathers the tunes and holds only the settings the CLI alone uses. A run mode is not a setting: the CLI passes `full_screen` to `duplex_turns`.

## 10. Future considerations

Known architectural debt and likely changes, roughly in order of value:

- **Speech in the post-reply cooldown.** The cooldown keeps the bot's own echo from starting a turn, so what the mic hears in it is only logged (`listen.cooldown`, with `--debug`), never used. Feeding its last part to the next listen as pre-roll that cannot start a turn on its own would keep the first word of a quick reply.
- **A trained end-of-turn model on the Fish ASR path.** `FISH_VOICE_TURN_CHECK` judges the words with a small English heuristic (`judge_turn`). A small model (for example Pipecat's Smart Turn) that also hears the voice would judge pauses and other languages better. It is unmeasured on real speech.
- **Trimming trailing silence** from ASR clips.
- **EQ presets for playback.** The only tone shaping is the call character (`tts.call_character`, light on the speaker by default), whose 80 Hz high-pass removes rumble under the voice (one saved clip had 39 percent of its energy below 150 Hz). Warmth and presence tweaks are not there, off by default or otherwise. It is a matter of taste, and a proper EQ needs SciPy filters or an FFT-based filter, since the voice package only uses NumPy now.
- **A short crossfade at joins between chunks** of continuous speech. `tts.declick` fades only edges that meet silence, so a join in the middle of speech gets nothing.
- **Linear held spans** in the stream scrubber, by remembering where a span opened across tokens.
- **Memory across sessions**, which would mean the project's first persistent store.
- **1.0.0:** PyPI trusted publishing, a container registry image, and the deprecation policy taking effect.
- **A real `stream_delay_ms` for AEC3.** The echo canceller is not told the real stream latency; the reference ring is trimmed instead. It is unverified on hardware.

## 11. Project identification

- **Project:** fish-audio-suite (unofficial; not affiliated with Fish Audio)
- **Repository:** https://github.com/kzndotsh/fish-audio-suite
- **Maintainer:** kzndotsh
- **License:** MIT ([LICENSE](../LICENSE))
- **Last updated:** 2026-12-03

## 12. Glossary

The project's terms are defined in [GLOSSARY.md](GLOSSARY.md).
