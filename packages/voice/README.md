# fish-audio-suite-voice

Fish Audio speech over a websocket kept open between turns, playback sinks, and an optional duplex CLI.

Import `FishSpeaker` when another app already owns the microphone and the LLM. Use `fish-voice` when you want mic, Fish ASR, an LLM reply, and speakers in one process. The LLM is any OpenAI-compatible chat-completions server, or OpenRouter.

Part of [fish-audio-suite](../../README.md). Unofficial.

## Quick start

```python
from pathlib import Path
from fish_audio_suite_voice import FishSpeaker, FileSink

tts = FishSpeaker(api_key=key, voice_id=voice_id)
result = tts.speak("Hello there.", FileSink(Path("turn.wav")))
```

`speak` runs the websocket on a thread and event loop of its own, shared by every turn of the process so the socket can stay open, and so it is safe under `asyncio.run` or `to_thread`. Retry of 429, 5xx and a dropped socket happens only before the first audio byte. An error event from Fish about the request itself (an unknown voice id, say) fails the turn at once and is retried only when it is about concurrency. A barge-in or a failure closes the socket, and the next turn opens a new one. `warm()` opens it in the background ahead of time, and returns at once; `fish-voice` calls it before each turn. There is no default `voice_id`.

`FishSpeaker(api_key=..., voice_id=..., model=..., tune=TtsTune(...), cue_style=..., base_url=...)` takes the Fish TTS settings as one `TtsTune` (latency, speed, sample rate, sampling, chunking, volume, the cut window, and the fade and loudness applied before the sink); `TtsTune.from_env()` reads them from the `FISH_*` variables below. The audio format is the sink's: a sink may set `audio_format` (`pcm`, `wav`, `mp3` or `opus`), the shipped ones do (`mp3` for `MpvSink`, `pcm` for the rest), and a sink without it is sent 16-bit mono PCM. `speak(text, sink, *, cancel=None, on_first_audio=None, trace_headers=None)` takes `cancel` (a `threading.Event`) and the turn's `traceparent` header by keyword. The header goes out when a turn opens a socket: the speaker keeps the socket open after a turn Fish finished, so the next turn reuses it and starts sooner. An error the sink raises (opening, writing or closing) is raised from `speak`; a Fish failure is not. The returned `TtsResult` carries `error`, a kit error such as `FishAuthError` (401, 402, 403), `FishRateLimitError` (429) or `FishUpstreamError` (5xx), when the turn failed with a status; `error_status` and `error_message` stay for display. `failed` says whether Fish failed the turn (a status, or a message for a dropped socket), and `fatal` whether the failure is the key's, which no later turn can pass. Its timings use the names of `fish_audio_suite_voice.session.latency.LatencySnapshot`, the record of one `fish-voice` turn: `tts_first_text_ms` (TTS start to the first text sent to Fish) and `tts_first_audio_ms` (TTS start to the first audio from Fish, Fish's time-to-first-audio). `speak_stream(deltas, sink, ...)` does the same for a token stream while the model is still writing. Both shape the text for Fish with the speaker's `cue_style`, a kit `CueStyle` (by default `CueStyle.for_model(model, official=False, lead=False)`: cues as written, or directions as written for `drama-3`). `speak_shaped(text, sink, ...)` speaks a reply you already shaped with that style, so it is not shaped twice. The package root exports the types its signatures use: `FishSpeaker`, `TtsTune`, `TtsResult`, `PlaybackSink`, `PlaybackKind`, `make_sink`, the four sinks (`SounddeviceSink`, `FileSink`, `StdoutSink`, `MpvSink`), `BargeGate` with `Mic` (the microphone protocol it reads from), `EchoCanceller`, `DuplexSession` with `TurnSignals` (the type of its `turn`), `ChatBackend`, `ListenTune`, `BargeTune`, `AecTune`, `LlmTune` and `PortAudioMissingError`, the headless `VoiceEngine` with `CallHandle`, `Utterance`, `SpeakResult` and `RecognitionError`, and `load_dotenv(path, *, prefix="")`, which copies a `.env` file into `os.environ` without replacing a variable already set, as the examples do (with `prefix="FISH_"` it takes only the keys that start with it). Each module lists its own exports in `__all__`.

```bash
cp .env.example .env
./packages/voice/dev.sh --smoke    # writes a new temp wav, or pass --out PATH
./packages/voice/dev.sh            # duplex
./packages/voice/dev.sh --debug    # or FISH_VOICE_DEBUG=1; --trace (or 2) adds heartbeats
./packages/voice/dev.sh --prompt-file my-character.md     # a character, see below
```

`--smoke` exits 2 if `FISH_API_KEY` or `FISH_VOICE_ID` is missing. The same entry point from anywhere the extra is installed:

```bash
uv run --package fish-audio-suite-voice --extra cli fish-voice --smoke
```

## How it works

| Sink | When |
| --- | --- |
| `sounddevice` | Default. Plays PCM through PortAudio in short slices |
| `file` | Writes a WAV or raw PCM when the turn finishes |
| `stdout` | Raw chunks on stdout |
| `mpv` | Optional. Plays mp3 from stdin. Not required for the other sinks |

Duplex is mic, then Fish ASR (or Fish realtime, see below), then an LLM, then one Fish turn. Settings are environment variables. Process env wins over `--env-file`. Without `--env-file`, `./.env` is read when it exists. See [Command line](#command-line) for the flags and exit codes.

`--debug` logs VAD, barge-in, Fish websocket metadata, and LLM metadata on stderr. What was said stays on stdout. To keep a whole run, set `FISH_VOICE_LOG_DIR=logs` (or pass `--log-dir logs`). Each run then writes a complete log there, with what you said and what the model answered, to a file only you can read.

### PortAudio

Speakers and the microphone need the C library. `uv` and `pip` do not install it.

```bash
# Debian / Ubuntu
sudo apt install libportaudio2
# Fedora
sudo dnf install portaudio
# macOS
brew install portaudio
```

On NixOS use `./packages/voice/dev.sh` or `nix run .#fish-audio-suite-voice`. Both put PortAudio on `LD_LIBRARY_PATH`. A missing library raises `PortAudioMissingError` when the stream opens.

### Headless engine (no LLM)

`VoiceEngine` is for a host that owns the conversation and only needs ears and a mouth, such as a daemon in front of Claude Code. It has no LLM, history or screen. It uses the same mic, echo canceller, VAD endpointing, Fish batch speech to text, `FishSpeaker` and barge-in gate as `fish-voice`.

```python
from fish_audio_suite_voice import VoiceEngine
from fish_audio_suite_voice.config.settings import load_config

with VoiceEngine(load_config()) as engine:
    said = engine.listen(
        timeout_s=10
    )  # Utterance(text, duration_s, asr_ms, over_reply, tone) or None
    if said:
        result = engine.speak(f"You said {said.text}")  # SpeakResult
```

- `VoiceEngine(config, *, device=None, mic=None, speaker=None, transcriber=None)`: the last three are injected collaborators for tests. It is a context manager; `close()` releases the recogniser and the mic, when the engine opened it.
- `listen(timeout_s=None, *, call=None) -> Utterance | None`: blocks for one utterance. None on timeout, `stop()`, a too-short clip, or words dropped as a hallucination, a filler or a lone "yeah" said over a reply. Quit words such as "bye" are returned as text. When speech was recorded but Fish speech to text failed it raises `RecognitionError`, whose `fatal` is True when Fish refused the API key (fix the key before listening again) and False for a network or Fish failure worth another try.
- `speak(text_or_chunks, *, barge_in=True, call=None, then_listen=False) -> SpeakResult`: speaks a string, or an iterable of text pieces (a streamed reply). `SpeakResult` has `completed`, `heard` (the text played, without cues), `interrupted_by` (`"barge_in"`, `"stop"` or None), `interruption` (the `BargeIn` clip) and `error`. After a barge-in the next `listen()` starts from the clip that interrupted, so no words are lost; another `speak()` first drops the clip.
- `play(pcm, *, sample_rate, wait_s=1.5, call=None) -> bool`: plays a short sound (mono 16-bit PCM, such as an earcon) through the same sink as `speak`, so the echo canceller hears it. It waits at most `wait_s` for a `listen` or `speak` to end and returns False when it gave up, was stopped, or the sink does not take PCM (mpv). It never watches for barge-in.
- `stop(*, call=None)`: safe from any thread and never waits on the engine's lock. Without `call` it ends at once every `listen` or `speak` called before it, including one still waiting for the lock. With a `CallHandle` it ends only the calls given that handle, so one caller's stop does not cancel another's queued speech. `CallHandle()` is a plain token: pass it as `call=` to `listen`, `speak` and `play`; once stopped it stays stopped, so make one per unit of work. `speak(..., call=h, then_listen=True)` keeps the engine for the same caller's `listen(call=h)` after a barge-in (up to ten seconds, until that listen starts or `h` is stopped), so another caller's call cannot come in between and drop the words that cut the speech off.
- `set_voice(voice_id)`, and read-only `voice_id` and `state` (`"idle"`, `"listening"`, `"speaking"`). `subscribe(callback)` forwards the events on `session.events.EVENTS`, which one process shares: run one engine per process.

`listen`, `speak` and `play` are serialized with a lock. Streaming speech recognition is not used yet; the `Transcriber` callable is the seam where it will go.

### Echo and barge-in

The `cli` extra includes WebRTC's audio processor, which cleans every mic frame before voice activity detection and speech recognition, as a call app does:

- a high-pass filter removes rumble and breath below about 100 Hz,
- automatic gain (`FISH_VOICE_AGC`) raises a quiet voice to a steady level,
- noise suppression (`FISH_VOICE_NOISE_SUPPRESSION`) removes steady background noise such as a fan,
- and while the bot speaks, AEC3 subtracts its voice from the mic. `FISH_VOICE_AEC=0` turns only that off. Gain and noise suppression stay on.

Gain and noise suppression flatten what turn detection listens for: how loud you are against the room, and the fade at the end of a sentence. Fish's own guide for its realtime turn detection says to turn gain off. `FISH_VOICE_UNPROCESSED_TURN_AUDIO=1` keeps both versions of each frame. Fish realtime speech recognition, the Fish barge-in judge (`FISH_VOICE_BARGE_JUDGE=fish`) and the prosody shadow judge hear the mic after the high-pass filter and echo cancellation, before gain and noise suppression. The voice detector, the level gates, barge-in and recorded clips keep the processed frame. While a reply plays, gain and noise suppression then run after the echo mix instead of before it, so gate levels can shift a little and barge-in may need retuning. It is off by default while it is tested. Fish drops speech it hears as too quiet to be yours (`turn.dropped nonuser`), so if that starts happening with it on, move closer to the mic or turn it off.

After a reply starts, the mic is ignored for a bleed delay so the bot's first words are not taken for yours: 0.3 s (`FISH_VOICE_AEC_BLEED_DELAY`) with AEC3 loaded, and 0.9 s (`FISH_VOICE_BLEED_DELAY`) when AEC is off or the extra is missing. Without the extra the mic is used as it comes.

Noise suppression does little against key clicks. `scripts/vad_compare.py --process` shows what the detectors make of a recording after this cleanup.

One mic stream stays open for the whole session, and a reader thread cleans every frame and keeps the last 30 s. A barge-in keeps the audio that tripped it, clears the speaker tap and skips the post-reply cooldown. The next listen starts from that clip and reads on from where it ended, so no words are lost. Mute closes the stream, and the next listen opens it again.

The barge floor follows the room: it is the quiet-percentile of recent mic frames, never below `FISH_VOICE_BARGE_RMS`. If barge-in fires on a cough or a chair, raise `FISH_VOICE_BARGE_FRAMES` (30 ms each) before raising the RMS. Automatic gain lifts key clicks along with your voice, so typing can pass the default floor of 220 ([issue #58](https://github.com/kzndotsh/fish-audio-suite/issues/58)). If it does, raise `FISH_VOICE_BARGE_RMS` to sit between your typing and your voice, which the `barge hit ... rms=` lines in `--trace` show. If sniffs, breathing or a bumped mic interrupt it, try `FISH_VOICE_VAD=2`, which counts fewer of those sounds as speech, or `FISH_VOICE_VAD_ENGINE=silero` after checking it hears your voice with `scripts/vad_compare.py --process`. Both also affect normal listening, so check that soft speech and the first word of a sentence still come through. See [Troubleshooting](../../docs/TROUBLESHOOTING.md#coughs-chairs-sniffs-or-keyboard-noise-interrupt-the-bot).

If talking over the bot does nothing, your voice may be reaching the gate quietly after echo cancellation. `scripts/mic_levels.py` prints your noise floor and speaking level, and raising the mic's own gain (not only software volume) helps more than lowering the thresholds. See [Troubleshooting](../../docs/TROUBLESHOOTING.md#soft-speech-is-missed-or-talking-over-the-bot-does-nothing-because-the-mic-is-quiet) for the numbers and the order to fix things in.

### Saved chats

Each chat is saved, so you can go back to it. After every turn, `fish-voice` writes the whole conversation to one JSON file in `$XDG_DATA_HOME/fish-audio-suite/chats` (`~/.local/share/fish-audio-suite/chats` when `XDG_DATA_HOME` is unset), or in `FISH_VOICE_CHAT_DIR`. The file is named for when the chat started and the start of its id, such as `20261114-124055-3f9c0a1b.json`. It holds what you said, each reply the model wrote (of one that failed partway, only what you heard), and your edits, and only you can read it. A chat with no turns is not saved. Set `FISH_VOICE_SAVE_CHATS=0` to save nothing.

Each file is written to a temporary file first and then renamed over the old one, so a crash leaves the last good copy. If a save fails (a full disk, a folder you cannot write), you get one warning and the session goes on.

`--resume` goes on with the most recently updated chat. `--resume 3f9c` goes on with the chat whose id starts with `3f9c`, and `--resume PATH` with that file. The chat keeps its turns and keeps writing to the same file. It runs with the system prompt you have set now, not the one it was saved with, and a notice says so when the two differ. A file that cannot be read, or that a newer `fish-voice` wrote, stops the run with an error before the session starts.

In the [full-screen app](#the-full-screen-app), Ctrl+O lists the saved chats, newest first, to open, search, rename or delete one, or start a new chat, and the messages let you rewrite, hide or delete turns. See [Editing the chat](#editing-the-chat).

### History after a barge-in

Cutting the voice off (talking over it, typing, or Esc) stops only the voice. The model writes the reply in full, the screen shows all of it, and the chat history keeps all of it, so you can skip a slow reply without losing it. If you cut in while the model is still writing, your next line goes out once it finishes, at most 20 s later. Nothing you say meanwhile is lost: the mic keeps the last 30 s. If the interruption turns out to be noise, the rest is spoken and the history keeps the reply once.

A reply that fails partway, or that quit cuts off, keeps only what you probably heard. For PCM that is a word-aligned estimate from the bytes played, the speed, and the device buffer. Encoded playback (`mpv`) cannot be cut by length, so such a reply is left out of history. History keeps the reply as the model wrote it: the mood carried into each streamed sentence is sent to Fish but not kept, so the model does not learn to open every reply the same way.

If the interrupt turns out not to be speech (Fish hears no words, a backchannel such as "mm-hmm", or a clip too short to keep), the rest of the reply is spoken again from where it was cut, and joins the same history message. A real line drops the rest. Only text the model had already written is resumed. With `FISH_VOICE_BARGE_JUDGE=fish` and `FISH_VOICE_STT=fish-realtime`, Fish tells an acknowledgement apart before the reply is stopped, so it plays on without the stop; see [Fish realtime](#streaming-speech-recognition-fish-realtime).

On a turn of its own, a lone "yeah", "yep" or "uh-huh" is an answer and gets a reply. Only a hesitation such as "um" or "hmm" is skipped there.

### Cues in replies

How Fish's S2 models read cues, from Fish's guides: a cue is square brackets around plain language, so `[warm and happy]` and `[laughing nervously]` work as well as the official names. Layered cues work (`[sad][whispering]`, at most three per sentence is advised), a sentence's emotion cue works best at its start, and sound cues can go anywhere. Follow a sound with the words of it (`[laughing] Ha ha`), use cues sparingly, and do not stack conflicting emotions. The kit keeps stacks whole, rewrites the older S1 `(parenthesis)` and alias spellings (`[laugh]` becomes `[laughing]`), and never speaks a cue. The S1 model uses parentheses and a fixed list, and the app does not write them back for it, so `FISH_TTS_MODEL=s1` is not supported for cues. Fish retires `s1` on December 31, 2026 and serves it as `s3-pro` from then on.

`drama-3` is directed differently: plain-language directions (`[tight, forcing a smile]`), sounds where they occur (`[shaky breath]`), and paired tags around words (`<emphasis>`, `<soft>`, `<fast>`, `<slow>`, `<stress>`, `<forceful>`, `<whisper>`). With `FISH_TTS_MODEL=drama-3` the app sends all of that as written: `FISH_TTS_CUES` is ignored, the paired tags are kept, and no mood is carried from one sentence to the next. The default prompt follows the model. With `drama-3` its cue rules ask for a plain-language direction of two to four words at the start of every sentence, worded fresh each time, the first one taken from what the user just said rather than a default mood, a change of direction partway through most replies of two or more sentences, a sound named in a direction and then written out in words (a direction alone is silent), any sound or vocalization allowed with no fixed list, so the model never says one does not exist, a pause written as a direction where the silence falls, only where a person would stop (many replies need none, and never after the first sentence by habit): `[short pause]` for a breath or beat mid-thought, `[long pause]` for weight before something serious or a new thought, never stacked, never at a reply's start or end, and never as a `<break>` tag, which is removed like any other markup, never more than two directions in a row without words, and the paired tags used rarely, in place of the S models' fixed list of mood words. A character file gets the same rules after it. `FISH_TTS_MOOD_LEAD` does nothing with `drama-3`, and a mood word written without brackets stays a word. Its experimental language tags (`<french>`) are removed like any other markup. This follows Fish's guide and has not been tuned by ear here. The proxy does the same when a request resolves to `drama-3`. With any model, Fish is sent at most two cues or directions in a row with no words between them, and a reply that writes six in a row with no words is ended there, since a model can fall into writing nothing but silent cues until its token limit.

`s3-pro` (and `s3-pro-free`) reads the S2 cues and the same paired tags. With it the app shapes cues as for an S model (`FISH_TTS_CUES` applies and the mood carries over) and keeps the paired tags, and the default prompt adds a line offering them for a few words at a time. Older S models get `<whisper>…</whisper>` as a `[whispering]` cue and lose the other tags.

Free-form cues are risky on some voices: a description of a face or a voice (`[smiling]`, `[soft chuckle]`, `[echoing voice]`) can be acted out as a hum or a small sound, which sounds like an "mhm" between sentences. The default prompt therefore asks for one word from Fish's own list of 49 emotions, tells the model to use the whole list rather than the same few, and asks for a change of cue partway through most replies of two or more sentences, since one cue at the start would otherwise carry over the whole reply, and `FISH_TTS_CUES=official` (the default) is the safety net: any cue Fish does not list becomes the nearest official one (`smiling` to `happy`, `gentle` to `calm`, `soft chuckle` to `chuckling`) or is removed (`in a storytelling voice`). `FISH_TTS_CUES=free` sends cues as written. With an S model, in either mode, a sentence the model wrote without a cue is sent with the mood the last sentence had, because each piece goes to Fish on its own and a sentence with no cue starts cold; a piece that only continues a sentence is left alone.

With any model the default prompt also asks for the texture of live speech: a filler such as um or I mean, a false start, a quick self-correction, a repeated word, in one or two places per reply where a person would really hesitate, with three short example replies, and with numbers, names and steps kept clean.

Fish's list has no word for some registers a character may need, such as playful, teasing or affectionate, so with `official` the nearest listed cue stands in (`teasing` becomes `happy`) and a character can sound brighter than intended. `FISH_TTS_CUES` does not change the prompt: the model still gets the listed cue words. A character file can name a few extra one-word mood cues and say when to use them, and with `FISH_TTS_CUES=free` they reach Fish as written. In one trial on `s3-pro` (2026-12-03, eleven replies) such cues replaced the cheerful ones in every reply and no stray sounds were heard. Keep them to single mood words, not descriptions of a face or a voice, and listen for an "mhm" between sentences before keeping them.

### Characters and system prompts

Put a character or scene in a file and point the session at it:

```bash
./packages/voice/dev.sh --prompt-file my-character.md       # or FISH_VOICE_SYSTEM_PROMPT_FILE=...
```

The file is UTF-8 text, up to 64 KiB. Its text comes first, then a blank line, then the default voice
rules for `FISH_TTS_MODEL` (spoken replies, then cues: plain directions for `drama-3`, Fish's listed cue words otherwise, plus the paired tags for `s3-pro`). So a file only has to describe who is talking. If the file is missing, empty, too large or not UTF-8, fish-voice warns.
From `FISH_VOICE_SYSTEM_PROMPT_FILE` it then uses the default prompt, and from `--prompt-file` it exits 2.
The flag beats the variable, and the file beats `FISH_VOICE_SYSTEM_PROMPT`.

**Choose where the voice rules go.** Put `{{default_prompt}}` in the file and the default voice rules
are inserted right there, instead of after the file. Use it to put the rules first and the character
after them, or between two parts of the character:

```text
{{default_prompt}}

You are Mira, a dry-witted ship's engineer. Stay in character.
```

The slot may have spaces inside the braces (`{{ default_prompt }}`), and every slot in the file is
replaced. A file without the slot keeps the old behavior: the rules come after it. A file that holds
only the slot is the default prompt.

To write the whole prompt yourself, set `FISH_VOICE_SYSTEM_PROMPT` instead. It is used as written, with
no voice rules, so ask for `[emotion]` cue tags in it if you want an expressive voice.

### LLM providers

`FISH_LLM_PROVIDER` names the chat provider: `openrouter` or `experiential`. It supplies the
default base URL, and `FISH_LLM_BASE` overrides it. Unset or `custom`, the base is `FISH_LLM_BASE`,
which defaults to OpenRouter. The provider is always read from the host of the final base URL, and
each provider has its own key variable, so a key never goes to the wrong host.

| Provider | Default base | Key variable | Model variable |
| --- | --- | --- | --- |
| `openrouter` | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` | `FISH_LLM_MODEL_OPENROUTER` |
| `experiential` | `https://api.experientiallabs.ai/v1` | `EXPLABS_API_KEY` | `FISH_LLM_MODEL_EXPERIENTIAL` |
| any other host | `FISH_LLM_BASE` | `OPENAI_API_KEY` | `FISH_LLM_MODEL` |

`FISH_LLM_API_KEY` and `FISH_LLM_MODEL` work for every provider. An explicit `FISH_LLM_API_KEY` wins, and
the chosen provider's own model variable comes before `FISH_LLM_MODEL`. Keep both providers in one
`.env` and switch with `FISH_LLM_PROVIDER`.

The backend follows the base URL's host: OpenRouter uses its SDK, and every other server (Experiential,
Ollama, any OpenAI-compatible host) uses one pooled httpx client that speaks the OpenAI
chat-completions API. In code, `LlmTune(base=...)` decides it the same way: `LlmTune.backend` is read
from `base`, not set beside it. What to know about Experiential, from its published contract:

- **Reasoning.** `FISH_LLM_REASONING_EFFORT` (`none`, `minimal`, `low`, `medium`, `high` or `max`) is
  sent as `reasoning_effort` to OpenAI-compatible servers and as `reasoning.effort` to OpenRouter.
  Reasoning models can be slow to a first word, so a low effort suits voice. Which values a model
  accepts depends on its route, and the value is passed through unchanged. Empty omits the field.
- **Fields.** Experiential answers 400 to a request field it does not know, so the request carries
  only `model`, `messages`, `stream`, `temperature` and `max_tokens`, plus `reasoning_effort` when set
  and `stream_options` (to report token usage) with `--debug`.
- **No `:nitro`.** That suffix is OpenRouter-only (`FISH_LLM_NITRO` never applies to Experiential).
- **Errors.** A spent free allowance is a 429 `insufficient_quota` with no `Retry-After`. It is
  printed with its code and not retried.
- **Debug log.** With `--debug` the response line shows the request id (`x-request-id`), the route
  (`x-gateway-provider`) and the zero-data-retention posture (`x-gateway-zdr`).
- **Privacy.** Platform-funded calls are captured: Experiential stores both the request and the
  model's reply. A free organization cannot turn that off, and only a Pro organization can. Your
  spoken conversation is the prompt, so do not use a free organization for anything private.
- **https only for the automatic key.** `EXPLABS_API_KEY` is picked up only when the base is
  `https`. A plain `http` base would send it unencrypted, so use `FISH_LLM_API_KEY` to override.

OpenRouter-only options: `FISH_LLM_PROVIDER_SORT` picks the provider by `latency` (the default, so
the first word comes sooner), `throughput` or `price`, and `off` leaves it to OpenRouter. It only
changes anything for a model that more than one provider serves. `FISH_LLM_SERVICE_TIER` asks for
a processing tier: `priority` costs more for steadier speed, `ultrafast` (select OpenAI models
only) costs several times the standard price and falls back to `priority`, then `default`, where
it is not offered, and `flex` is cheaper and slower. With `--debug`, `llm stream_end` shows the
tier that served the reply. `FISH_LLM_NITRO=1` adds `:nitro`
to the model, and `FISH_LLM_REFERER`, `FISH_LLM_TITLE`, `FISH_LLM_CATEGORIES` set the attribution
(empty disables one). Other servers get none of these.

### Streaming the reply

By default the reply is spoken while the model is still writing (`FISH_VOICE_STREAM_TTS=0` waits
for the whole reply). The Fish turn starts with the request and the first
sentence is flushed at once, so audio starts about when that sentence is done instead of when
the whole reply is. The socket then gets one more flush at the end.

- One extra flush is needed: Fish holds text until a chunk fills or a flush arrives, so a single
  flush at the end keeps a short reply silent until the model is done.
- The reply is scrubbed as it arrives, and the whole-reply junk check is skipped.
- The barge-in gate arms at the first audio chunk.
- If Fish fails before any audio, the finished reply is spoken on the normal path.

### Local models (Ollama)

Any OpenAI-compatible local server works. For Ollama:

```bash
FISH_LLM_PROVIDER=custom
FISH_LLM_BASE=http://127.0.0.1:11434/v1
FISH_LLM_API_KEY=ollama          # any value, Ollama has no key
FISH_LLM_MODEL=qwen3.5:9b        # the exact name from `ollama list`
FISH_LLM_REASONING_EFFORT=none
```

- **Thinking models** (Qwen 3.5, Gemma 4 and their abliterated or "heretic" finetunes) write their
  answer into a hidden reasoning field first, so a short reply comes back empty. `none` turns that off,
  and Ollama 0.34 honored it. Without it the first word can take many seconds.
- **The first request after idle loads the model**, which took about 17 s for a 9B model. Keep it
  loaded with `OLLAMA_KEEP_ALIVE=-1` in Ollama's own environment.
- **A model imported from a bare GGUF can have no chat template.** It then ignores the conversation
  and writes unrelated text. `ollama show --modelfile <name>` should show a `TEMPLATE` for the model's
  family, not just `{{ .Prompt }}`.
- Once a model is loaded, the first word arrived in under 0.1 s on this machine. That is the
  network-free baseline the cloud providers cannot reach.

### Roleplay helpers

Both are off by default because they also change ordinary English. `FISH_TTS_MOOD_LEAD=1` rewrites a sentence-leading mood word (`Excited, hello`) into a `[cue]`. It does nothing with `drama-3`, whose text is never rewritten. `FISH_TTS_DROP_NARRATION=1` drops lines that are only stage directions (`She smiles.`).

### The full-screen app

```bash
uv run --package fish-audio-suite-voice --extra cli --extra tui fish-voice --tui
```

`--tui` runs the same session in a full-screen terminal app (built on [Textual](https://textual.textualize.io)). The chat screen shows only what you need while talking, top to bottom:

- **The title line**: the chat's name, or else its first line (or `fish-voice` before there is one), then on the right the chat model and the TTS model (`grok-4.20 · drama-3`) and `? keys`, which you can click to list every key.
- **The conversation**: each message is a rounded bubble, as wide as its words up to three quarters of the pane. Yours sit on the right with a border in the theme's primary colour, and each reply sits on the left with a grey border, without its `[cue]` tags or drama-3's paired tags such as `<whisper>`, on one line as it is recorded, live as it streams and once it is recorded. With a streaming recogniser (`FISH_VOICE_STT`), your words appear dim as they are recognised and turn solid once the turn is heard. Words that never become a turn go away after 3 s. The meter on the state line shows that you are being heard. While a reply plays, the words you have not heard yet are dim (with the default PortAudio playback only); a reply whose voice you cut off is still written out in full and kept whole. A reply that fails partway keeps only the words you heard, ends in `…` and says `cut off`. The model is sent it the same way, only the words you heard, and on your next line it is told, for that request only, that its reply was cut off. A turn you hid says `hidden from AI` and is dimmed, and a reply you rewrote says `edited`. The selected turn's bubbles get a heavy border in the accent colour. A short chat sits at the bottom of the pane, next to the composer, and each new turn pushes the older ones up. Messages fade the closer they sit to the top of the pane, from full in its lower 60 % down to 40 % at the top edge, so the newest read clearest; the selected turn and an open editor stay full, and a hidden turn is dimmed further.
- **The state line**: a symbol and a word, never colour alone, with a hint only where it adds something. `● Listening`, `◌ Thinking…`, `▶ Speaking` (talk to interrupt, or press Esc), `○ Mic off` (the footer shows F2 to turn it on) and `✕ Session ended` with the exit code. While it listens or speaks, a small meter in dots shows the mic's level, or the reply's (for the default PortAudio playback only). The mic and the speaker are scaled the same way, from the last few seconds of the signal itself (its noise floor and its speech level), so they look alike whatever their volume, a quiet room stays flat and one loud bump does not shrink the speech after it.
- **The composer**, where you type instead of talking, and the keys that work now. While you type, and for 1.5 s after the last key, the mic starts no turn, so key clicks are not taken for speech. Speech already under way is still heard to the end.

Timings, the provider and voice, the log and the reply as Fish read it are on the Diagnostics screen (F12), not on the chat screen. See [Diagnostics](#diagnostics).

The footer shows only the keys that do something now: Stop appears only while a reply can be stopped, and Mic off or Mic on, whichever applies.

| Key | Does |
| --- | --- |
| Enter | Send the typed line |
| Up, Down | In the composer, bring back the lines you typed this session, newest first. What you were typing comes back when you go past the newest |
| Escape | Closes the open dialog or screen first. On the chat itself it stops the reply's voice while the model is thinking or the reply is playing (the model still writes the whole reply), or else goes back to typing |
| F2 | Turn the mic off or on. Off, the mic stays closed: no listening between turns and no barge-in watch during a reply. Typing or Esc still interrupts. Turning it on during a reply applies from the next reply. Turning it off while you speak ends your turn there: with a streaming recogniser, words it already heard are answered, and with none heard yet the turn is dropped |
| Tab | Move between the composer and the messages. Nothing else takes focus |
| Ctrl+O | The saved chats, to open, search, rename or delete one, or start a new chat. See [Editing the chat](#editing-the-chat) |
| Ctrl+P | The command palette: Try again (while the newest reply can be tried again), New chat, Chats…, Mic on or off, Stop speaking, Diagnostics, Keys and Quit, then Textual's own commands |
| F1, or ? in an empty composer | List every key in plain words. F1 works anywhere on the chat screen and closes the list again; with text in the composer, ? is just typed |
| F12 | Open Diagnostics, or go back to the chat |
| Ctrl+Q | Quit |

#### Editing the chat

The messages show the whole chat, including the turns of a chat you resumed or opened. Press Tab to move to them. The newest turn is selected, marked by a bar on its left, and its keys are listed under it:

| Key | Does |
| --- | --- |
| Up, Down (or K, J) | Select the turn before or after |
| G or Home, Shift+G or End | Select the first or the newest turn. End also follows new turns again as they arrive |
| E | Rewrite the selected reply in place, as you heard it, without its cues. A blank reply is refused: hide or delete the turn instead |
| Shift+E | Rewrite your line of the selected turn in place and send it again: its reply and every later turn are dropped, and the new line is answered afresh. One undo puts them all back. Not offered while a turn is in progress |
| R | Try again: drop the newest reply and answer the same line afresh. Offered only on the newest turn, once its reply is recorded and while it is not hidden. Undo brings the old reply back |
| Y | Copy the selected reply, without its cues |
| H | Hide the selected turn from the AI, or show it again. The chat keeps it |
| D or Delete | Delete the selected turn |
| Z | Undo the last change to a turn in this chat |
| ? | List every key in plain words |
| Escape or Tab | Go back to typing |

You can also use the mouse. Click a message of a recorded turn to select that turn, and click a message of the selected turn to edit it: its reply as E does, your line as Shift+E does (when that is offered). Each item of the keys listed under the selected turn, such as `y Copy`, runs when you click it. The turn in progress takes no clicks.

E and Shift+E open an editor under the turn, in place of the line. Enter saves, Escape keeps the line as it was, and Shift+Enter (if your terminal sends it) or Ctrl+J starts a new line. Ctrl+E opens the text in `$VISUAL` or `$EDITOR` (`vi` when neither is set) and brings back what you save there; the session waits while that editor is open. While a line is open the mic is off, and the state line says `○ Mic off while you edit`; it comes back when you are done, unless you had turned it off yourself. A reply you edit is saved as you wrote it, led by the cue the reply opened with (such as `[warm]`) unless you start it with a cue of your own; its other cues go, because the editor shows the reply without them.

A short message confirms each change, such as `Message hidden from AI · z to undo`. The model is sent your version from the next request on. What it first wrote is kept in the file, so undo can put it back, but undo does not survive a restart or opening another chat. A change is applied between turns: during a reply it waits until the reply is recorded, and while the mic listens it stops the listen, so speech it had started to hear is dropped. Each change is saved to the chat's file at once.

Ctrl+O opens the chats in `FISH_VOICE_CHAT_DIR`, newest first: each with its title (the name you gave it, or else its first line), when it was last used in plain words (`Today 01:33`, `Yesterday`, `Mon`, `Nov 9`) and its last reply as you heard it. The chat open now is in bold. The search field on top filters titles and last replies as you type.

| Key | Does |
| --- | --- |
| Enter | Open the chat: go on with it between turns, under the system prompt you have set now, writing to its file. On `+ New chat`, start one |
| N | Start an empty chat in a new file |
| R | Rename the chat. The name is saved in its file and does not change when it was last used. Escape keeps the old name |
| D | Delete the chat, once you answer `y` to `Delete '…'? y / n`. Deleting the chat open now starts a new one |
| / | Type into the search. Enter or Down goes to the first match |
| Escape | Drop the question or the new name, else close |

A file that is not a chat is left out of the list, and one that cannot be read when you open it is reported in the conversation while the current chat goes on.

#### Diagnostics

F12 opens a screen for tuning, not for chatting. F12 or Escape goes back. Its tabs:

- **Timings**: the last turn as a bar showing where the wait from your last word until you heard audio went (silence, asr, llm, tts, buffer), a table of the last 20 turns (heard, first word, first audio, total, newest first) and the median and 95th percentile wait.
- **Log**: the log. The app keeps the last 1000 lines while this screen is closed, so nothing that happened while you were chatting is lost.
- **Sent to Fish**: the last reply as Fish read it, with its cues. A `<tag>` Fish does not read, such as `<break>`, is already gone here; `FISH_VOICE_SHOW_CUES=1` shows it in the chat as the model wrote it.
- **Session**: the models and voice, and how many of the chat's turns the model is sent (`the model sees 12 of 30 turns`). A turn the model is not sent is hidden, or older than the last `FISH_VOICE_HISTORY_TURNS` visible turns.

While it runs, the app asks the sound card for a bigger playback buffer (`FISH_VOICE_OUTPUT_LATENCY`, `high` in `--tui` by default), lets the playback thread in sooner, and collects garbage less often, because drawing the screen shares a process with playback and otherwise makes it click. Ctrl+C is not quit here, because the app uses it to copy. Without the `tui` extra, `fish-voice --tui` says how to install it and exits 2. Under 50x14 it asks for a bigger window (typing and Ctrl+Q still work). With no terminal on stdin or stdout, `--tui` falls back to the plain loop. `NO_COLOR` is honoured, and `TEXTUAL_ANIMATIONS=none` stops the meter's listening cursor from moving. A modern terminal works best; macOS's Terminal.app is limited to 256 colors, so use iTerm2, Kitty, WezTerm or Ghostty there. Copying uses the terminal's clipboard escape (OSC 52), which most modern terminals support and Terminal.app does not.

### Streaming speech recognition (Fish realtime)

By default (`FISH_VOICE_STT=fish-realtime`) `fish-voice` streams your speech to Fish's own realtime
speech to text (`transcribe-stream-2`) while you talk, on your Fish key. `FISH_VOICE_STT=fish`
waits for a pause instead, then sends the whole utterance to Fish ASR. Fish says for itself when you
have finished, so there is no upload and transcribe step afterwards. The words also appear in
the full-screen app as you say them.

The early end of turn is on by default as well (`FISH_VOICE_EAGER_EOT_THRESHOLD=0.5`, and
`FISH_VOICE_EAGER_TTS=1`). In live sessions with
both on and `drama-3`, that answered in a median 1.42 s from your last word, against 1.68 s
for the clip recogniser (`fish`) with a 0.75 s silence and the turn check on, and 2.30 s for realtime without the early guess. The early speech bills
the characters of replies thrown away. Those are 3 to
12 turns a setup, so read the order and the rough gaps, not the exact figures
([measurements](../../docs/PERFORMANCE.md#measured-which-recogniser-hands-the-turn-over-fastest)).

What happens, and what leaves your machine:

- Nothing is sent while the mic waits for you. The same voice detector as before decides when
  speech starts, and then the first frames are held until there is as much voiced audio as the
  batch path asks for (`FISH_VOICE_MIN_VOICED_FRAMES`), so a knock or a cough never leaves your
  machine. Only then is audio sent, beginning with the held pre-roll so the first word is not
  clipped. A barge-in sends its saved clip first. The audio goes to `FISH_BASE`.
- Fish is also sent the visible conversation as context, so it hears names and replies
  right: up to the last 32 lines, your words and the words of each reply, without cues.
  Fish already transcribed those words and voiced those replies. `FISH_VOICE_STT=fish`
  sends only the audio of each turn.
- Fish ends the turn from what you said and how you said it. There is no threshold to set, and
  any `FISH_VOICE_EAGER_EOT_THRESHOLD` above 0 turns Fish's early end of turn on.
- Fish transcribes only you, leaving out a TV or another voice in the room, and a turn it
  judges not to be yours (noise, another voice) is dropped without an answer.
- If Fish has returned no words 1.2 s after streaming starts, the turn is dropped as noise
  straight away instead of being sent until you stop (a run of taps or knocks, for instance).
  When Fish has said speech started, it gets 1.2 s more for its words first.
- You can talk as long as you like. Fish cuts a turn at about 52 s of speech and starts a new
  one for the rest; the app joins the two, so you are answered once, when you have finished.
- `FISH_VOICE_SILENCE_FRAMES` is still a limit, raised to at least 3 s on this path: if Fish has not ended the turn by then, it is asked to. Fish ends a finished sentence about 1 s after you stop and waits about 2 s when you trail off, so a shorter limit would end every turn first and Fish's judgment would never be used. Turns end a little later than with a short fixed silence; `FISH_VOICE_EAGER_EOT_THRESHOLD` starts the reply earlier.
- If Fish cannot be reached when you start speaking, that turn is heard with Fish ASR from
  the speech already captured, with a warning, so nothing you said is lost. A refused key or a
  missing `websockets` stops the app at the start instead (it is a base dependency of the
  package, so only a broken install lacks it).
- `FISH_VOICE_EAGER_EOT_THRESHOLD` starts the model's reply early. Nothing is shown, spoken or
  added to the history until Fish confirms the same words; if you carried on, or the words
  differ, the early reply is thrown away and asked for again.
- `FISH_VOICE_EAGER_TTS=1` also has Fish start speaking that early reply, with the audio held
  back until Fish confirms the turn. The voice then starts the moment it does, about 0.3 s
  sooner. When you carried on, the held audio is thrown away unheard, and Fish still bills
  the characters it spoke. Only with `FISH_VOICE_EAGER_EOT_THRESHOLD` set and a streamed reply.
- One connection serves the whole conversation. It opens when you first speak and stays open
  between turns, so later turns skip the connect. Only your speech is sent as audio; between
  turns the app sends keepalives and nothing else.
- Fish is told the conversation so far (who said what, without cues, hidden turns left out),
  and each reply you heard is added as it goes, so it hears names and follow-ups better. After
  an edit, a delete or a chat switch, the next turn opens a new connection told the
  conversation again. `FISH_VOICE_STT_TERMS` adds words to listen out for, such as names.
- `FISH_ASR_LANGUAGE` tells Fish which language to expect, so accented speech is heard in
  that language. Fish takes 52 codes for this (`en`, `ja`, `yue` and others), and a tag such as
  `en-US` is sent as its code. Any other value is left out, and Fish detects the language.
- Fish bills an open connection by the second, silence included ($0.12 an hour through
  December 31, 2026, then $0.26), and each
  counts toward your account's concurrency limit. The app closes it after
  `FISH_VOICE_STT_IDLE` seconds (120) with no turn, and the next turn opens a new one. `0`
  closes it after every turn. A turn that ends before Fish commits it (a typed line, a knock)
  closes it too, so nothing Fish says about that turn reaches the next.
- `FISH_VOICE_BARGE_JUDGE=fish` lets Fish judge speech over a reply. Fish is told the reply is
  playing and hears the echo-cancelled mic all through it. When barge-in trips, the reply keeps
  playing for up to `FISH_VOICE_BARGE_JUDGE_WAIT` seconds (1) while Fish decides, at full volume
  unless `FISH_VOICE_BARGE_DUCK_DB` turns it down (off by default; on the sound card sink) so you
  hear you were noticed: an
  acknowledgement such as "mm-hmm" or "right" lets it go on without a stop, and you taking the
  turn stops it as usual. No verdict from Fish in time lets it go on too, so typing or a knock
  does not cut it off, unless Fish's draft of the speech already holds two or more words that are
  not fillers or acknowledgements ("hold on", "no, stop"): Fish sometimes hears words without
  calling them your turn, and those stop the reply. If you keep talking the gate trips again and
  Fish calls it your turn. This sends audio Fish would
  not otherwise get, the room around you while the bot talks, and a real interruption stops
  the reply a little later than with `local` (the default), which stops it at once. Words Fish
  hears and finishes over the reply without barge-in stopping it, such as a few said near its
  end, are your next turn: they are answered once the reply is over, and a lone "mm-hmm" is
  skipped. Words Fish finishes after the next listen began go in front of what you say next.
- Fish's OpenAI-compatible realtime socket is not used: it returns the transcript once, after a `commit`, with no words while you speak, and it refuses server-side voice detection.
- A transcript is judged exactly as a Fish one is: quit words, stray "mm-hmm" over a reply, and
  stale copies of the last line are dropped.
- Only the PortAudio microphone path streams. Typed lines, mute and interrupt work as before.

### Sounding more human (opt in)

Five settings, each off by default, so nothing changes until you turn one on.

**End-of-turn check** (`FISH_VOICE_TURN_CHECK=1`, Fish speech recognition only). The Fish path waits
`FISH_VOICE_SILENCE_FRAMES` (1.2 s) of quiet before every reply, because a shorter wait cuts you off
mid-thought. With the check on, the first wait is short (`FISH_VOICE_TURN_SILENCE_FRAMES`, 12 frames,
about 0.36 s) and the words decide. A clip that ends on a comma, an ellipsis, "and", "but",
"because", "the", "um" or a preposition, or in the middle of a list of numbers, is not taken as the end of the turn.
A clip that ends with a full stop, a question mark, an exclamation mark or a short answer is.

- While the clip is transcribed, the mic is already listening again. If the turn was over, that
  recording is closed before the reply starts. If it was not, what you say next is transcribed too and
  joined to the first part, and the whole line is judged and answered as one. The first part is never
  dropped, even when nothing more comes.
- You wait at most as long as before. A continuation ends on `FISH_VOICE_TURN_EXTEND_FRAMES` of
  quiet (40, the old limit), and the wait for it to start is that minus the short silence. At most
  `FISH_VOICE_TURN_EXTENSIONS` (1, or 2) continuations are joined to one turn.
- Quit words, mute, a typed line and Ctrl+C work while it waits. Mute closes the mic and drops the
  turn, and a muted mic is never reopened for a continuation.
- The judgement reads English. Text in another language is judged by its punctuation alone.
  Fish realtime has its own turn detection, so the check does nothing with `FISH_VOICE_STT=fish-realtime`.
- The log (`--debug`) shows `turn.extend` with the reason each time it waits for more.

**Tone as context** (`FISH_VOICE_HEAR_TONE=1`, experimental, both Fish recognisers).
`transcribe-1-pro` marks how speech sounds in its text (`[laughter]`, an emotion word), and the app
removes those marks before the model sees your words. With `FISH_VOICE_STT=fish-realtime`, the
setting asks Fish for its sound tags (`[laughs]`, `[sighs]`, `[pause]`), which it otherwise leaves
out; an early reply (`FISH_VOICE_EAGER_EOT_THRESHOLD`) is written with the tone heard so far, and
asked for again if the confirmed turn sounded different. A turn that is only a sound is not answered. With this on, the marks are kept
beside the clean text, and the model is told how you sounded for that turn only, in a
note after your line: `(Note on how they sounded: laughter, tired. This is not something they said.
Do not repeat or mention it, and never write it as a [cue] or in brackets.)`

- The note is added to the request for that turn and never saved. History and the screen keep your plain words, and the next
  request has no memory of it.
- It is not in the speech path. The note is in round brackets, which the text scrubber
  removes, so a model that echoes it halfway through a reply is not heard saying it.
  A reply made of nothing but the note would be spoken, so this is a safeguard and not a guarantee.
- Only a few plain words from Fish are passed on (at most three marks, none with digits or symbols).
- It is unproven how well it works on real speech. Try it and judge the replies.

**Loudness** (`FISH_VOICE_NORMALIZE_LOUDNESS=1`). Fish voices differ by up to 19 dB in level, and the
realtime socket cannot ask Fish to even them out. The app measures the speech in each reply as it
arrives and brings it to `FISH_VOICE_LOUDNESS_TARGET_DB` (-18 dBFS while speaking), then limits any peak above that so a boost never clips.

- The level is set from the first chunk of the reply and drifts slowly after that, so a loud word does
  not make the next quiet one pump. Pauses are not counted as speech and are not boosted.
- The change is at most 12 dB up or down. A very quiet voice ends up quieter than the target.
- It runs before the sound goes to the speaker and to the echo canceller, so the canceller sees
  what the speaker plays. It does not touch your system volume and adds no delay.
- It applies to PCM playback (the default speakers). mpv plays mp3 and is left alone.

**Room tone** (`FISH_VOICE_ROOM_TONE=1`). On a real call the line is never silent: an open mic always
carries a little room. Here the speaker otherwise plays true silence before, between and after replies,
which sounds like the line dropped. With room tone on, a quiet bed of soft room air plays for the whole
call, under the replies and in every pause, at `FISH_VOICE_ROOM_TONE_DB` (-66 dBFS, the level of a measured quiet room).

- No file is needed. The bed is generated, shaped on a measured quiet room: a gentle fall of about
  2.4 dB an octave, darker above about 1.2 kHz, over a faint hiss floor, with a slow drift.
- To use a room of your own instead, run `fish-voice --record-room-tone room.wav`, stay silent for 30
  seconds, and set `FISH_VOICE_ROOM_TONE_FILE=room.wav`. It loops with a crossfaded seam at
  `FISH_VOICE_ROOM_TONE_DB`, whatever level it was recorded at. Everything under 80 Hz and the mains
  hum are cut first: a desk recording is often mostly fan or building rumble, which would otherwise
  set the level and leave the audible room far too quiet.
- The speaker output stays open for the session instead of opening for each reply. PortAudio asks for
  each block through a callback, which mixes the bed with any reply audio waiting in a short queue, so
  nothing on a Python thread has to keep the speaker fed. The bed fills the wait before a reply too.
- It fades in and out on an equal-power curve. Interrupting a reply fades it out over 20 ms and drops the
  rest, so the voice tails off instead of clicking.
- The level is steady by default. `FISH_VOICE_ROOM_TONE_LIFT_DB` raises it a little while a reply plays,
  as an open mic picks up more room, and `FISH_VOICE_ROOM_TONE_DIP_DB` lowers it after
  `FISH_VOICE_ROOM_TONE_DIP_AFTER` seconds with no reply, as call apps' noise suppression settles.
- The echo canceller hears the bed with the voice and removes both. Barge-in knows a reply is playing from
  the reply alone, so the bed never counts as the bot talking. Without echo cancellation, a level that could
  reach the mic's speech floor is warned about at the start.
- The level meter shows only the reply.
- It applies to the speaker sink only. Files, stdout and mpv get the reply alone.

**Call character** (`FISH_VOICE_CALL_CHARACTER`, `auto` by default: `light` on the speaker, off for
files, stdout and mpv; or `off`, `light`, `medium` or `strong` everywhere). Fish's voice is clean and
dry, like a studio recording. Someone on Discord, Zoom or FaceTime sounds like they are somewhere.
This gives each reply three light touches, in this order, after the sentence fades and before loudness:

- Everything under about 80 Hz is removed, as a call app's mic chain does.
- A few faint early reflections of a small room (3 to 20 ms, no reverb tail), so the voice sounds placed.
- Gentle soft-knee leveling (about 1.6:1 to 2.3:1), so quiet syllables come up a little, as call
  apps' gain control does. Part of the level it takes is given back, and a loudness target still holds.

It never narrows the voice to a telephone band and adds no codec damage: the voice stays wideband and
clear. It pairs with room tone: room tone fills the gaps, call character places the voice. PCM only;
mpv plays mp3 and is left alone.

## Extras

| Extra | Pulls in |
| --- | --- |
| `speakers` | `sounddevice` |
| `vad` | `webrtcvad-wheels` |
| `aec` | `pywebrtc-audio` |
| `cli` | the three above, plus `openrouter` |
| `silero` | `pysilero-vad`, for `FISH_VOICE_VAD_ENGINE=silero` |
| `tui` | `textual`, for `fish-voice --tui` |
| `fish-realtime` | `websockets`, for `FISH_VOICE_STT=fish-realtime` (the same) |

`import fish_audio_suite_voice` works without them. The heavy imports happen inside the functions that need them.

## Voice detectors

One detector decides which 30 ms frames hold speech, both for starting and ending your turn and for barge-in. `FISH_VOICE_VAD_ENGINE` picks it:

- `webrtc` (the default) is WebRTC's VAD. It is small and fast, but it calls many short sounds speech, such as key clicks and steady fan noise.
- `silero` is Silero VAD v6, a small neural model run in C++ by `pysilero-vad`. It tells speech from clicks and noise much better, and costs about half a millisecond per frame. Install the `silero` extra.
- `package.module:factory` loads your own. `factory(strictness)` gets `FISH_VOICE_VAD` (0 to 3) and returns an object with `is_speech(frame: bytes, sample_rate: int) -> bool`, which is called with each 30 ms frame of 16 kHz mono 16-bit PCM in order. `webrtcvad.Vad` has this shape. A new detector is opened for every listen and every barge-in watch, so it can keep state between frames.

For Silero, `FISH_VOICE_VAD` sets the speech probability a frame must reach: 0.35, 0.5, 0.65 or 0.8. If the chosen detector cannot load, `fish-voice` stops at start-up and says why.

To compare detectors on your own room and keyboard, record once and play it through each: `uv run python scripts/vad_compare.py --record 30 take.wav`. See [scripts/README.md](../../scripts/README.md#vad_comparepy).

## Command line

| Flag | Does |
| --- | --- |
| `--smoke` | Speak one line to a WAV file and exit. Opens no mic and needs no LLM |
| `--record-room-tone PATH` | Record 30 s of your quiet room from the mic to a WAV for `FISH_VOICE_ROOM_TONE_FILE`, then exit |
| `--out PATH` | Where `--smoke` writes. Default: a new file in the temp directory |
| `--playback NAME` | `sounddevice`, `file`, `stdout` or `mpv`. Overrides `FISH_VOICE_PLAYBACK` |
| `--prompt-file PATH` | A character file. Overrides `FISH_VOICE_SYSTEM_PROMPT_FILE` |
| `--env-file PATH` | A dotenv file to load, repeatable. For a key in two files, the first wins. Default: `./.env` when it exists |
| `--tui` | The [full-screen app](#the-full-screen-app). Needs the `tui` extra |
| `--debug` | Event log on stderr. Same as `FISH_VOICE_DEBUG=1` |
| `--trace` | `--debug` plus mic heartbeats, raw audio events and HTTP lines. Same as `FISH_VOICE_DEBUG=2` |
| `--log-dir DIR` | Write a complete log of the run to a new file in `DIR`. Overrides `FISH_VOICE_LOG_DIR` |
| `--resume [CHAT]` | Go on with a [saved chat](#saved-chats): the most recent one, or the one whose id starts with `CHAT`, or the file `CHAT` |

`fish-voice` exits 0 on quit. `--smoke` exits 1 when Fish fails or sends less than 1 kB of audio. Exit 2 means the run could not start or cannot go on:

- `FISH_API_KEY`, `FISH_VOICE_ID`, the LLM key or the model is missing,
- the playback sink cannot play a reply (`file`, an unknown name, or `mpv` not on `PATH`),
- the voice detector cannot load, or the streaming recogniser cannot be used,
- `--prompt-file` cannot be read, or `--tui` is used without the `tui` extra,
- `--resume` finds no chat, more than one, or a file it cannot read,
- PortAudio is missing,
- Fish ASR or TTS answers 401, 402 or 403,
- the LLM answers 401, 402 or 404, or no provider serves the model.

## Settings

Every variable is read once at startup into frozen settings objects. A `FISH_VOICE_*` or `FISH_LLM_*` value that is not a number, not one of the listed words, or out of range is ignored with a warning on stderr, and the default is used. The Fish speech numbers in the Speech table are clamped into their range instead, and one that is not a number falls back to its default without a warning.

Required:

| Variable | Default |
| --- | --- |
| `FISH_API_KEY` | none |
| `FISH_VOICE_ID` | none |
| `FISH_LLM_API_KEY` (fallback: the provider's own key variable, see above) | none. Duplex only |
| `FISH_LLM_MODEL` (the provider's model variable first, then this) | none. Duplex only |

Speech:

| Variable | Default |
| --- | --- |
| `FISH_BASE` | `https://api.fish.audio` |
| `FISH_TTS_MODEL` | `s3-pro`. Also `s3-pro-free`, the same model free for testing under fair use, with no latency guarantee, and `s2.1-pro`, `s2-pro` or `drama-3`. Check the spelling: Fish serves a name it does not know as `s3-pro`, and bills it |
| `FISH_LATENCY` | `balanced`. Also `normal` or `low`. On `s3-pro`, `normal` sends no audio until the whole first chunk of text is spoken, which can delay a reply by seconds. `low` helps only `s3-pro`: first audio about 475 ms against 540 ms at `balanced`. `s3-pro-free` does not offer `low`, so it is sent `balanced`, with one warning |
| `FISH_SPEED` | `1`. 0.5 to 2. `s3-pro-free` and `s2.1-pro-free` take only `1` and are sent that |
| `FISH_VOLUME` | `0` (dB). `s3-pro-free` and `s2.1-pro-free` take only `0` and are sent that |
| `FISH_TEMPERATURE`, `FISH_TOP_P` | `0.7`, `0.7`. 0 to 1. `s3-pro` accepts them and sets its own |
| `FISH_REPETITION_PENALTY` | `1.2` |
| `FISH_CHUNK_LENGTH` | `200`. 100 to 300, for a self-hosted base too: the Fish SDK's `TTSConfig` refuses more than 300. `s3-pro` chunks by itself |
| `FISH_MIN_CHUNK_LENGTH` | `50`. 0 to 100 |
| `FISH_SAMPLE_RATE` | `44100` |
| `FISH_ASR_LANGUAGE` | omitted, so Fish detects the language. A code such as `en` or `yue`, a tag such as `en-US`, which is sent as its code (`en`), or an English name such as `English`. `transcribe-1-pro` gets only two-letter codes; a name or a three-letter code is left out there. With `FISH_VOICE_STT=fish-realtime` that code is sent only when it is one of the 52 Fish takes there (such as `en`, `ja` or `yue`); any other leaves Fish to detect the language |
| `FISH_ASR_MODEL` | `transcribe-2-pro`, or `transcribe-1-pro`. Fish retires `transcribe-1` on December 31, 2026 and serves it as `transcribe-2-pro` from then on. Any other id uses the default |
| `FISH_VOICE_PLAYBACK` | `sounddevice`, or `file`, `stdout`, `mpv`. Duplex exits 2 on `file`, an unknown name, or `mpv` when it is not on `PATH` |
| `FISH_VOICE_DEVICE` | host default. A PortAudio index or name, used for both the mic and the speaker |
| `FISH_VOICE_OUTPUT_LATENCY` | `auto`, or `low` / `high`. A bigger playback buffer (`high`) stops clicks when the machine is busy, and starts the sound a little later. `auto` is `high` in `--tui` and in `VoiceEngine` (the daemon), and `low` otherwise |

LLM:

| Variable | Default | Effect |
| --- | --- | --- |
| `FISH_LLM_PROVIDER` | unset | `openrouter` or `experiential`. Sets the default base, key variable and model variable. Unset or `custom` follows `FISH_LLM_BASE`. See above |
| `FISH_LLM_BASE` | the provider's base, else `https://openrouter.ai/api/v1` | API base URL, including the version path |
| `FISH_LLM_REASONING_EFFORT` | unset | `none`, `minimal`, `low`, `medium`, `high` or `max`. Which values work depends on the model's route |
| `FISH_LLM_TEMPERATURE` | `0.8` | 0 to 2 |
| `FISH_LLM_TIMEOUT` | `120` | Seconds per request. Above 0 |
| `FISH_LLM_MAX_TOKENS` | `1200` | Completion cap. At least 1 |
| `FISH_LLM_NITRO` | off | OpenRouter only. Adds `:nitro` to the model |
| `FISH_LLM_PROVIDER_SORT` | `latency` | OpenRouter only. `latency`, `throughput`, `price` or `off` |
| `FISH_LLM_SERVICE_TIER` | unset | OpenRouter only. `default`, `flex`, `priority` or `ultrafast`. Unset lets OpenRouter pick. Higher tiers cost more |
| `FISH_LLM_REFERER`, `FISH_LLM_TITLE`, `FISH_LLM_CATEGORIES` | this project's | OpenRouter attribution. Empty disables |
| `FISH_LLM_CONTINUE` | off | Send one more request when a reply stops mid-sentence |
| `FISH_VOICE_SYSTEM_PROMPT` | the voice default | System prompt text, used as written. Set but blank sends no system prompt |
| `FISH_VOICE_SYSTEM_PROMPT_FILE` | none | A character file. The voice rules follow it, or go where `{{default_prompt}}` is in the file. Beats `FISH_VOICE_SYSTEM_PROMPT`. See characters above |
| `FISH_VOICE_HISTORY_TURNS` | `20` | User and assistant pairs kept, at least 1. Over it, the oldest quarter goes at once, so the start of the prompt stays the same for several turns and a provider's prompt cache keeps working |
| `FISH_VOICE_HISTORY_CUE_TURNS` | unset | How many of the latest replies the model is sent with their cues. Older ones are sent without them, because the model copies the cues it sees. `0` sends none. Unset keeps the cues in every reply. Apart from this setting, when the last two replies opened with the same exclamation or sound set off by a comma or other mark ("Well," but not "I think"), the next request carries a note on your line asking for another opening |
| `FISH_VOICE_STREAM_TTS` | on | Speak the reply while the model is still writing it. See streaming above |
| `FISH_VOICE_REPEAT_WINDOW` | `1.5` | Seconds. A line equal to the previous one is dropped only if it ends this soon after the mic opens. 0 never drops a repeat |
| `FISH_TTS_MOOD_LEAD`, `FISH_TTS_DROP_NARRATION` | off | See roleplay helpers |
| `FISH_TTS_CUES` | `official` | `official` keeps only Fish's own cues and maps the rest to the nearest one (`[smiling]` becomes `[happy]`) or drops them. `free` sends every cue as written. Ignored with `drama-3`, which always gets them as written. See cues in replies |

Speech recognition. See [Streaming speech recognition](#streaming-speech-recognition-fish-realtime).

| Variable | Default | Effect |
| --- | --- | --- |
| `FISH_VOICE_STT` | `fish-realtime` | `fish` sends a clip to Fish ASR when you stop. `fish-realtime` streams your speech to Fish's realtime speech to text |
| `FISH_VOICE_EAGER_EOT_THRESHOLD` | `0.5` | 0 is off; 0.3 to 0.9 turns it on. Fish says when a turn is probably over a little before it is sure, and the reply starts being written then, held back until Fish confirms it. Starts the reply sooner, and costs 50 to 70 percent more model calls. See the streaming section |
| `FISH_VOICE_EAGER_TTS` | on | With the early end of turn on, Fish speaks the early reply too and its audio is held until the turn is confirmed, so the voice starts about 0.3 s sooner. Audio for a turn you carried on is thrown away, and its characters are still billed |
| `FISH_VOICE_EAGER_PLAY` | off | An experiment. With `FISH_VOICE_EAGER_TTS`, the early reply plays at once instead of being held. It only starts sooner when its first audio is ready before Fish confirms the turn, which two live sessions never saw. When you carry on or the confirmed words differ, it is cut mid-word |
| `FISH_VOICE_STT_TERMS` | unset | `fish-realtime` only. Comma-separated words to listen out for, such as names. At most 100, each at most 32 characters; others are dropped with a warning |
| `FISH_VOICE_STT_IDLE` | `120` | `fish-realtime` only. Seconds without a turn before the connection kept open between turns is closed, since Fish bills it while open. `0` closes it after every turn. 0 to 3000 |
| `FISH_VOICE_STT_HOLD_MS` | `1200` | `fish-realtime` only. When Fish ends a turn on words that trail off ("I mean...", "so, um", "and"), the turn stays open this many milliseconds for the rest, and speech in that time joins it. With none, the words are sent as they were. A reply started early for the cut words is thrown away. Each turn is held at most twice. `0` sends them at once. 0 to 3000 |
| `FISH_VOICE_STT_SAVE_DIR` | unset | A folder. Each streamed turn's audio, as the recogniser was sent it, is saved there as a 16 kHz WAV, to find out why it heard nothing. Only for debugging: it writes your voice to disk |
| `FISH_VOICE_SHADOW_JUDGES` | unset | `fish-realtime` only. A trial that never changes when a turn ends. Comma-separated end-of-turn judges to ask at each pause: `words` (the local check on the words), `prosody` (the local check on the voice: at each pause it compares the last half second of your audio with your own voice over the session, and counts how many end-of-turn cues it hears: quieter than usual, fading, low in your pitch range, and pitch falling or rising rather than level; it needs about three seconds of your speech first, and logs a `shadow.prosody` line with the raw cues), `smart-turn` (Pipecat's [Smart Turn v3.2](https://huggingface.co/pipecat-ai/smart-turn-v3), BSD-2-Clause: an 8 MB model on this machine, no key, that hears the last 8 s of your turn, the pause included, and says how likely you are done; about 50 to 60 ms of one CPU core a pause; needs the `turn` extra (`--extra turn`) and fetches the model once into `~/.cache/fish-audio-suite`), `local` (an open decision model on this machine, served by [Ollaya](https://github.com/ollaya-dev/ollaya) or Ollama, no key), and on `OPENROUTER_API_KEY`: `pplx` (Perplexity's Decider Flash 1.3, free), `pplx-full` (Perplexity's Decider 1.3, free), `jev` (TypeSafe's Jev 1.14), `d1.2` and `d1-ultra` (Liquid AI's d1.2 and d1.3-ultra) and `clef` (Cloudflare's Clef 2). The judges at one pause are asked at the same time, so adding one does not slow the others. Each answer is logged with how sure it was and how long it took. The decision models are sent your words so far and the bot's last line. Score them with `scripts/shadow_report.py`, which also scores each judge paired with `prosody` |
| `FISH_VOICE_SHADOW_SMART_TURN_MODEL` | unset | A local copy of `smart-turn-v3.2-cpu.onnx` for the `smart-turn` judge, instead of fetching it |
| `FISH_VOICE_SHADOW_PAUSE_MS` | `250` | How long you are quiet before the judges are asked. 100 to 1000 |
| `FISH_VOICE_SHADOW_LOCAL_URL` | `http://localhost:11435` | Where the `local` judge's Jev-compatible server listens (Ollaya's port; Ollama's is `http://localhost:11434`). It is sent `POST /v1/systemone` |
| `FISH_VOICE_SHADOW_LOCAL_MODEL` | `pplx-decider` | The decision model the `local` judge asks. Without an NVIDIA or Apple GPU a 4B model may answer too late to help; try a small encoder such as Ollaya's `laya:en` |

Sounding more human. All off by default. See [Sounding more human](#sounding-more-human-opt-in).

| Variable | Default | Effect |
| --- | --- | --- |
| `FISH_VOICE_TURN_CHECK` | off | End the first clip on a short silence and let the words decide whether the turn is over. Fish ASR only |
| `FISH_VOICE_TURN_SILENCE_FRAMES` | `12` | About 0.36 s of quiet that ends the first clip while the check is on. At least 1, and never more than `FISH_VOICE_SILENCE_FRAMES` |
| `FISH_VOICE_TURN_EXTEND_FRAMES` | `40` | Quiet frames that end a continuation, about 1.2 s. At least 1. The wait for it to begin is this minus `FISH_VOICE_TURN_SILENCE_FRAMES` |
| `FISH_VOICE_TURN_EXTENSIONS` | `1` | Continuations one turn may have, 1 or 2 |
| `FISH_VOICE_HEAR_TONE` | off | Experimental. Tell the model how you sounded (`laughter`, `tired`) for that turn only, from the marks Fish puts in its text, on either recogniser |
| `FISH_VOICE_SHOW_CUES` | off | Show each reply's cues and tags (`[warm]`, `<whisper>`, `<break>`) in the full-screen chat, in the accent colour, as the model wrote them. Off shows a reply as it is heard. A `<tag>` Fish does not read is still dropped before it is spoken |
| `FISH_VOICE_NORMALIZE_LOUDNESS` | off | Bring each reply to a steady level, with a soft limiter, before it plays |
| `FISH_VOICE_CALL_CHARACTER` | `auto` | Make each reply sound like a person on a VoIP call: `auto` (light on the speaker, off for files, stdout and mpv), `off`, `light`, `medium` or `strong` |
| `FISH_VOICE_ROOM_TONE` | off | A quiet bed of room sound under the whole call, on the speaker sink only |
| `FISH_VOICE_ROOM_TONE_DB` | `-66` | Its level in dB below full scale, -80 to -35 |
| `FISH_VOICE_ROOM_TONE_LIFT_DB` | `0` | How much it rises while a reply plays, 0 to 6. 0 keeps it steady |
| `FISH_VOICE_ROOM_TONE_DIP_DB` | `0` | How much it sinks after a long silence, 0 to 12. 0 keeps it steady |
| `FISH_VOICE_ROOM_TONE_DIP_AFTER` | `6` | Seconds with no reply before the dip, 1 to 60 |
| `FISH_VOICE_ROOM_TONE_FILE` | unset | A 16-bit WAV to loop instead of the generated bed. `fish-voice --record-room-tone PATH` records one |
| `FISH_VOICE_LOUDNESS_TARGET_DB` | `-18` | The level, in dB below full scale, that speech is brought to. Read only with `FISH_VOICE_NORMALIZE_LOUDNESS`. -40 to -6 |

Listen and interrupt. Times are approximate at 30 ms frames.

| Variable | Default | Effect |
| --- | --- | --- |
| `FISH_VOICE_SPEECH_FRAMES` | `4` | About 120 ms of voiced frames before speech counts. At least 1 |
| `FISH_VOICE_PRE_PAD_FRAMES` | `20` | Frames kept before the start. Raised to at least `FISH_VOICE_SPEECH_FRAMES` plus 6 |
| `FISH_VOICE_MIN_RMS` | `200` | Listen floor seed, above 0. It can rise in a loud room |
| `FISH_VOICE_MIN_VOICED_FRAMES` | `12` | About 360 ms of voice before a clip is sent to speech recognition. Drops a cough. 1 to 2000 |
| `FISH_VOICE_SILENCE_FRAMES` | `40` | About 1.2 s of quiet ends the turn. At least 1 |
| `FISH_VOICE_VAD` | `1` | Voice detector strictness, 0 to 3. Higher is pickier. Listening and barge-in both use it |
| `FISH_VOICE_VAD_ENGINE` | `webrtc` | The voice detector: `webrtc`, `silero` (the `silero` extra) or a plugin as `package.module:factory`. See [Voice detectors](#voice-detectors) |
| `FISH_VOICE_COOLDOWN` | `0.3` | Seconds after a reply before the next listen starts. A barge-in skips it |
| `FISH_VOICE_FADE_MS` | `4` | Milliseconds of fade at each sentence start and end (a sound next to silence), so it does not click. 0 to 50, and 0 turns it off |
| `FISH_VOICE_BLEED_DELAY` | `0.9` | Seconds the mic is ignored after a reply starts, when AEC is off or missing |
| `FISH_VOICE_AEC` | on | `0` turns off echo cancellation. Gain and noise suppression stay |
| `FISH_VOICE_AEC_WET` | `0.85` | While the speaker plays, the share of echo-cancelled mic mixed with the raw mic, 0 to 1 |
| `FISH_VOICE_AEC_BLEED_DELAY` | `0.3` | Seconds the mic is ignored after a reply starts, once AEC3 is loaded |
| `FISH_VOICE_AGC` | on | Raise a quiet voice to a steady level before anything listens. `0` turns it off |
| `FISH_VOICE_NOISE_SUPPRESSION` | `18` | Decibels of steady background noise (fans, hum) removed from the mic: `0` (off), `6`, `12`, `18` or `21` |
| `FISH_VOICE_UNPROCESSED_TURN_AUDIO` | off | `1`: Fish realtime speech recognition, the Fish barge-in judge and the prosody shadow judge hear the mic after the high-pass filter and echo cancellation, before gain and noise suppression. The gates keep the processed mic. See [Echo and barge-in](#echo-and-barge-in) |
| `FISH_VOICE_BARGE_FRAMES` | `10` | Loud voiced frames that interrupt (about 300 ms). They need not be in a row: three missed frames take one hit back. At least 1 |
| `FISH_VOICE_BARGE_RMS` | `220` | Barge floor seed, above 0. It follows the room, never below this. With automatic gain on, typing can pass 220 ([#58](https://github.com/kzndotsh/fish-audio-suite/issues/58)) |
| `FISH_VOICE_BARGE_PLAYING_GAIN` | `2.2` | Floor multiplier while the speaker plays and AEC is off. At least 1 |
| `FISH_VOICE_BARGE_JUDGE` | `local` | `fish` lets Fish's realtime recogniser decide whether speech over a reply was an "mm-hmm" (the reply goes on) or you taking the turn (it stops). Needs `FISH_VOICE_STT=fish-realtime`, else `local` is used with a warning. It sends the echo-cancelled mic to Fish for the whole of every reply. See [Fish realtime](#streaming-speech-recognition-fish-realtime) |
| `FISH_VOICE_BARGE_JUDGE_WAIT` | `1.0` | With `FISH_VOICE_BARGE_JUDGE=fish`, the longest the reply keeps playing after barge-in trips while Fish decides; with no verdict from Fish by then it goes on, unless Fish drafted, since the trip, two or more words that are not fillers, acknowledgements, sound tags or a made-up caption (two CJK characters count as a word). 0.2 to 3 |
| `FISH_VOICE_BARGE_DUCK_DB` | `0` (off) | With `FISH_VOICE_BARGE_JUDGE=fish`, how far the reply's volume drops while Fish decides, in dB; an acknowledgement, or no word in time, brings it back; 0 is off. Sound card playback only. 0 to 40 |
| `FISH_VOICE_DEBUG` | off | `1` or `--debug` logs events. `2`, `trace` or `--trace` adds mic heartbeats, raw audio events, HTTP lines and each raw chat event (`llm event`) |
| `FISH_VOICE_SAVE_CHATS` | on | Save each chat to a file, so `--resume` can go on with it. `0` saves nothing. See [Saved chats](#saved-chats) |
| `FISH_VOICE_CHAT_DIR` | unset: `$XDG_DATA_HOME/fish-audio-suite/chats` | The folder chats are saved in and `--resume` looks in. Unset, it is under `XDG_DATA_HOME`, or `~/.local/share/fish-audio-suite/chats` when that is unset or not an absolute path. Made readable only by you |
| `FISH_VOICE_LOG_DIR` | unset | A folder. Each run writes a complete log to a new `fish-voice-<time>.log` there, at the most detailed level (events, mic heartbeats, raw traffic), whatever the screen shows. It also holds what you said and what the model answered, and is readable only by you. `--log-dir DIR` does the same. Beside each `.log` is a `.jsonl` with the same lines as JSON objects (event name, session id, turn, trace id, and each `key=value` number as a field), for scripts and DuckDB |
| `FISH_VOICE_LOG_RESOURCES_S` | `5` | Seconds between `proc.sample` lines in the debug log: CPU (percent of one core), the whole machine's CPU and load average (so a glitch caused by another program shows), memory, threads, event-loop lag and GC pauses. Each turn's end and the session's end write one too. `0` turns them off |
| `FISH_VOICE_HANG_DUMP_S` | `10` | With a log file: when the event loop has been stuck this many seconds, every thread's stack is written to `<log>.stacks.txt` beside it, as is a crash in native code. `0` turns it off |
| `FISH_VOICE_ASYNCIO_DEBUG` | off | `1` turns on asyncio's debug mode: each callback that holds the event loop over 50 ms is logged with what it was. It slows the loop, so use it to look into a problem |

`dev.sh` also reads `FISH_VOICE_ENV_FILE` (env file path), `FISH_VOICE_PORTAUDIO_LIB` (library directories), and `FISH_VOICE_NIX=1` (build PortAudio with nix on a host that is not NixOS).

Commented copies live in [`.env.example`](../../.env.example).

## License

[MIT](../../LICENSE)
