# Performance

How fast `fish-voice` answers, where the time goes, what the code already does about it, and the settings that trade a little quality for speed. The proxy has its own section at the end.

## Where a turn's time goes

A turn starts when you stop talking and ends when you hear the first word of the reply. With good settings it takes about 1.2 to 1.5 seconds ([measured below](#measured-which-recogniser-hands-the-turn-over-fastest)). Here is one real turn on the batch recogniser (`FISH_VOICE_STT=fish`):

| Step | Time | What decides it |
| --- | --- | --- |
| Silence that ends your turn | 0.75 s | `FISH_VOICE_SILENCE_FRAMES` |
| Fish speech-to-text | 0.15–0.3 s | Fish, clip length, a warm connection |
| LLM first token | 0.3–0.7 s | The model and the provider serving it |
| First sentence written | about 0.2 s | The model's tokens per second |
| Fish text-to-speech first audio | about 0.3 s on a kept socket, about 0.5 s on its first reply | `FISH_LATENCY` |

With streamed speech (`FISH_VOICE_STREAM_TTS=1`, the default) the Fish websocket opens while the LLM is still thinking, so its connect time (about 0.3 s) is hidden. Either way a socket is opened in the background before each turn when none is kept (`FishSpeaker.warm`), so a whole reply, and the first reply after a barge-in, do not wait for the connect. Fish's own setup on a socket's first reply is not hidden: see [the kept TTS socket](#speaking). The LLM is usually the step that varies most from one turn to the next.

With `FISH_VOICE_STT=fish-realtime` the first two rows change. Your speech is recognised while you talk, so there is no clip to upload, and Fish decides when you have finished. If Fish has not ended the turn by the silence limit, the app asks it to. `FISH_VOICE_EAGER_EOT_THRESHOLD` goes further and starts the model on Fish's early guess, for about 50 to 70 percent more model calls.

### Measured: which recogniser hands the turn over fastest

Five live sessions on 2026-12-07, one setting changed per session, everything else as in the recommended block below, with `FISH_TTS_MODEL=drama-3`, `FISH_VOICE_EAGER_TTS=1`, `FISH_VOICE_EAGER_PLAY=1` and echo cancellation loaded. On another TTS model, or without the early speech, expect the same order between rows but not the same seconds. The early guess costs 50 to 70 percent more model calls, and the early speech bills Fish for the characters of every reply thrown away when you carry on; the 0.9 s gain is for the two together. The turn gap is from your last word to the first audio of the reply (`e2e` in the log). Make the table again from your own logs with `uv run python scripts/turn_report.py path/to/logs/*.jsonl` (with no paths it reads `logs/` in the repository; see [scripts](../scripts/README.md)).

| Setup | Turns | Turn gap, median | Range | Fish end of turn, median | LLM first token, median |
| --- | --- | --- | --- | --- | --- |
| `fish-realtime`, early end of turn on (`FISH_VOICE_EAGER_EOT_THRESHOLD=0.5`) | 12 | 1.42 s | 0.69–6.38 s (the rest at most 3.21 s) | 0.85 s | 0.12 s |
| `fish` (clip sent when you stop), with `FISH_VOICE_SILENCE_FRAMES=25` and `FISH_VOICE_TURN_CHECK=1` | 3 | 1.68 s | 1.50–1.83 s | 0.66 s | 0.60 s |
| `fish-realtime`, early end of turn off | 4 | 2.30 s | 1.81–2.84 s | 0.83 s | 1.01 s |

- The batch row is the batch recogniser tuned as in the commented lines of the block below, not its defaults: with the default 1.2 s silence and no turn check, its end of turn alone is over 1.2 s.
- The early end of turn is what makes `fish-realtime` fast. Fish takes about as long to end the turn either way. With the early guess the reply has been written in the background by then, so the model's first token costs nothing on most turns. Without it, the whole first token is paid after the turn ends, and the realtime path is slower than the batch one.
- The 6.4 s turn was the LLM provider taking 5.5 s for a first token, and the 3.2 s turn was Fish waiting 2.2 s on a sentence that trailed off. Neither is the handoff itself.
- Fish's realtime recogniser has no threshold to tune. Any value above 0 turns the early guess on, so "a few thresholds" is on against off.
- Three to twelve turns a setup is a small sample. Read the gaps between rows (about 0.3 s and 0.9 s), not the second decimal.

The realtime rows include sessions with `FISH_VOICE_COOLDOWN` at 0.3 and 0.8 s and `FISH_VOICE_AEC_BLEED_DELAY` at 0.15 and 0.3 s. Neither changed the turn gap, which is measured after you stop talking. With the bleed delay at 0.15 s, none of the five barge-in trips in this sample came within 3 s of the gate opening, so it showed no speaker echo getting through, but four replies are too few to change that default. The cooldown is now 0.3 s by default: it leaves the turn gap alone, and hears a quick answer sooner.

## Recommended settings for low latency

> [!TIP]
> The streaming recogniser, the early reply, streamed speech and the 0.3 s cooldown are the defaults. Add the rest to `.env`. Each one is a trade-off, described in the sections below.

```bash
FISH_LATENCY=balanced            # Fish's recommended mode for voice agents (the voice default)
# Only with FISH_VOICE_STT=fish, where a silence ends your turn instead of Fish:
# FISH_VOICE_SILENCE_FRAMES=25   # end your turn after 0.75 s of silence (default 1.2 s)
# FISH_VOICE_TURN_CHECK=1        # or let the words decide
FISH_VOICE_MIN_VOICED_FRAMES=7   # let a one-word "yes" through (default needs 360 ms)
FISH_LLM_PROVIDER_SORT=latency   # the default: route to the provider with the fastest first token
```

Then pick a fast model (see [Choosing an LLM](#choosing-an-llm)).

## What the code already does

You get these without changing any settings.

### Speaking

- **Streamed replies.** By default (`FISH_VOICE_STREAM_TTS=1`), tokens go to Fish as they arrive. The first sentence is flushed as soon as it ends, so you hear it while the model is still writing the rest. The flush waits for a real sentence end ("Dr." is not one), because an earlier flush makes Fish say half a sentence as if it were finished. When the next sentence opens with a pause cue (`[long pause]`), the flush moves to the end of that sentence: on `drama-3` a pause right after a flush is barely heard (a 0.9 s gap fell to 0.3 s, 2026-12-12).
- **The TTS socket stays open between turns.** Fish keeps a socket open after a reply finishes, and its next reply starts sooner: Fish does some setup on the first reply of each socket, not when it connects. Measured on `drama-3` (2026-12-03, eight runs), with the text sent 700 ms after the turn began, as from an LLM: first audio a median 1204 ms after the text on a new socket, 890 ms on a kept one. With the text ready at once, a new socket took 1309 ms including the 300 ms connect, a kept one 735 ms. A socket left idle for 45 s was still fast and still open. Sending an empty session to warm a socket does not help. Opening one early saves only the connect: on `s3-pro` at `low` with the text ready at once (2026-12-03, five runs each), first audio came a median 473 ms after the turn began on a new socket, 188 ms on one opened 1.5 s earlier, and 129 ms on a kept one. So the app opens a socket in the background before each turn when none is kept. When the reply streams, the connect already hides behind the model's first token, and the early socket gains little. A barge-in or an error closes the socket, so the reply after one pays Fish's setup again, and a kept socket Fish closed meanwhile is replaced before any audio, with the text sent again.
- **Playback runs on its own thread.** Writing audio to the speaker blocks for as long as the chunk plays. It runs on a worker thread, so the TTS loop keeps sending text to Fish and receiving audio during playback. Before this change, each chunk arrived only 20 to 40 ms before the previous one ran out, which could be heard as a click at sentence ends.
- **One chunk of read-ahead.** The audio reader stays one chunk ahead of the speaker and no further, so a long reply does not pile up in memory, and a barge-in stops quickly.
- **Nothing polls.** Tokens reach the TTS thread through a wake-up rather than a 5 ms check. <kbd>Ctrl</kbd>+<kbd>C</kbd> and barge-in wake the TTS loop at once rather than on a 250 ms timer.

### Listening

- **One mic for the whole session.** The mic opens once. A reader thread cleans each frame and keeps the last 30 s, so the listen after a barge-in reads on from the frame after the clip that tripped it and loses no words.
- **Mic cleanup.** WebRTC's audio processor runs on every frame: a high-pass filter, automatic gain (`FISH_VOICE_AGC`) and noise suppression (`FISH_VOICE_NOISE_SUPPRESSION`, 18 dB), so a quiet voice reaches the detectors and speech recognition at a steady level.
- **Echo cancellation.** While the bot talks, the same processor adds AEC3, which removes the bot's own voice from the mic. The barge-in gate can then listen 0.3 s into a reply instead of 0.9 s.
- **Barge-in resume.** If a noise interrupts a reply and Fish hears no words in it (a cough, a tap, a lone "mm-hmm"), the reply picks up where it was cut, with the mood cue that was active.
- **Short answers count.** A lone "yeah", "yep" or "uh-huh" on its own turn is an answer and gets a reply. Said over the bot, it means "go on" and is ignored. A hesitation ("um", "hmm") is always ignored.

### Network

- **Warm connections.** The ASR and LLM clients keep idle connections open for 120 s, so a new turn skips the TLS handshake. The httpx default of 5 s is shorter than the gap between turns, so every turn used to reconnect. On a live run this cut ASR from about 0.3–0.7 s to about 0.2 s, and the LLM's first token from about 1.0 s to about 0.5 s. The LLM backend also opens its connection when the session starts, and sends a `HEAD` to the models URL after 45 s without a request, so a turn after a long pause does not reconnect.
- **HTTP/2 to the LLM.** Over HTTP/1.1 a cancelled reply (an early reply you talked over, with `FISH_VOICE_EAGER_EOT_THRESHOLD`) closes its connection, and the next request reconnects. Over HTTP/2 only that stream ends. Against nano-gpt (2026-12-03, five runs each), the first token came a median 520 ms after the request over HTTP/2 and 800 ms over HTTP/1.1, warm or cold; 610 against 790 ms right after a cancelled reply, and 450 against 750 ms after 150 s idle. A plain `http://` server, such as a local Ollama, stays on HTTP/1.1.
- **Latency routing.** On OpenRouter, every request sends `provider.sort: "latency"`, so a model served by several providers goes to the one with the fastest first token.
- **Retries only where they help.** A rate-limited (429) LLM request is retried once, after the provider's `Retry-After` (up to 15 s) or about 1 s, but not when the account's quota is exhausted. Fish retries 429 and 5xx errors, and an error event only when it is about concurrency, and only before the first audio byte, so a retry never replays words you already heard.

### Text processing

All text helpers run in linear time on hostile input. Two were quadratic and are fixed:

- **Unclosed quotes.** Extracting dialogue from 20,000 characters of unclosed quotes took 9.8 s. It now takes about 0.1 s.
- **Held spans.** While streaming, a long `<think>` block or an unclosed `(` re-ran every hold check over the whole buffer on every token. 8,000 held characters took 1.4 to 2.1 s; they now take 12 to 146 ms.

In normal use, scrubbing costs about 50 µs per token. Per-frame mic work stays well under 1 ms per 30 ms frame: on the owner's machine the mic cleanup takes about 0.34 ms, the `webrtc` detector a few µs and `silero` under 0.1 ms. CPU is not a bottleneck.

## Settings and their trade-offs

### Fish text-to-speech

| Setting | Default | Faster | Trade-off |
| --- | --- | --- | --- |
| `FISH_TTS_MODEL` | `s3-pro` | | Already the fastest at the same price. On the voice app's socket the first audio came in about 0.9 s against 1.7 s for `s2.1-pro` at `normal`, and 0.52 s against 0.63 s at `balanced` (nine runs each, 2026-12-02). On a kept socket at `normal`, Fish took a median 0.30 s from the first text to the first audio, 0.55 s on the socket's first reply (six replies, 2026-12-03) |
| `FISH_LATENCY` | `normal` in the proxy, `balanced` in the voice app | `balanced`, or `low` on `s3-pro` | On `s3-pro`, `normal` sends no audio until the whole first chunk of text is audio: Fish measured 3 to 5 s for a first chunk of 400 to 600 characters. Fish quotes about 300 ms against about 500 ms to the first audio; in practice it was 400 ms against 650 to 800 ms. The voice can sound a little less polished |
| `FISH_CHUNK_LENGTH` | `200` | `100`–`150` | Smaller chunks start sooner. Fish allows 100 to 300 on the cloud. Prosody across long sentences can suffer. No effect on `s3-pro`, which chunks by itself |
| `FISH_MIN_CHUNK_LENGTH` | `50` | lower | Allowed range 0 to 100 |
| `FISH_SAMPLE_RATE` | `44100` | `24000` | About 45% less audio over the wire. Fish documents no difference in time to first audio |

> [!NOTE]
> `FISH_LATENCY=low` is a real, faster mode on `s3-pro` only. On the voice path, 2026-12-02, nine replies each: `s3-pro` first audio median 475 ms at `low` against 540 ms at `balanced`; `s2.1-pro` 618 against 613 ms, no change. Fish says `low` is not available on `s3-pro-free`, so both apps send it `balanced` instead; it is accepted there, and three tries each gave about 850–920 ms at `low` against 930–1010 ms at `balanced`.

### Fish speech-to-text

| Setting | Default | Faster | Trade-off |
| --- | --- | --- | --- |
| `FISH_ASR_LANGUAGE` | detected | `en` (or yours) | On `transcribe-1-pro` it changed nothing you hear: Fish detects the language either way, and the hint is only reported when detection fails. A short "Uh, …" can still be labelled Finnish or Tagalog while the text comes back right |

Fish's speech-to-text has no streaming mode; each clip is sent once after you stop talking.

### Fish cost and limits

As Fish documents them in October 2026; check Fish's pricing page for today's numbers.

- **Text to speech:** $15 per million UTF-8 bytes, so a 1,200-character reply costs about 2 cents. Cue tags count as text, and a CJK character is 3 bytes. `s3-pro` costs the same, and `FISH_TTS_MODEL=s3-pro-free` is that model at no cost for testing, under fair use and with no latency guarantee. Fish says `s3-pro-free` replaces `s2.1-pro-free`. `drama-3` costs $50 per million bytes, or $10 through December 14, 2026.
- **Speech to text:** $0.06 per audio hour on `transcribe-2-pro` through December 31, 2026, then $0.16, and $0.36 on `transcribe-1-pro`. The whole clip is billed, silence included, rounded up to the second. With `FISH_VOICE_STT=fish-realtime` Fish bills each connection by the second, silence included: $0.12 per hour through December 31, 2026, then $0.26. One connection stays open across turns, under half a cent a minute, and closes after `FISH_VOICE_STT_IDLE` seconds (120) without a turn. With `FISH_VOICE_BARGE_JUDGE=fish` it is also open through every reply.
- **Concurrency:** set by the plan: 5 requests on pay as you go, 10 on Starter, 15 on Growth and 50 on Scale. Topping up credit does not raise it. Text to speech and speech to text each have the full limit to themselves, shared by every key on the account. A text-to-speech socket holds a slot only while it speaks a reply; a realtime speech-to-text connection holds one the whole time it is open, silence included. A 429 at the limit carries no `Retry-After` header. One chat is nowhere near it; several sessions or a busy proxy could be.

### Turn-taking

| Setting | Default | Faster | Trade-off |
| --- | --- | --- | --- |
| `FISH_VOICE_SILENCE_FRAMES` | `40` (1.2 s) | `25` (0.75 s) | The single biggest fixed cost per turn. Production voice agents use 0.4 to 0.5 s, but they pair it with a turn-detection model. With silence alone, a pause mid-sentence longer than this ends your turn. `30` (0.9 s) is a middle ground |
| `FISH_VOICE_TURN_CHECK` | off | `1` | Ends the first clip after `FISH_VOICE_TURN_SILENCE_FRAMES` (12, about 0.36 s) instead of 1.2 s, and the words decide whether you were done. A turn that ends on a full stop or a question mark is answered about 0.8 s sooner. One that stops on "and", a comma or the like waits for a continuation, at most as long in all as the ordinary silence, and the mic stays open meanwhile so nothing you say is lost. Fish ASR only, English words. The check runs one extra listen per turn while the clip is transcribed, and no extra requests unless you do continue |
| `FISH_VOICE_COOLDOWN` | `0.3` | | How long the mic stays shut after a reply. Anything said in this gap is lost, so a quick "yes" can vanish. Too short, and echo from loud speakers in an echoey room can open a junk turn: raise it to `0.5` or `0.8` then |
| `FISH_VOICE_MIN_VOICED_FRAMES` | `12` (360 ms) | `7` (210 ms) | A one-word answer is about 200 to 250 ms of voice. Lower lets "yes" and "no" through, but some coughs and desk taps reach speech-to-text too, where they usually come back empty |
| `FISH_VOICE_SPEECH_FRAMES` | `4` (120 ms) | | How long a sound must last before it starts a turn |
| `FISH_VOICE_STT` | `fish-realtime` | | Streams your speech to Fish's `transcribe-stream-2` while you talk, on the Fish key, which ends the turn by the model's own judgment instead of a fixed silence. Needs the `fish-realtime` extra. The turn ended 0.8 to 1.1 s after a finished sentence and about 2.2 s after one that trailed off (ten runs, 2026-12-02), against 1.3 to 1.4 s for a finished sentence on `transcribe-stream-1`. Speech at a very low level was judged not to be the user's and dropped, so keep `FISH_VOICE_AGC` on. The connection stays open between turns, so only the first turn after a start, an idle close (`FISH_VOICE_STT_IDLE`) or a chat edit pays for connecting |
| `FISH_VOICE_EAGER_EOT_THRESHOLD` | `0.5` | | Starts the reply on Fish's early guess, held back until it is confirmed. Faster, and costs 50 to 70 percent more model calls. `0` turns it off |
| `FISH_VOICE_EAGER_TTS` | on | | With the early guess on, Fish speaks the early reply as well, held until the turn is confirmed. Takes Fish's time to first audio (about 0.3 s) off every turn the guess got right, and bills the characters of the ones it got wrong. `0` turns it off |
| `FISH_VOICE_EAGER_PLAY` | off | `1` | An experiment. With `FISH_VOICE_EAGER_TTS`, the early reply plays at once instead of being held, which can cut up to the 0.4 to 0.5 s between the guess and the confirmation, but only when the reply's first audio is ready before Fish confirms. In two live sessions it never was, so it saved nothing. When you carry on, or the confirmed words differ from the guess, it is cut mid-word, so you hear the start of a reply to words you had not finished |

### Barge-in

| Setting | Default | Notes |
| --- | --- | --- |
| `FISH_VOICE_BARGE_FRAMES` | `10` (300 ms) | Loud voiced frames needed to interrupt. They need not be in a row: the count falls by one after every 3 frames that miss. If coughs or chair noises cut replies off, raise this before raising the volume floor. Below 8, speaker echo can interrupt the bot |
| `FISH_VOICE_BARGE_RMS` | `220` | The loudness floor. It follows the room and never drops below this. With automatic gain on, typing can pass it; see [issue #58](https://github.com/kzndotsh/fish-audio-suite/issues/58) and [TROUBLESHOOTING](TROUBLESHOOTING.md#coughs-chairs-sniffs-or-keyboard-noise-interrupt-the-bot) |
| `FISH_VOICE_VAD_ENGINE` | `webrtc` | `silero` tells speech from clicks and noise better, for under 0.1 ms a frame. Listening and barge-in both use it |
| `FISH_VOICE_AEC` | on | Leave it on. Barge-in waits out the speaker's bleed before it listens: `FISH_VOICE_AEC_BLEED_DELAY` (0.3 s) with echo cancellation, `FISH_VOICE_BLEED_DELAY` (0.9 s) without |
| `FISH_VOICE_BARGE_JUDGE` | `local` | `fish` (with `FISH_VOICE_STT=fish-realtime`) lets Fish tell an "mm-hmm" from an interruption, so an acknowledgement no longer stops and restarts the reply. The cost is time: a real interruption stops the reply when Fish says so, usually 0.3 to 0.8 s after the gate trips; meanwhile the reply plays on, turned down if `FISH_VOICE_BARGE_DUCK_DB` is set |
| `FISH_VOICE_BARGE_JUDGE_WAIT` | `1.0` | With the Fish judge, the longest the gate waits for Fish after it trips; with no word by then the reply goes on. An interruption stops when Fish calls it your turn, so this does not make one faster; lower, a wordless sound ends its wait sooner and the gate watches again |
| `FISH_VOICE_BARGE_DUCK_DB` | `0` (off) | How far the reply drops while Fish decides, on the sound card sink only; 6-12 dB is a gentle dip. It fades down over 0.15 s and back up over 0.3 s, so an "mm-hmm" does not snap it back. It does not stop the reply sooner, but you hear that you were noticed as soon as the audio already in the playback buffer has played (tens of milliseconds, more with `FISH_VOICE_OUTPUT_LATENCY=high`). At `0`, or on another sink, it keeps full volume |

### LLM

| Setting | Default | Notes |
| --- | --- | --- |
| `FISH_LLM_PROVIDER_SORT` | `latency` | `throughput` or `price` instead, or `off` for OpenRouter's own price-weighted routing. It matters only for a model served by more than one provider |
| `FISH_LLM_NITRO` | off | Adds `:nitro` (OpenRouter's fast-provider tier) |
| `FISH_LLM_SERVICE_TIER` | unset | `priority` for steadier speed at a higher price. `ultrafast` (select OpenAI models) is several times the standard price, and its gain is in generation speed more than the first token. `:nitro` never routes to it |
| `FISH_LLM_REASONING_EFFORT` | unset | For a thinking model, `none` or `low` avoids seconds of hidden thinking before the first word |
| `FISH_LLM_MAX_TOKENS` | `1200` | Lower keeps replies short, so turns end sooner |
| `FISH_VOICE_HISTORY_TURNS` | `20` | Fewer turns mean a shorter prompt, which helps the first token slightly. The history is trimmed a quarter at a time, so a provider that caches prompts (OpenAI, DeepSeek, Grok and Gemini 2.5 do it automatically on OpenRouter) can reuse the start of it. OpenAI caches only prompts of 1024 tokens or more |

## Choosing an LLM

The model and its provider decide most of the time between your words and the bot's. Two numbers matter:

- **Time to first token**, including its worst case. A model with a 0.7 s median but a 2 s 90th percentile feels slow every few turns.
- **Provider count.** With several providers, latency routing can pick the fastest. A model with one provider gets whatever that provider's shared pool gives that minute.

OpenRouter publishes live stats per provider. To see them for a model, using your key:

```bash
curl -s -H "Authorization: Bearer $OPENROUTER_API_KEY" \
  https://openrouter.ai/api/v1/models/sao10k/l3.1-euryale-70b/endpoints \
  | jq '.data.endpoints[] | {provider_name, latency_last_30m, throughput_last_30m}'
```

A snapshot of roleplay-capable models (October 2026, last 30 minutes, fastest provider):

> [!NOTE]
> These numbers move from hour to hour. Run the `curl` above before you pick.

| Model | Providers | First token p50 / p90 | Notes |
| --- | --- | --- | --- |
| `sao10k/l3.1-euryale-70b` | 2 | 220 / 951 ms | Roleplay-tuned 70B. Measured live at 0.3 to 0.7 s |
| `mistralai/mistral-nemo` | 6 | 323 / 429 ms | Very steady, almost free |
| `mistralai/mistral-small-3.2-24b-instruct` | 4 | 290 / 424 ms | The base model Cydonia is tuned from |
| `sao10k/l3-lunaris-8b` | 3 | 140 / 295 ms | Fastest, but small |
| `thedrummer/cydonia-24b-v4.1` | 1 | 691 / 2049 ms | Single provider; measured live anywhere from 0.4 to 2.6 s |

With `--debug`, the `llm stream_end` line shows which provider served each reply (`provider=DeepInfra`).

### Local models (Ollama)

A local model removes network variance. Once loaded, a 9B model reaches its first word in under 0.2 s on a good GPU. Tips:

- **The first request loads the model**, which can take 15 to 20 s. Set `OLLAMA_KEEP_ALIVE=-1` (or a long time such as `24h`) on the Ollama server so it stays in memory between sessions.
- **Turn thinking off** on thinking models, which otherwise think silently before every reply: `FISH_LLM_REASONING_EFFORT=none`.
- **Check the chat template.** Some community GGUF builds ship an empty one, and the model then answers nonsense or nothing.

```bash
FISH_LLM_PROVIDER=custom
FISH_LLM_BASE=http://127.0.0.1:11434/v1
FISH_LLM_API_KEY=ollama
FISH_LLM_MODEL=<your model>
FISH_LLM_REASONING_EFFORT=none
```

## Reading the debug log

Run `./packages/voice/dev.sh --debug` (or `--trace` for more). Each turn ends with a summary:

```
turn summary since you stopped 1.54s · first audio 1.18s · asr 0.15s · ttft 0.46s · tts first audio 1.01s · total 8.82s
```

- **since you stopped:** the turn gap, from your last word until the first sound is heard. It adds the silence the listener waited out, `first audio`, and the speaker's device buffer. With a streaming recogniser (`FISH_VOICE_STT=fish-realtime`) there is no separate silence: the recogniser's own wait is inside `first audio`, which then starts at your last voiced audio. Compare this number between settings and between the two recognisers.
- **first audio:** until the first audio goes to the speaker, not counting the device buffer. With the batch recogniser it starts when the end-of-speech silence has been waited out, so that silence is not in it. With a streaming recogniser it starts at your last voiced audio, so the recogniser's own wait is in it.
- **asr:** Fish speech-to-text.
- **ttft:** time to first token, from the model request to its first token.
- **tts first audio:** from the start of the TTS turn (which opens the Fish socket unless one is kept from the last turn) to the first audio, so it includes waiting for the LLM. Fish's own delay is the gap between `tts_first_text` and `tts_first_audio` on the `turn timing` line (in `--trace`).
- **total:** until the reply finished playing.

The `turn timing` line (`--trace`) also has:

- **since_stop:** the turn gap above, in milliseconds.
- **first_chunk:** the characters of text Fish had been sent when its first audio arrived: what it had to speak before it could start. A long first chunk is a slow first audio.
- **speculation_lead:** with `FISH_VOICE_EAGER_EOT_THRESHOLD` set, how long before the confirmed transcript the reply that was used had started. Missing when the reply was asked for the usual way.

When the session ends, one line sums up all its turns: the middle value (p50) and the slow one in ten (p90) of each wait. With `--debug` it is the `session summary` log line instead.

```
session 12 turns · since you stopped p50 1.42s p90 2.31s · first audio p50 1.05s p90 1.70s · ttft p50 0.48s p90 0.95s · total p50 6.10s p90 9.80s
```

Compare these between runs when changing a setting. One turn's numbers swing too much to judge from.

Lines worth watching:

| Line | Meaning |
| --- | --- |
| `tts.underrun reason=... after N kB played (chunk_wait X ms, in_python Y ms, write Z ms)` | The speaker ran dry between chunks, heard as a click or gap. A large `chunk_wait` means the audio arrived late (Fish was slow to deliver it). A large `in_python` means the playback thread itself was stalled before the write. A `write` far above the length of a slice (about 30 ms) means the call itself waited, usually to get Python's lock back from a busy thread. Should not happen with current code |
| `barge hit 3/10 ...` then `barge decay` (`--trace`) | Something loud nearly interrupted the bot. Frequent near-misses with no one talking mean echo is leaking |
| `stt end trigger=model` | The recogniser ended the turn itself. `trigger=manual` means the silence limit ended it. `tone=` lists the sounds Fish marked in the turn (`laughs,sighs`), with `FISH_VOICE_HEAR_TONE`; `-` is none |
| `stt empty ...` / `stt gave_up ...` / `stt noise ...` | A streamed turn with no words in it, dropped on purpose. The text says how much audio was sent, if any. `stt wait ... heard speech start` before it means the recogniser was given a second 1.2 s for its words |
| `stt hold ...` | Fish ended the turn on words that trail off (`open_punctuation` such as "I mean...", or `dangling_word` such as "and" or "um"), so the turn stays open for up to `FISH_VOICE_STT_HOLD_MS` (1200 ms by default) for the rest. `stt hold the speaker went on` joins what came next; `stt hold nothing more came` sends the words as they were |
| `stt session opened, told N line(s)` / `stt context told Fish N new line(s)` | With `fish-realtime`: a new connection, told the conversation, or the open one reused and told only the new lines. An `opened` line on every turn means the connection is not being kept: see `stt session closed` for why |
| `stt session closed: <reason>` | Why the kept connection closed: `no turn for 120 s` (idle), `the turn ended before Fish committed it`, `the conversation changed under it`, `Fish has a turn open that no one is reading` (after an interruption) or `it is near Fish's three-hour session limit` |
| `stt unread Fish committed N words with no turn open` then `listen unread took N words ...` | With `fish-realtime`: Fish finished a turn while none was open, such as words said over the reply that never tripped barge-in. The next listen answers them at once. In `--trace`, `stt recv <type> {...} words=N` lines show each of Fish's messages without its words, so a stretch with no words shows whether Fish sent nothing |
| `barge judge waiting ...` then `barge go_on ...` or `barge judged turn` | With `FISH_VOICE_BARGE_JUDGE=fish`: the gate tripped and asked Fish, which heard an acknowledgement (the reply went on) or an interruption. `barge go_on Fish heard no word in time` means Fish said nothing by `FISH_VOICE_BARGE_JUDGE_WAIT` (a sound with no words, such as typing), so the reply went on |
| `barge duck the reply plays quieter ...` / `... at full volume again` | The reply was turned down by `FISH_VOICE_BARGE_DUCK_DB` while Fish decided, then back up when Fish let it go on, or when the watch ended while Fish was still deciding (you muted the mic, or barge-in failed), so the rest plays at full volume. A reply Fish stops stays down and logs no restore |
| `shadow.judge pause=... judge=X p_done=... judge_ms=...` then `shadow.pause ... done=True` | With `FISH_VOICE_SHADOW_JUDGES`: what each judge said at a pause, and whether that pause was really the end. Only logged; turns still end as before. `scripts/shadow_report.py` scores the judges. With the `prosody` judge, a `shadow.prosody pause=... loud_z=... fade_db_s=... pitch_z=... move_st_s=... cues=2/4` line gives the voice cues it measured |
| `llm speculate hit` / `miss` / `dropped` | With the early reply on: the reply written ahead of time was used, replaced because the words changed, or thrown away |
| `listen reject too_little_voice` | A sound too short to be a turn. If real words show up here, lower `FISH_VOICE_MIN_VOICED_FRAMES` |
| `listen speech_start` right after `listen waiting for you`, with no one talking | Echo after the reply. Raise `FISH_VOICE_COOLDOWN` |
| `turn.dropped backchannel` / `hallucination` | A clip was dropped after transcription, on purpose |
| `tts.socket opened` / `reused` / `the reused one had closed, opening another` | Whether the turn used the Fish socket kept from the last one. `opened` means none was kept or the kept one was already closed; on every turn it means sockets are not being kept (a barge-in or error closes one). The last line is a kept socket Fish closed after the turn took it, replaced before any audio |
| `llm stream_end ... provider=X` | Which provider served the reply |
| `listen cooldown frames=... speech_like=N start_needs=M` | What the mic heard during the cooldown after a reply. `speech_like` counts frames loud and voiced enough to start a turn. If it stays well under `start_needs` on every reply, the bot's echo never comes close, and a shorter `FISH_VOICE_COOLDOWN` is safe on this setup |
| `llm stream_end ... cached=N` | How many prompt tokens the provider read from its cache. 0 on every turn means the cache is not being used |
| `llm stream_end ... tier=X` | Which service tier served it, when the response says. `ultrafast` that falls back shows `priority` |
| `aec on 16k echo=True wet=0.85 agc=True noise_db=18` | The mic cleanup loaded, with the stages in use. `aec skip ...` or `aec fail ...` instead means the mic goes to the detectors raw |

## Proxy

The OpenAI-compatible proxy is already tuned for its job:

- **Streamed audio passes through as it arrives.** Speech responses are no longer held back until 4 KB has built up. With small upstream chunks, the time to the first byte fell from 354 ms to 2 ms.
- **One shared, warm connection pool** to Fish: 100 connections, all kept alive for 30 s.
- **uvloop and httptools** are used automatically (installed with `uvicorn[standard]`).
- **The body-limit middleware is pure ASGI**, so it adds almost nothing per request and never buffers a streaming response.
- **Hostile input is bounded.** Request text is capped (`FISH_PROXY_MAX_INPUT_CHARS`), bodies are capped (`FISH_PROXY_MAX_BODY_BYTES`), quote extraction is linear, and deeply nested JSON is a 400, not a crash.

Settings worth knowing:

| Setting | Default | When to change it |
| --- | --- | --- |
| `FISH_LATENCY` | `normal` | `balanced` for apps that play speech live |
| `FISH_TTS_FORMAT` | `mp3` | `pcm` or `opus` for low-latency players |
| `FISH_PROXY_KEEP_ALIVE` | `5` s | Behind nginx or a cloud load balancer that keeps idle connections for 60 s, set `65`. A shorter backend keep-alive causes occasional 502 errors |
| `FISH_PROXY_LIMIT_CONCURRENCY` | unset | Set (for example `100`) to reject overload with a quick 503 instead of queueing |
| `FISH_PROXY_WORKERS` | `1` | One worker handles a lot: a speech request costs about 0.5 ms of CPU. Add workers only for many concurrent hour-long transcriptions |
| `FISH_PROXY_ASR_TIMEOUT` | `900` s | Long recordings on the pro models take minutes |

Transcribing an hour-long file spends about 0.2 s of CPU building the captions, which briefly delays other requests on the same worker.

## Known limits

These are known and left alone for now:

- **A real interruption reopens the Fish realtime connection.** Fish is left with the interrupting turn open, so the next turn opens a new connection and sends the barge-in clip again rather than reading on from that turn.
- **Speech in the cooldown is not used.** The mic stays open for the session, and the listen after a barge-in reads on from the frame after the clip that tripped it, so nothing is lost there. Words said during `FISH_VOICE_COOLDOWN` still are, because the cooldown keeps the bot's echo from starting a turn.
- **Silence-only turn-taking on the Fish ASR path.** Fish realtime decides turns itself (see above). The Fish ASR path still waits out a fixed silence; a turn-detection model (Pipecat's Smart Turn runs in under 100 ms on CPU) would allow a 0.3 to 0.5 s wait there without cutting off mid-sentence pauses.
- **Trailing silence goes to speech-to-text.** Each clip ends with the full end-of-speech silence (a third of a short clip). Trimming it to about 0.25 s would cut the upload and reduce invented words. The gain is mostly accuracy, and about 20 to 50 ms of time.
- **Very long held spans while streaming.** An unclosed `(`, code fence or URL in a 30,000-character reply still costs about 1.5 s in total, spread across the stream. Real replies stay well under that.
