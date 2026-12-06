# Glossary

Terms used across the fish-audio-suite docs and code. Where a term names a part of the voice package, the module is given as `subpackage.module` under `fish_audio_suite_voice`, the same path as on disk.

| Term | Meaning |
| --- | --- |
| **AEC / AEC3** | Acoustic echo cancellation. WebRTC's AEC3 removes the bot's own voice from the microphone signal, using what was sent to the speakers as the reference ("far end"). In `capture.aec` |
| **AGC** | Automatic gain control. Part of the mic cleanup: it raises a quiet voice to a steady level (`FISH_VOICE_AGC`, on by default) |
| **ASR** | Automatic speech recognition: Fish's speech-to-text, which hears one finished clip. `FISH_VOICE_STT=fish-realtime` streams to Fish's realtime speech to text instead. The `asr` subpackage holds both paths |
| **Backchannel** | A listener noise such as "mm-hmm" or "yeah". Over a reply it means "go on" and is ignored; on its own turn "yeah" is an answer. With `FISH_VOICE_BARGE_JUDGE=fish`, Fish spots one over a reply (`user_backchannel`) before the reply is stopped |
| **Barge-in** | Talking over the bot. Enough loud voiced frames in a row stop the reply's voice and start a new listen. Only the voice stops: the model keeps writing the reply for up to 20 s more, and it is kept whole. The gate is `BargeGate`, in `capture.barge_in` |
| **Barge-in judge** | With `FISH_VOICE_BARGE_JUDGE=fish`, Fish's realtime recogniser hearing the mic while a reply plays (`BargeJudge`). When the gate trips it decides: an acknowledgement lets the reply go on, the user taking the turn stops it |
| **Barge floor** | The loudness a frame must pass to count toward a barge-in: the quiet percentile of recent mic frames, never below `FISH_VOICE_BARGE_RMS` (`AdaptiveFloor`, in `capture.energy_floor`) |
| **Bleed delay** | Time after playback starts before barge-in listens, so the speaker's own sound is not taken for a user: 0.3 s with AEC loaded (`FISH_VOICE_AEC_BLEED_DELAY`), 0.9 s without (`FISH_VOICE_BLEED_DELAY`) |
| **Call character** | Light processing that makes a reply sound like a person on a VoIP call rather than a studio: no rumble under 80 Hz, a small room's early reflections and gentle leveling, never a telephone band (`FISH_VOICE_CALL_CHARACTER`, light on the speaker by default). In `tts.call_character` |
| **Carry-over** | What a barge-in leaves for the next turn (`CarryOver`): the clip that tripped it, which the next listen starts from instead of waiting out the cooldown, and the unheard rest of the cut reply, spoken again if the interrupt turns out to be noise |
| **Chunk length** | Fish's `chunk_length`: how much text Fish gathers before it starts synthesizing. Smaller starts sooner. The cloud allows 100 to 300 |
| **Cooldown** | Seconds after a reply ends before a new turn can start (`FISH_VOICE_COOLDOWN`). The mic stays open, and the `listen.cooldown` debug line reports what it heard |
| **CORS** | Cross-origin resource sharing. A browser blocks a page from calling another server unless that server sends the right headers. The proxy sends none, so browser apps need a reverse proxy that adds them |
| **Cue** | A bracketed stage direction for Fish TTS, such as `[happy]` or `[laughing]`. Never spoken as words |
| **Drop reason** | Why speech that was heard is not answered, one closed set across every ASR path: `backchannel` (a "mm-hm" over the reply), `filler` (only "um" on a turn of its own), `hallucination` (words recognition made up from noise), `repeat` (a stale copy of the last line), `nonuser` (the streaming recogniser judged it was not your turn) and `not_done` (reserved for a turn judge holding the turn open; nothing reports it yet). Each reported drop logs `turn.dropped` with `--debug` and emits a `Dropped` event. In `session.events` |
| **Duplex** | The two-way loop in `fish-voice`: listen and speak, with interruption. The loop is `session.duplex` |
| **Eager end of turn** | The streaming recogniser's early guess that you have probably finished, sent a little before it is sure (`FISH_VOICE_EAGER_EOT_THRESHOLD`). The model's reply starts being written then, held back until it confirms the same words |
| **Early flush** | A `FlushEvent` sent after the first sentence of a streamed reply, so Fish starts speaking before the model finishes |
| **End-of-speech silence** | How long the mic must hear quiet before your turn ends (`FISH_VOICE_SILENCE_FRAMES`, 30 ms per frame) |
| **Turn judge** | What decides a turn is over on the Fish path (`FISH_VOICE_TURN_JUDGE`): `silence`, `words` (the end-of-turn check) or `audio` (Smart Turn). In `config.tune.TurnTune` and `asr.pipeline` |
| **Smart Turn** | Pipecat's small local model (v3.2, BSD-2-Clause, about 8 MB) that hears from the voice alone whether a speaker has finished. The `audio` turn judge. In `asr.smart_turn` |
| **End-of-turn check** | The Fish-path `words` turn judge (`FISH_VOICE_TURN_JUDGE=words`, or `FISH_VOICE_TURN_CHECK=1`) that ends the first clip on a short silence and reads the words to decide whether the turn is over. If it stops on "and", "because" or a comma, the mic keeps listening and the next clip is joined on. In `asr.turn_check` |
| **End of turn (streaming)** | The streaming recogniser's own decision that you have finished speaking. If it has not decided by the silence limit, the app asks it to (`trigger=manual`) |
| **Far end** | The audio sent to the speakers. Echo cancellation subtracts it from what the mic hears |
| **First chunk** | The text Fish had been sent when its first audio arrived, counted in characters (`first_chunk` on the `turn timing` line). Fish speaks it before any sound comes back, so a long first chunk is a slow first audio |
| **Flush** | Tells Fish to synthesize the text it holds. Fish waits for a flush (or a full chunk) before speaking |
| **Held span** | Streamed text kept back because it is unfinished: an open `**`, `<think>`, `(` or URL that a scrub rule would remove once closed |
| **Import contracts** | The rules in `pyproject.toml` (`[tool.importlinter]`) for which package and module may import which: the proxy and voice never import each other, kit imports neither, kit's and voice's modules import only their own layer and the layers below it (`kit-layers`, `voice-direction`), and the proxy's settings never import its HTTP layer (`proxy-settings-are-plain`). `just layers` checks them |
| **Interim words** | The words the streaming recogniser has so far in a turn. The TUI shows them as you speak |
| **Kit** | `fish-audio-suite-kit`, the shared library |
| **Latency mode** | Fish's `latency` setting: `normal` (the most stable and best-sounding output, with slightly higher latency), `balanced` (about 300 ms to first audio, Fish's API default and the one recommended for conversation) or `low` (the fastest). `s3-pro-free` does not offer `low`, so `latency_for` in kit sends `balanced` there |
| **Lead cue** | A cue at the start of a reply or sentence that sets its mood |
| **Loudness normalisation** | Bringing each reply to a steady level (`FISH_VOICE_NORMALIZE_LOUDNESS`), measured on the speech as it streams and applied before the speaker and the echo canceller, with a soft limiter so a boost never clips |
| **Mic cleanup** | WebRTC's audio processor run on every mic frame before voice detection and speech recognition: a high-pass filter, automatic gain, noise suppression, and AEC3 while the speaker plays. Needs the `aec` extra, which `cli` includes |
| **Noise suppression** | Part of the mic cleanup: it removes steady background noise such as a fan (`FISH_VOICE_NOISE_SUPPRESSION`, in dB: 0 for off, 6, 12, 18 or 21; default 18). It does little against key clicks |
| **OpenAI-compatible** | A server that accepts OpenAI's request formats, such as `/v1/chat/completions` or `/v1/audio/speech`, so OpenAI clients can talk to it by changing the base URL |
| **p50 / p90** | The median, and the value 90% of requests stay under. For an LLM's first token, p90 is the slow turn you notice |
| **Provider sort** | OpenRouter's `provider.sort`: which of a model's providers to prefer. The voice app sends `latency` by default |
| **Reference id / voice id** | The id of a Fish voice model. Fish calls it `reference_id`; OpenAI clients send it as `voice`; the voice app reads `FISH_VOICE_ID` |
| **Reply mark** | When the reply's own voice last reached the speaker, marked by the sink for each reply slice it plays (`ReplyMark`, in `tts.reply_mark`). Barge-in reads it to know the bot is talking, and raises its loudness need while it does with AEC off. It ignores anything else on the speaker, such as a sound that plays all the time |
| **Room tone** | A quiet bed of room sound under the whole call, so pauses never drop to digital silence (`FISH_VOICE_ROOM_TONE`, off by default). In `tts.room_tone` |
| **Session connection (Fish realtime)** | The one connection to Fish's realtime speech to text that a session keeps across turns (`FishRealtimeSession`), told the conversation so far. It closes after `FISH_VOICE_STT_IDLE` without a turn, and after a turn Fish did not commit |
| **Session mic** | The one mic stream (`SessionMic`) that stays open for the whole session. A reader thread cleans every frame and keeps the last 30 s, so a listen that starts late, such as the one after a barge-in, misses no words. Mute releases it. In `capture.mic` |
| **Sink** | Where audio goes: `SounddeviceSink` (speakers), `FileSink`, `StdoutSink`, `MpvSink` |
| **Soft limiter** | Bends peaks above a knee toward a ceiling below full scale instead of cutting them flat, so a boosted reply does not clip |
| **Speaker line** | The speaker output kept open for the whole session when room tone is on. A PortAudio callback mixes the bed with reply audio from a short queue (`SpeakerLine`, in `tts.speaker_line`). Without room tone each reply opens its own output |
| **Speculative reply** | A reply written ahead of time for a turn the streaming recogniser thinks is probably over. Invisible and silent until it confirms the same words; otherwise thrown away. In `llm.speculate` |
| **Speculation lead** | How long before the confirmed transcript a speculative reply that was used had started: its head start. It is not the latency saved, which also depends on when its first token was ready. `speculation_lead` on the `turn timing` line |
| **Spoken so far** | The part of a reply that was actually heard, estimated from bytes played. Only this goes into history when a reply fails partway or quit cuts it off; a barge-in keeps the whole reply. Estimated in `tts.played_text` |
| **SSE** | Server-Sent Events: the streaming format OpenAI-compatible chat servers use to send tokens as they are generated |
| **Tone hint** | A short note, in round brackets and for one request only, telling the model how the user sounded (`laughter`, `tired`), from the marks Fish ASR puts in its text (`FISH_VOICE_HEAR_TONE`, experimental). Never saved, never spoken |
| **TTFA / TTFT** | Time to first audio from Fish; time to first token from the LLM (`ttft` in the turn summary) |
| **TTS loop** | The one asyncio event loop, on its own `fish-tts` thread, that every Fish TTS turn runs on, so the socket a turn leaves open is usable by the next (`run_on_tts_loop`) |
| **Turn** | One user line and the bot's reply |
| **Turn gap** | From your last word until the bot's first sound is heard: the end-of-speech silence, the wait for the first audio, and the speaker's device buffer. `since you stopped` in the turn summary, `since_stop` on the `turn timing` line |
| **Underrun** | The speaker running out of audio, heard as a click or a gap. Logged as `tts underrun`, with `chunk_wait`, `in_python` and `write` timings that say whether the audio came late or the playback thread stalled |
| **VAD** | Voice activity detection: deciding whether a 30 ms frame contains speech, for starting and ending a turn and for barge-in |
| **VAD engine** | The detector `FISH_VOICE_VAD_ENGINE` picks: `webrtc` (the default), `silero` (the `silero` extra), or a `package.module:factory` plugin that returns an object with `is_speech(frame, sample_rate)`. `fish-voice` stops at start-up when it cannot load. In `capture.vad` |
| **VAD strictness** | `FISH_VOICE_VAD`, from 0 to 3: how sure the engine must be before a frame counts as speech. Higher ignores more noise and may miss soft speech. For Silero it sets the probability threshold |
