# Troubleshooting

Find your symptom, check the log line it names, and apply the fix.

> [!TIP]
> Most answers need the debug log. Run `./packages/voice/dev.sh --debug` (or, with a downloaded build, `fish-voice --debug`) before anything else.

## First steps

1. **Turn on the debug log.** Run `./packages/voice/dev.sh --debug`, or `fish-voice --debug`. Use `--trace` to also see mic levels every 20 frames, raw websocket events and HTTP lines. Logs go to stderr, and the conversation goes to stdout. In `--tui` the log is not on the chat screen: press F12 for Diagnostics and open its Log tab, which keeps the last 1000 lines. The timings of the recent turns are on its Timings tab.
2. **Check Fish on its own.** `fish-voice --smoke` synthesizes one line into a WAV file. If that fails, the problem is the key, the voice or the network, not your audio setup.
3. **Check what was loaded.** The first line printed shows which env file was read (`env: /path/.env`). The `fish-voice ready | ...` line shows the TTS model, voice, ASR language, latency mode, playback and LLM in use.

Each log line has a short tag in its own column (`listen`, `barge`, `aec`, `asr`, `stt`, `tts`, `llm`), then the message. Warnings are yellow. This page quotes a line as tag and message, for example `barge hit 3/10 rms=812`.

## Audio devices

### No sound, or `PortAudioMissingError` at start

A downloaded build has PortAudio inside. On Linux it still needs the system's ALSA
library (`libasound2`, or `alsa-lib` on Fedora), which every desktop has. From a clone,
PortAudio is a C library that `uv` and `pip` do not install.

```bash
sudo apt install libportaudio2   # Debian, Ubuntu
sudo dnf install portaudio       # Fedora
brew install portaudio           # macOS
```

On NixOS, run `./packages/voice/dev.sh` or `nix run .#fish-audio-suite-voice`. Both put PortAudio on the library path. The Claude Code plugin's daemon finds it through nix-ld, once `programs.nix-ld.enable` is true, `portaudio` is in `programs.nix-ld.libraries`, and `binutils` or `gcc` is installed: Python searches the library path through `ld`. Rebuild, then log in again so Claude Code starts with `NIX_LD_LIBRARY_PATH` set.

### `cannot open the microphone` or `cannot open the speaker`

PortAudio loaded but the device would not open: none is connected, `FISH_VOICE_DEVICE`
names one that does not exist, or the device cannot handle the format. The microphone
records 16 kHz mono; the speaker plays at `FISH_SAMPLE_RATE` (44100 by default). Plug one
in, set `FISH_SAMPLE_RATE` to a rate the speaker takes, or set `FISH_VOICE_DEVICE` to
another device (listed below). `FISH_VOICE_DEVICE` names one device for both the
microphone and the speaker, so with a separate microphone and speaker leave it unset
and choose each as the system default instead.

### Sound comes out of the wrong device, or the mic hears nothing

List the devices (from a clone), then set `FISH_VOICE_DEVICE` to an index or a name:

```bash
uv run --package fish-audio-suite-voice --extra cli python -m sounddevice
```

In `--trace`, `listen mic ... peak_rms=` shows the level after the app's gain and noise suppression. A quiet room reads well under the 200 gate, and speech reaches a thousand or more. A value of exactly `0` on every line means no signal at all: the mic is muted (many USB mics have a mute button) or muted in the OS mixer.

### `BLOCKER: ...` and exit code 2

Something required is missing. The line names it: `FISH_API_KEY`, `FISH_VOICE_ID`, the LLM key or model, a playback mode that cannot work in duplex (`file`, or `mpv` not on your PATH), or a voice detector that cannot load (`FISH_VOICE_VAD_ENGINE=silero needs the silero extra`). Set it in `.env`, or install the extra the line names, and run again.

## Fish

### Exit code 2 after `asr 401`, `402` or `403`, or `tts 401`, `402` or `403`

Fish refused the key. 401 means a wrong key, 402 an empty balance or a key at its own spend limit, and 403 a key without access. A scoped Fish key needs `tts:write` for speech and `stt:write` for transcription, including `FISH_VOICE_STT=fish-realtime`. Check `FISH_API_KEY` and the key's scopes and spend limit in your Fish account.

> [!NOTE]
> These stop the program on purpose, because no later turn can succeed.

### `[tts] WebSocket stream failed: Reference not found`

Fish does not know `FISH_VOICE_ID`. Copy the id again from the voice's page on fish.audio. Other reasons after `failed:` come from Fish as it sent them. These are not retried, except a concurrency refusal.

### `[tts] could not reach Fish: ...`, `WebSocket disconnected unexpectedly` or `WebSocket stream ended with error`

The speech connection to Fish failed: it could not be opened (the text after `reach Fish:` is the network error), or it dropped or ended with an error. Before the first audio byte a reply whose whole text was ready is retried while attempts remain; a reply streamed from the model cannot be sent again, so it ends. After the first audio byte the turn ends either way, since a retry would repeat what you already heard. Check the network, and Fish's status page if it repeats.

### `fish-voice: s3-pro-free does not offer FISH_LATENCY=low, using balanced`

Fish does not offer `low` on `s3-pro-free`, so it is sent `balanced`. The line appears once per run. Set `FISH_LATENCY=balanced`, or pick another `FISH_TTS_MODEL`, to silence it.

### `fish-voice: s3-pro-free takes no FISH_SPEED or FISH_VOLUME, using 1 and 0`

Fish refuses any other speed or volume on `s3-pro-free` and `s2.1-pro-free`, so they are sent the defaults. The line appears once per run. Unset `FISH_SPEED` and `FISH_VOLUME` to silence it, or pick another `FISH_TTS_MODEL` to use them.

### `[tts silent] voice=... model=...` or `tts no audio`

Fish accepted the request but sent no audio. Usually `FISH_VOICE_ID` is wrong, private, or not available on the chosen model. Try the voice on fish.audio, or switch `FISH_TTS_MODEL`.

### `tts retry status=429 attempt=...` or `5xx`

Fish is rate-limiting you or is having trouble. Retries happen only before the first audio byte, so you never hear a sentence twice, and wait as long as Fish's `Retry-After` asks, up to 60 s. If it keeps happening, slow down or check Fish's status page.

### `asr done ... lang=fi` (or `tl`) on English speech

Fish labelled a short clip, often one starting with "Uh", as another language. The transcript is still correct English, so you can ignore it. Fish detects the language whether or not you send a hint, and with `transcribe-1-pro` the hint does not change the transcript, so `FISH_ASR_LANGUAGE=en` may not change the label.

## Listening and turn-taking

### Short answers ("yes", "no") are ignored

Look for `listen reject too_little_voice frames=... voiced_hits=7`. A one-word answer has about 200–250 ms of voice, and the default needs 360 ms (`FISH_VOICE_MIN_VOICED_FRAMES=12`). Set it to `7`. If coughs and desk taps then start turns, use `8` or `9`. With `FISH_VOICE_STT=fish-realtime` the same setting decides how much voice there must be before anything is sent to Fish. A barge-in clip counts in full, so a short interruption still gets through.

A short reply that never shows a `listen speech_start` line at all, with `listen mic ... hits=` counting up and `triggered=False`, was held to the stricter start for a knock. A sound counts as a knock when it peaks 8 times over the floor and no more than 2 of its frames are at or above half that peak. Both checks count those frames: the start in the pre-roll heard so far, and the drop at the end in the whole clip. Speech usually gets a third such frame within its first syllable, so a loud voice is not held to the knock rules for its level alone. If short replies are still missed, the floor may be too low: `FISH_VOICE_MIN_RMS=400` raises it.

### Soft speech is missed, or talking over the bot does nothing, because the mic is quiet

Look for `listen reject too_little_voice`, short clips that come back as `turn.dropped hallucination (0 chars)`, and `barge hit` lines that fall back (`barge decay` in `--trace`) before they reach `FISH_VOICE_BARGE_FRAMES`.

The app raises a quiet voice itself. Every mic frame goes through automatic gain (`FISH_VOICE_AGC`, on by default) and noise suppression (`FISH_VOICE_NOISE_SUPPRESSION`, 18 dB) before the gates and speech recognition hear it. On a recording of quiet speech from a Yeti X the gain added about 12 dB. So first check that the cleanup runs. With `--debug`, an `aec on 16k echo=True wet=0.85 agc=True noise_db=18` line appears when the mic first opens. `aec skip extra pywebrtc-audio not installed` means no gain, noise suppression or echo cancellation at all: install the `cli` extra, which includes it. `aec fail could not start the audio processor: ...` says why the processor did not start.

The gates, `FISH_VOICE_MIN_RMS=200` and `FISH_VOICE_BARGE_RMS=220` (about -44 dBFS), apply to the cleaned frames. With the gain on, speech usually peaks at a thousand or more, well above them. The gain cannot lift your voice above the room, because it raises the room noise too. If speech is still missed, fix the level at the mic.

Measure first. `scripts/mic_levels.py` calls no API and saves no audio, and its summary gives your noise floor and speaking level in dB below full scale. It reads the raw mic, before the app's gain and noise suppression. Stay quiet for the first two seconds and then talk for the rest, or the "speech" figure is only room noise. Conversational speech usually averages around -26 to -20 dBFS. In one setup (a Yeti X, before the app had automatic gain) speech averaged -37.7 dBFS and soft words dipped under the gates. Raising the input volume about 8 dB on the slider lifted speech 6.3 dB, to -31.4 dBFS, and fixed the missed interruptions.

Things to consider:

- **Order of fixes.** Move closer to the mic, then raise the mic's own gain, then the system input volume. Software gain amplifies the room noise by the same amount, so it cannot improve speech against noise. Moving closer is the only step that does.
- **Do not overshoot.** Keep the noise floor in `mic_levels.py` below about -47 dBFS (an rms of roughly 140). In the same setup the floor rose from -55.4 to -48.8 dBFS with the extra gain. Noise suppression removes steady noise such as a fan, but not typing or voices, and the app's gain raises those along with you.
- **Volume scales are cubic.** In `pavucontrol` and `wpctl`, 60% is about -13 dB and 44% is about -21 dB (dB = 60 x log10 of the fraction). A linear setting such as WirePlumber's `default-source-volume` is the cube of that percentage, so 0.22 matches 60%.
- **Other apps share the input.** A chat or call app on the same default source hears the change. On PipeWire the volume is remembered per device, so a value set in a config file applies only when nothing is saved.
- **Echo cancellation takes some of your voice** while the speakers play, so your level during a reply is lower than when the bot is silent. Headphones remove that.
- **Do not lower the gates.** With the gain on, a quiet voice is already well above them, and a lower `FISH_VOICE_BARGE_RMS` lets more typing interrupt (see [below](#coughs-chairs-sniffs-or-keyboard-noise-interrupt-the-bot)). With `FISH_VOICE_AGC=0` the log shows the raw mic level again, and the gates assume a voice well above 200.

### Replies are too quiet, too loud or distorted with loudness normalisation

`FISH_VOICE_NORMALIZE_LOUDNESS=1` moves each reply toward `FISH_VOICE_LOUDNESS_TARGET_DB` by at most 12 dB, so a very quiet voice stays a little quiet, and a limiter bends peaks rather than clipping them. Lower the target (`-22`) if a boosted voice sounds harsh, or turn the setting off to hear the voice as Fish sends it. The level is measured on the speech so far, so it can settle a second into a reply.

### The bot cuts in while I pause mid-sentence

Your pause was longer than the end-of-speech silence, `FISH_VOICE_SILENCE_FRAMES` (frames are 30 ms; the default 40 is 1.2 s). Raise it. `30` (0.9 s) is a good middle ground if you have lowered it for speed. With Fish ASR you can also set `FISH_VOICE_TURN_CHECK=1`, which keeps listening when your words stop on "and", "but" or a comma.

### The turn check waits when I had finished, or answers too soon

Run with `--debug` and look for `turn.extend <reason> clip=1 '...'`. The reason says what the words looked like: `open_punctuation` (a comma, a colon or an ellipsis), `dangling_word` ("and", "but", "because", "the", "um", a preposition) or `number_list`. Fish ASR sometimes ends a finished sentence on a comma, and the check then waits for a continuation, at most `FISH_VOICE_TURN_EXTEND_FRAMES` less `FISH_VOICE_TURN_SILENCE_FRAMES` of quiet (about 0.84 s). No `turn.extend` line means the words looked finished and the short `FISH_VOICE_TURN_SILENCE_FRAMES` ended the clip: raise it (`18` is about 0.54 s) if it still cuts you off. The check reads English only, and does nothing with `FISH_VOICE_STT=fish-realtime`.

### My quick reply right after the bot finishes is lost

With `FISH_VOICE_STT=fish-realtime`, words Fish finishes hearing while no turn is open are kept: said over the reply, or going on as it ended. When the next listen begins they are the turn (`listen unread took N words` in `--debug`). When Fish finishes them only after that listen began, they go in front of what you say next (`listen unread put N earlier words before the turn`), so nothing is answered twice or out of order. Speech while you are typing starts no turn for 1.5 s after a keystroke (`listen held typing`), though Fish may still keep its words.

The app ignores the mic for `FISH_VOICE_COOLDOWN` seconds (default 0.3) after a reply, and anything said then is not used. A reply you interrupted has no cooldown. Lower it to `0.2` or `0`. If the bot hears itself (see below), raise it to `0.4` or `0.5`, or `0.8` on loud speakers.

### A turn starts with no one talking, right after the bot finishes

In the log, `listen speech_start` comes within a few hundred ms of `listen waiting for you`, and the transcript is empty, junk, or the bot's own last words. The speaker's echo reached the mic before the room went quiet. Raise `FISH_VOICE_COOLDOWN`, lower the speaker volume, or move the mic away from the speaker. With `--debug`, the `listen cooldown` line after each reply shows how close the echo came: `speech_like` near `start_needs` means it could start a turn.

### A turn starts while I type in the full-screen app

In `--tui` the mic starts no turn while you type in the composer, nor for 1.5 s after the last key: with `--debug` the log says `listen held typing` once per run of keys. A turn that still starts while you type was started by something else, or began before the first key. Keys typed outside the composer, such as in the chats dialog's search, do not hold the mic.

### `turn.dropped backchannel` or `turn.dropped hallucination`

These are deliberate. A transcript that is only a hesitation ("um", "hmm") is skipped, as are lines speech-to-text invents in silence, such as "Thanks for watching". Said over the bot, "yeah" and "mm-hmm" are skipped as well, because they mean "go on". On a turn of its own, "yeah" is answered.

## Streaming speech recognition (Fish realtime)

### `BLOCKER: FISH_VOICE_STT=fish-realtime needs the fish-realtime extra`

Install it (`uv sync --extra fish-realtime`, or `pip install 'fish-audio-suite-voice[fish-realtime]'`). It needs no key besides `FISH_API_KEY`.

### With `FISH_VOICE_STT=fish-realtime`, your words appear and then nothing is answered

Run with `--debug` and look for `turn.dropped nonuser`. Fish judged the speech to be noise or another voice, and the app does not answer such a turn. In testing this happened to a clip recorded at a very low level and not to the same clip made louder, so keep `FISH_VOICE_AGC` on (the default) and speak closer to the mic. `FISH_VOICE_UNPROCESSED_TURN_AUDIO=1` sends Fish the mic after echo cancellation but before gain and noise suppression, so if these drops start after you turn it on, turn it off again or move closer.

### `stt Fish realtime speech to text refused the connection (HTTP 429)`

Your account is at its speech-to-text concurrency limit, which every open realtime connection and transcription request counts toward, whichever key it uses. Text to speech has its own limit. That turn is heard with Fish ASR instead. HTTP 401 or 402 means the key was refused or has no credit, and the app stops.

### `stt session opened` on every turn with `FISH_VOICE_STT=fish-realtime`

The connection is meant to stay open between turns, so later turns show `stt context told Fish ...` instead. Look for the `stt session closed: ...` line just before: `no turn for 120 s` means you paused longer than `FISH_VOICE_STT_IDLE` (raise it if you pause a lot); `the turn ended before Fish committed it` follows a typed line, a mute or a knock; `the conversation changed under it` follows an edit, a delete, a chat switch or a line the app skipped (such as an "mm-hmm" heard as its own turn); `FISH_VOICE_STT_IDLE is 0` means it is set to close after every turn. Each is on purpose and costs only the connect on the next turn.

### `fish-voice: FISH_VOICE_BARGE_JUDGE=fish needs FISH_VOICE_STT=fish-realtime, using local`

The Fish judge listens on the realtime connection, so it needs `FISH_VOICE_STT=fish-realtime`. Set that, or leave `FISH_VOICE_BARGE_JUDGE` unset.

### `[barge-in] Fish cannot judge this reply, the gate decides alone: ...`

The connection could not be opened when the reply started (an outage, or HTTP 429 at your concurrency limit). That reply's barge-in works as with `FISH_VOICE_BARGE_JUDGE=local`: speech over it stops it at once.

### `stt could not reach Fish realtime speech to text: ... CERTIFICATE_VERIFY_FAILED`

The WebSocket could not verify Fish's certificate. The connection uses `certifi`'s certificates, so this means `certifi` is missing or a proxy is rewriting TLS. That turn is heard with Fish ASR instead, from the speech already captured.

### `stt empty Fish was sent N kB (X s of audio) and found no speech`

Fish heard the audio and recognised no words, so it never started a turn. The usual cause is a quiet mic: speech around -50 to -40 dBFS (an rms of roughly 100 to 300) was missed in testing, before the app had automatic gain. Check that the gain is on (see [the quiet mic](#soft-speech-is-missed-or-talking-over-the-bot-does-nothing-because-the-mic-is-quiet)), raise the input volume or the mic's gain, and set `FISH_VOICE_STT_SAVE_DIR=tmp/stt` to save what was sent and listen to it. A `stt noise` line instead means the local gate dropped a knock or a cough before anything was sent. A `stt gave_up` line means Fish returned no words within 1.2 s of streaming starting, so the turn was dropped as noise early, as with repeated taps.

### The bot whispers back when I wasn't whispering

With `FISH_VOICE_HEAR_TONE=1`, the tone Fish marks in your speech is passed to the model for that turn, and the model may match it. Fish can mark low or close-to-the-mic talking as a whisper: look for `stt end ... tone=whispers` in a `--debug` log, followed by `tts say` lines whose cue the model wrote as a whisper (such as `[whispering]` or `[dry, whispering back]`). Set `FISH_VOICE_HEAR_TONE=0` (or remove the line; it is off by default) and the model no longer hears your tone. Moving back from the mic or speaking up can also stop Fish marking it.

## Barge-in

### Coughs, chairs, sniffs or keyboard noise interrupt the bot

The log shows `barge interrupt` after hits from short, loud noises. Raise `FISH_VOICE_BARGE_FRAMES` (default 10, about 300 ms) before raising `FISH_VOICE_BARGE_RMS`. A noise that interrupts but holds no words is treated as a false alarm: the reply resumes where it was cut.

Hits do not have to be in a row. The count falls by one only after 3 missed frames, so a run of small sounds such as sniffs, breathing or typing can add up to an interruption. A knock on the mic itself is caught: it rings loud for several frames but each one quieter, so the log shows `barge knock rms=... peak=...` where it would have interrupted, and the reply goes on. The default voice detector (`FISH_VOICE_VAD_ENGINE=webrtc`) is lenient enough to call those sounds voiced. Automatic gain (`FISH_VOICE_AGC`) raises them along with your voice, and noise suppression does little against key clicks.

These help:

- `FISH_VOICE_BARGE_JUDGE=fish` (with `FISH_VOICE_STT=fish-realtime`) asks Fish about each trip, and a sound Fish hears no words in lets the reply go on, so typing does not cut it off. A real interruption stops a little later than with `local`.
- `FISH_VOICE_VAD_ENGINE=silero` (the `silero` extra) uses a neural detector that tells speech from clicks and noise. Check it first with `scripts/vad_compare.py`: record some typing and some talking, and it shows where each detector would have interrupted. Pass `--process` so the detectors hear the take after the app's gain and noise suppression, as `fish-voice` does. The script uses the default barge floor, not `FISH_VOICE_BARGE_RMS`.
- `FISH_VOICE_VAD=2` makes the detector pickier. Listening and barge-in both use it, so check that your first words are not clipped and that soft speech still arrives. If they are, go back to `1`.
- `FISH_VOICE_BARGE_RMS` set above the level of those sounds and below your voice. The default of 220 was chosen for a mic without gain, and with the gain on most typing is louder than that. In one setup with the gain on, typing read 250 to 1,400 rms with peaks near 3,000, and speech 4,400 to 4,960. There `FISH_VOICE_BARGE_RMS=1200` seemed to stop typing from interrupting, though no log confirms it yet. Compare the `barge hit ... rms=` lines for the noise and for a real interruption on your own mic first. A better default is tracked in [issue #58](https://github.com/kzndotsh/fish-audio-suite/issues/58).

### The bot interrupts itself

`barge hit` lines appear while no one is talking, and in `--trace` the `barge mic` lines around them show `far=True` (the speaker is playing). Echo cancellation is missing the speaker's sound. Check that the `aec on` line at start shows `echo=True`. `aec skip extra pywebrtc-audio not installed` means it is missing: install the `cli` extra, which includes it. `echo=False` means `FISH_VOICE_AEC` is `0`. Lower the volume, or raise `FISH_VOICE_BARGE_FRAMES`. Values below about 8 let echo through.

### With `FISH_VOICE_BARGE_JUDGE=fish`, the bot keeps talking for a moment after I interrupt

That is the judge waiting for Fish: the reply plays on while Fish decides, at full volume, or turned down by `FISH_VOICE_BARGE_DUCK_DB` when you set it above 0 (off by default) and play on the sound card. It stops when Fish says you took the turn, and goes back to full volume when Fish hears an acknowledgement or says nothing in time. `barge judged turn` in `--debug` means Fish said so. `barge go_on Fish heard no word in time` means Fish said nothing within `FISH_VOICE_BARGE_JUDGE_WAIT` (1 s), so the reply went on, and the gate stops it when you keep talking and Fish calls it your turn. Set `FISH_VOICE_BARGE_JUDGE=local` to stop at once and let an "mm-hmm" be caught after the stop instead.

### With `FISH_VOICE_BARGE_JUDGE=fish`, saying "mm-hmm" still stops the bot

Look at the `barge` lines in `--debug`. `barge judged turn` means Fish took it for you taking the turn: keep acknowledgements short. No `barge judge waiting` line at all means the judge is off: check for the `FISH_VOICE_BARGE_JUDGE=fish needs ...` or `Fish cannot judge this reply` warnings above. Either way the reply is resumed after the stop when the words turn out to be an acknowledgement, as without the judge.

### Talking over the bot does nothing

You were not loud enough for long enough. Check `barge mic rms=... need=...` in `--trace`: your voice has to beat `need` on `FISH_VOICE_BARGE_FRAMES` voiced frames, and the count falls back by one after every 3 frames that miss. Lower `FISH_VOICE_BARGE_FRAMES` a little, or speak up. If you raised `FISH_VOICE_BARGE_RMS` or `FISH_VOICE_VAD`, or switched to Silero, check that your voice still passes. With `FISH_VOICE_AGC=0` a quiet voice may not reach `need` at all (see [the quiet mic](#soft-speech-is-missed-or-talking-over-the-bot-does-nothing-because-the-mic-is-quiet)). Barge-in starts listening only after the speaker bleed delay: 0.3 s with echo cancellation (`FISH_VOICE_AEC_BLEED_DELAY`), 0.9 s without it (`FISH_VOICE_BLEED_DELAY`).

## Playback

### Clicks, gaps or stutters

Look for `tts.underrun reason=... after N kB played`. The speaker ran out of audio between chunks. Playback runs on its own thread, so this should be rare. If it shows up, a very slow model is the usual cause: Fish is waiting for text. Use streaming (`FISH_VOICE_STREAM_TTS=1`) and a faster model.

Not every audio system reports underruns: on PipeWire the line can be missing even when the speaker briefly ran dry. If you hear a blip at sentence ends with no underrun line, compare the `tts audio` arrival times (in `--trace`) with how long each chunk plays (bytes ÷ 88,200 per second at 44.1 kHz). A chunk that arrives just as the previous one ends is the cause. `FISH_LATENCY=balanced` makes Fish deliver sooner.

In `--tui` the screen shares the process with playback. It asks for a bigger sound-card buffer (`FISH_VOICE_OUTPUT_LATENCY`, `high` there by default), lets the playback thread in sooner, and collects garbage less often. An underrun line now also shows `chunk_wait` (the audio arrived late), `in_python` (the thread was busy before the write) and `write` (the call itself waited, usually for Python's lock). An underrun with a small `chunk_wait` means the audio had arrived and the app held playback up while drawing the screen. That is a bug: report it with the `--debug` log and how many turns the chat had.

### A faint click at the start or end of a sentence

Fish can begin a sentence on a loud sample right after silence, and stop one while it is
still loud, and the step between sound and nothing is heard as a tick. `fish-voice` fades
the first and last 4 ms of each sound next to silence, which removes it. The fade is on
by default (`FISH_VOICE_FADE_MS=4`). If you still hear clicks, try `8`. If words seem to
start or end too softly, lower it, and `0` turns the fade off. The fade only changes the
few milliseconds at a sentence edge, never the length of the audio, and it applies to the
`pcm` format only. It holds back about 10 ms of audio to see what follows.

### A voice hums or says "mm" between sentences

Look at the `tts say ...` lines in a `--debug` log for cues that are descriptions, such as `[smiling]`, `[smiling wider]` or `[soft chuckle]`. Some voices act those out as a sound instead of changing tone. In one test the same text sounded cleanest with plain cues (`[happy]`, `[curious]`), worse with none, and worst with the descriptions. Keep `FISH_TTS_CUES=official` (the default), which maps those cues to the nearest official one. A sentence the model wrote without a cue now gets the previous mood automatically, since a piece with no cue can start cold. If the sound is still there with only official cues, it is probably the voice: try the same text with another voice.

### A sigh, laugh or odd noise after the last sentence

The model ended its reply with a cue such as `[sigh]`. The default prompt tells it not to, but some roleplay models still do. Check the `llm ▸` line. If it keeps happening, add "Never end a reply with a cue" to your character file.

### A reply goes quiet and the log shows only cues

The model stopped writing words and wrote cues or directions over and over (`[soft] [slow] [soft] …`), often after you asked it to make a sound. Cues are silent, so there is nothing to say. Fish is sent at most two in a row with no words between them, and after six in a row the reply is ended with `[llm] 6 cues in a row with no words, ending the reply`. The default prompt asks for a sound to be written out in words (`Mm`, `Ha`) after its cue. If the warning keeps appearing, the model is too small to follow that: use a larger one, or ask for the sound in words.

### The bot talks about its cues ("you asked me to whisper")

A small model read an earlier `[whispering]` cue in the chat history as something you asked for, and explained or obeyed it. The default prompt says cues are silent stage directions that must never be mentioned. A character file gets the same rules appended, but a small model can still slip. Use a larger model, or repeat the rule in your character file.

## The LLM

The warning line reads `llm HTTP <status> from <provider>, model=<model>: <message>`, with the provider's own message unwrapped.

### `llm stopping: ...` and exit code 2

The model cannot answer any turn until a setting changes, so the app stops instead of going back to listening in silence. The line says what to fix:

- `unknown model ...` or `no provider serves model ...`: OpenRouter has no such model, or keeps its page but no provider hosts it any more. A model can still be listed while its endpoints list is empty. Check the spelling on openrouter.ai, including the `author/` prefix, or choose another `FISH_LLM_MODEL` that shows at least one provider. On the OpenRouter backend the app checks this in the background as the session starts, and stops at the first reply if the check finds the model unusable (a lookup that itself fails only warns); on any backend it also stops when a reply gets HTTP 404.
- `the key was refused`: HTTP 401. Check `FISH_LLM_API_KEY` or the provider's key variable.
- `the account is out of credits`: HTTP 402. Add credits.

A 400, 403, 429 or 5xx ends only that reply, since the next request can succeed.

### `HTTP 429` (rate limited)

- **"temporarily rate-limited upstream":** the model's shared provider pool is busy. It is retried once, after the wait the provider asks for (up to 15 s) or about 1 s when it names none. Single-provider models such as `thedrummer/cydonia-24b-v4.1` hit this most. Pick a model served by several providers.
- **A quota or credit message** (`insufficient_quota` on Experiential): your account is out of credit. This is not retried; top up.

### `HTTP 403` before the model even runs

Some providers filter requests before the model sees them (xAI does). The model is not refusing; the provider is. Switch to another model or provider.

On Experiential, `403 model_not_granted` means the model id is wrong or not on your plan. A leftover OpenRouter suffix such as `:nitro` causes it too; `FISH_LLM_NITRO` only applies to OpenRouter.

### The reply is a polite deflection or a refusal

That is the model's own content policy, and settings will not change it. [PERFORMANCE.md](PERFORMANCE.md#choosing-an-llm) lists roleplay-tuned models.

### `HTTP 400 ... provider rejected the request` and the bot says nothing

`llm HTTP 400, model=...: provider rejected the request; verify the request fields against the model alias capabilities` (with `from <provider>` after the status when the reply names one), then `tts stream empty reply, nothing to speak`. The wording points at the request fields, but a hosted model can send the same 400 when its safety filter refuses the prompt text. In one setup every field and message shape returned 200 for the model with a plain test prompt, and only the real character prompt was rejected.

To tell them apart, send the same fields with a plain prompt, or the default prompt (`fish-voice` without `--prompt-file`). A 200 there means the content was refused, and no setting will change that. Use a model that accepts the prompt, such as a roleplay-tuned one ([PERFORMANCE.md](PERFORMANCE.md#choosing-an-llm)).

### `llm empty reply (model=... finish=...)`

The model finished its reply without any text. The transcript shows `[llm said nothing]`. With `finish='length'` that line names `FISH_LLM_MAX_TOKENS` and `FISH_LLM_REASONING_EFFORT`, and says the tokens went on thinking when the provider reports reasoning tokens. A failed, refused or cancelled request, or an early guess that was thrown away, shows no such line.

- **`finish='length'`:** a thinking model may have spent the whole `FISH_LLM_MAX_TOKENS` budget thinking. A provider's usage page shows it as nearly all reasoning tokens (for example `1,500 · 1,492 reasoning`) and an "incomplete" status. Set `FISH_LLM_REASONING_EFFORT=low`, or `none` where the route accepts it. Raising `FISH_LLM_MAX_TOKENS` alone rarely helps, and a long roleplay prompt can still draw heavy reasoning at `low`, so a model without hidden reasoning is the reliable fix.
- **Local models:** some community builds ship an empty chat template and answer nothing. Use another build.

### `unsupported_parameter` naming the reasoning effort

`The effort parameter value 'none' is not supported by this model route. Supported values: 'low', 'high', 'max'.` Not every route accepts every `FISH_LLM_REASONING_EFFORT` value. Use one the message lists, usually `low`.

### Replies take 30 seconds or more, or fail with a 502 and an HTML page

The model is served by one provider and that provider is overloaded or down. Replies arrive late, all at once, or end in `HTTP 502` with the provider's error page in the body. `fish-voice` waits up to `FISH_LLM_TIMEOUT` seconds (default 120) for each reply, so a hung model looks like the bot not hearing you. Switch to a model with several providers. A test request with `curl` shows whether the route itself is slow:

```bash
time curl -s https://openrouter.ai/api/v1/chat/completions \
  -H "Authorization: Bearer $OPENROUTER_API_KEY" -H 'content-type: application/json' \
  -d '{"model":"author/model","messages":[{"role":"user","content":"Say hi."}]}'
```

### The first reply is very slow, then fine

- **Local models:** the first request loads the model into memory (15–20 s for a mid-sized model). Set `OLLAMA_KEEP_ALIVE=-1` on the Ollama server to keep it loaded.
- **Cloud models:** the first turn opens new connections. Later turns reuse them for 2 minutes.

### The reply stops in the middle of a sentence

The last `tts say` line is a fragment such as `'[calm] Just'`, and `llm stream_end finish=stop` shows a small `chunks=` count (2 or 3, where other servers show 20 to 50). `finish=stop` means the server ended the reply, not a length limit (that is `finish=length`).

To see who cut it, run with `--trace` (or `FISH_VOICE_LOG_DIR`, which keeps the lines in a file). Each chunk the server sent is logged as `llm event {...}`, and a stream that closed without the end marker logs `llm event stream closed without [DONE]`.

- The last `llm event` has `finish_reason: "stop"` and the text on screen also stops there: the model or the server ended the reply. Nothing here cut it.
- The events hold more text than was spoken: the cleanup removed it, for example an unclosed `(`, `*` or `[`.
- The stream closed without `[DONE]`, or an `llm event` line is missing words that arrived: the connection ended early.

Compare `out=` with the characters spoken. About 3.5 to 4 characters per token is normal for English. A much lower ratio means text went missing after the model wrote it. `FISH_LLM_CONTINUE=1` sends one more request when a reply stops mid-sentence with `finish=stop`.

### Replies are sometimes fast and sometimes slow

Compare `ttft` across turns, and the `provider=` on each `llm stream_end` line. A spread from 0.4 s to 2.6 s on one provider is that provider's load. See [PERFORMANCE.md](PERFORMANCE.md#choosing-an-llm) for picking a steadier model.

### `fish-voice: ... is not used because the base is not https`

A provider's own key is never sent over plain `http`, where anyone on the network could read it. Use an `https` base, or set `FISH_LLM_API_KEY` to send a key anyway, for example to a local server.

## The proxy

| Response | Meaning | Fix |
| --- | --- | --- |
| `503 proxy has no FISH_API_KEY configured` | The proxy started without a Fish key | Set `FISH_API_KEY` in its environment or env file, then restart |
| `401 Invalid API key` | `FISH_PROXY_API_KEYS` is set, and the client sent no key or a wrong one | Send one of those keys as `Authorization: Bearer ...` |
| `400 unsupported response_format ...` | Fish cannot produce that format | Use `mp3`, `opus`, `wav`, `pcm` or `pcm16` |
| `400 input is longer than N characters` | The text is over `FISH_PROXY_MAX_INPUT_CHARS` | Send shorter text, or raise the cap |
| `413 request body exceeds N bytes` | The body is over `FISH_PROXY_MAX_BODY_BYTES` (25 MiB) | Raise it for long recordings; an hour of 128 kbps MP3 is about 55 MiB |
| `400 invalid JSON body` | Not JSON, not UTF-8, or nested too deeply | Fix the client |
| `502` or `504`, "Fish did not answer before the retry deadline" | Fish was down, slow or unreachable | Check Fish's status; for long transcriptions, raise `FISH_PROXY_ASR_TIMEOUT` |

**Roleplay narration is read aloud** (`*walks in*`, "She smiles."): set `FISH_TTS_DIALOGUE_ONLY=1` to speak only the quoted dialogue. `FISH_TTS_DROP_NARRATION=1` also turns a line that is only narration into silence. Both are off by default because they can change ordinary sentences. `/health` shows the values in effect.

**A browser app fails with `NetworkError when attempting to fetch resource`** (Firefox) or `Failed to fetch` (Chrome): the page called an API directly from the browser, and that server sent no CORS headers. This happens with the proxy, and with LLM providers too. Use the app's desktop build or its server-side proxy setting, or add CORS headers in a reverse proxy. See [INTEGRATIONS.md](INTEGRATIONS.md#apps-that-run-in-the-browser).

**The proxy will not start and names `FISH_PROXY_API_KEYS`:** the variable is set but holds no key. This is on purpose, so a typo cannot turn authentication off. Remove the variable, or give it a key.

**Occasional 502 errors behind nginx or a load balancer:** the proxy closed an idle connection that the balancer still meant to reuse. Set `FISH_PROXY_KEEP_ALIVE` higher than the balancer's idle timeout, for example `65`.

**The Docker container takes 10 seconds to stop and cuts off speech:** run it with `--stop-timeout 130` (in compose, `stop_grace_period: 130s`). In-flight replies get up to `FISH_PROXY_GRACEFUL_SHUTDOWN` seconds (default 120) to finish.

## Still stuck

Open an issue with:
- the `fish-voice ready` line, or the proxy's start-up lines
- the `--debug` log around the problem, with keys removed (the log never prints keys, but check anyway). To capture a whole run without watching the screen, set `FISH_VOICE_LOG_DIR=logs` (or pass `--log-dir logs`): each run writes a complete log there, at the most detailed level. It also holds what you said and what the model answered, so read it before sharing
- your OS and how you run it (`dev.sh`, `uv run`, Docker or Nix)

> [!CAUTION]
> For security problems, follow [SECURITY.md](../SECURITY.md) instead of opening a public issue.
