# fish-audio-suite-kit

Text helpers for [Fish Audio](https://fish.audio). Cue tags, TTS and ASR scrubbing, sentence cuts, turn judging, shared defaults, W3C trace headers, and the Fish error shape.

No HTTP client, no audio, no API key. Part of [fish-audio-suite](../../README.md). Unofficial.

## Quick start

From a clone of the suite:

```bash
uv sync --all-packages
```

```python
from fish_audio_suite_kit import CueStyle, split_tts_piece

llm_text = "**Oh** really? (happy) That's [laugh] great. <think>hmm</think> Dr. Smith agrees."

spoken = CueStyle().shape(llm_text)
# "Oh really? [happy] That's [laughing] great. Dr. Smith agrees."

pieces, rest = [], spoken
while rest:
    piece, rest = split_tts_piece(rest, 40, flush_rest=True)
    pieces.append(piece)
# ['Oh really? ', "[happy] That's [laughing] great. ", 'Dr. Smith agrees.']
```

`CueStyle.shape` scrubs first: it removes markdown, `<think>` blocks and URLs and keeps Fish `[cue]` tags. It then tidies the cues (`(happy)` becomes `[happy]`, `[laugh]` becomes `[laughing]`) and keeps at most two bracketed cues in a row. Build one style per model with `CueStyle.for_model(model, official=..., lead=...)` and shape every reply with it. Its `mode` is `official` (only Fish's own cues, the rest mapped or removed), `free` (every cue as written) or `directed` (a model such as `drama-3` that takes plain-language directions: directions and paired tags go through as written). `paired_tags` keeps tags such as `<whisper>` for a model that reads them (`s3-pro`), in `official` or `free` mode. A stream passes its neighbours to `shape` (`line_start`, `continued`, `before`, `after`, `sentence_start`) and holds text back with `style.hold_at`, so the shaper and the holds read the same `lead`. `carries_mood` says whether `MoodCarry` applies. The proxy and the voice app shape text only this way.

`split_tts_piece(buf, partial_chars, flush_rest=...)` returns `(piece, rest)`, where `piece` ends at the next cut. A sentence end wins. `Dr.`, a one-letter initial, and `1.` do not. Otherwise the cut is the last space before about `partial_chars` (40) characters. `flush_rest=True` sends the final fragment even with no sentence end. While a reply is still streaming, pass `flush_rest=False` so an unfinished tail waits for more text (it then returns None until a cut is ready), and hold half-finished spans (an open `**`, a URL) back with `style.hold_at`. The voice package's `FishSpeaker.speak_stream` does all of this for you.

The finer steps are in kit submodules, not the root: `scrub_tts` and `normalize_cues` (the two steps `shape` runs, in `fish_audio_suite_kit.tts.scrub_tts` and `.tts.cues`), `next_tts_cut` and `sentence_cuts` (`.tts.cuts`), `tts_hold_at` (`.tts.stream_holds`), `extract_quoted_speech` (`.tts.dialogue`), `official_cue` and `last_emotion` (`.tts.cues`), `takes_directions` (`.types.catalog`) and `without_watermark_segments` (`.asr.asr_text`). The proxy and the voice app do not import them, so they are not a stable interface.

Python 3.12 or newer. The package has no runtime dependencies.

## How it works

Stacked leads stay stacked (`[sad][whispering] …` becomes `[sad] [whispering] …`). A mid-sentence `[chuckle]` becomes `[chuckling]`. `[cough]` stays `[cough]`.

Two roleplay helpers are opt-in. `CueStyle(lead=True)` turns a sentence-leading mood word into a cue (`Happy, hello` → `[happy] hello`), and `is_tts_junk(text, drop_narration=True)` drops unquoted stage directions. Both match ordinary English, so they are off by default. `style.hold_at` is the streaming counterpart of `lead`.

| Group | Names | What they do |
| --- | --- | --- |
| Shaping | `CueStyle`, `CueMode` | One frozen value for how cues are shaped (`official`, `free` or `directed`, plus `lead` and `paired_tags`), built with `CueStyle.for_model`. `shape` scrubs, keeps only quoted speech with `dialogue_only=True`, normalizes cues, then keeps at most two bracketed cues in a row with no word between them, counting those that end `before`, so a reply that is only silent cues sends Fish two. `hold_at` returns where a streamed buffer must keep an unfinished span (markup, a sentence-lead mood word, a closing quote that may follow a stop), reading the style's `lead` and mode |
| Cues | `strip_cue_tags`, `split_cues`, `unclosed_cue_start`, `trailing_cue_run`, `cue_pattern`, `MoodCarry`, `CLEAR_CUE`, `FISH_EMOTIONS`, `FISH_BREAKS` | Lowercase tags, rewrite S1 `(happy)` to `[happy]`, bracket a lowercase mood word that opens a sentence and runs into a capital (`happy Hi` becomes `[happy] Hi`), alias `laugh` / `sigh` / `whisper` / `pause` / `sob` / `groan` and the rest (every alias is a known tag, so `(sob)` and `[groan]` are treated like the tags they stand for). In `directed` mode (a model that takes plain-language directions, `drama-3`) every direction is lowercased and its wording and every unbracketed word is left as written, rewriting only S1 `(happy)` tags. With `paired_tags` (`drama-3`, `s3-pro`) paired tags such as `<emphasis>` are kept and `<whisper>` stays a tag. In `official` mode a cue maps to the Fish cue it stands for, or is dropped. `strip_cue_tags` removes known cues and paired tags and keeps what is spoken. `split_cues` splits text into its cues (and paired tags) and the words around them, so a display can style cues without a markup parser. `unclosed_cue_start` says where half a cue or paired tag starts at the end of a streaming reply, so a display can leave it out until it closes. `trailing_cue_run` counts the bracketed cues after the last word, so a stream can tell a model that writes only cues. `cue_pattern(max_chars, *, min_chars=1, capture=False, flat=False)` is the regex source for one cue, bounded, for a caller that must find cue spans itself (`flat=True` also refuses a `[` inside). Never write a cue regex of your own. `MoodCarry` puts the last emotion cue in front of a streamed piece that starts a sentence without one. `CLEAR_CUE` is the short `clear` tag, which Fish speaks as an ahem though its list names only `clear throat`. `FISH_EMOTIONS` is every mood cue Fish documents, the common ones first, and `FISH_BREAKS` its short and long pause cues, so a prompt can offer the same words the normalizer keeps |
| TTS text | `is_tts_junk`, `utf8_text`, `cut_at_control`, `is_header_safe`, `fold_line_breaks`, `is_cjk`, `SENTENCE_AND_CLAUSE_MARKS`, `SENTENCE_CLOSERS` | `CueStyle.shape` strips markdown, thoughts, and stage directions and keeps Fish cue tags. `is_tts_junk` means return silence instead of calling Fish: a cue with no words, or fewer than two letters unless it is a short answer (`no`, `ok`, `hi`), two CJK characters or three digits (`你好` and `100` are speech). `CueStyle.shape(..., dialogue_only=True)` keeps only the quoted dialogue. `utf8_text` replaces characters UTF-8 cannot encode. `cut_at_control` keeps a value to its first line, and `is_header_safe` says whether it can go in an HTTP header as is (`token=True` also refuses a space). For a caller that walks the text itself: `fold_line_breaks` turns CR, CRLF and the Unicode separators into a newline, `is_cjk` says whether a character is Han, kana or Hangul, `SENTENCE_AND_CLAUSE_MARKS` the stops and clause marks that end a sentence or clause with no space after them, and `SENTENCE_CLOSERS` the closing quotes, guillemets, corner and angle brackets and paren that stay on a sentence after its stop |
| ASR text | `scrub_asr`, `clean_transcript`, `CleanTranscript`, `TranscriptSource`, `is_asr_hallucination`, `is_backchannel`, `is_filler`, `is_same_utterance`, `asr_tone`, `asr_language_hint`, `is_caption_watermark` | Drop timestamps, speaker labels, nospeech, and caption boilerplate. Short answers (`no`, `ok`, `hi`) are kept; `is_asr_hallucination` and `is_tts_junk` share that floor, except that ASR counts one CJK character beside a letter as speech. `is_backchannel` takes its own phrases with `phrases=`. `is_filler` is true for a bare hesitation sound (`um`), and unlike `is_backchannel` is false for `yeah`. `clean_transcript` runs `scrub_asr` and, when that leaves a hallucination, rebuilds the text from the segments without watermark ones; it returns a `CleanTranscript` whose `source` (a `TranscriptSource`) says where the text came from. `is_same_utterance` folds case and punctuation to spot a repeat (the voice app builds its quit check on it). `asr_tone` lists the tone annotations `transcribe-1-pro` left, such as `laughter`. `asr_language_hint` reduces a tag such as `en-US` to the code Fish accepts. `is_caption_watermark` spots the caption lines ASR invents for silence |
| Cuts | `split_tts_piece`, `ends_sentence` | `(piece, tail)` for a stream, cut at a sentence end or near a length. `ends_sentence` is true on a real sentence boundary |
| Turns | `judge_turn`, `TurnJudgement`, `TurnReason` | Whether a transcript looks like a finished turn, and why. A trailing comma, `and`, `the` or `um` is unfinished. A full stop or a one- or two-word answer is finished. English words only; other languages are judged by punctuation |
| Defaults | `SuiteDefaults`, `FISH_TTS_MODEL_IDS`, `FISH_ASR_MODEL_IDS`, `DEFAULT_ASR_MODEL`, `TTS_RANGES`, `TtsRanges`, `normalize_tts_model`, `PAIRED_TAGS`, `known_latency`, `latency_for`, `prosody_for`, `known_mp3_bitrate`, `known_opus_bitrate`, `chunk_length_hi`, `strip_base`, `clamp_number`, `parse_number`, `parse_flag` | Speed stays in 0.5–2. MP3 bitrates other than 64, 128 and 192 snap to 128. `latency_for(model, latency)` sends `balanced` in place of `low` to `s3-pro-free`, which does not offer it. `prosody_for(model, speed, volume)` returns the default speed 1 and volume 0 for `s3-pro-free` and `s2.1-pro-free`, which refuse any other. Cloud `chunk_length` stays in 100–300. Any other base allows up to 1000. Cloud is matched on the parsed hostname. `TTS_RANGES` (a `TtsRanges`) holds each Fish TTS number's `(lo, hi)`, named after its request field: `speed`, `temperature`, `top_p`, `early_stop_threshold`, `chunk_length` (the cloud range) and `min_chunk_length`. `FISH_ASR_MODEL_IDS` lists the ASR models, and each takes the speaker and audio-event fields; `DEFAULT_ASR_MODEL` is the default. `PAIRED_TAGS` lists the paired tags the catalog's models read. `parse_flag` reads `1`/`true`/`yes`/`on` and `0`/`false`/`no`/`off` (only `true`/`1`/`false`/`0` with `strict=True`) and returns None for anything else |
| Env | `env_text`, `env_token`, `env_bool`, `env_int`, `env_float`, `env_base`, `is_insecure_fish_base` | Blank values keep the default. `env_token` reads a single-word setting. Flags are true only for `1` / `true` / `yes` / `on`. Numbers must be plain ASCII decimals. Anything else keeps the default. `is_insecure_fish_base` is true for an `http` base on a non-loopback host |
| Trace | `make_traceparent`, `ensure_trace_headers`, `trace_id_of` | W3C `traceparent` only. No OpenTelemetry SDK. `ensure_trace_headers` forwards a valid header or mints one, and `trace_id_of` pulls out its trace id |
| HTTP shape | `FISH_TTS_PATH`, `FISH_ASR_PATH`, `FISH_RETRY_ATTEMPTS`, `parse_fish_error`, `parse_asr_body`, `retry_after_s`, `fish_request_id`, `should_retry_fish_status`, `fish_attempt_exhausted`, `fish_backoff_s`, `bearer` | Retry 429 and 5xx, up to `FISH_RETRY_ATTEMPTS` (5) tries in all. Backoff is exponential with jitter and honors `Retry-After`. `retry_after_s` is the one parser for that header and drops negative, non-finite and absurd values. `fish_request_id` reads Fish's request id from the body or `x-request-id` as one short line. `parse_fish_error(status, body, headers)` returns a `FishErrorBody` with the message and, when Fish sent them, its error `code` and that request id. `bearer` always prefixes `Bearer ` |
| Errors | `FishHttpError` and its subclasses `FishAuthError`, `FishRateLimitError`, `FishUpstreamError`, `FishTimeoutError` | `FishHttpError(status, message)` returns the matching class, so callers catch by type instead of comparing status numbers. `for_unreachable()`, `for_timeout()`, `for_non_json()` and `for_non_object()` build the fixed 502 and 504 errors; an app picks `for_timeout()` or `for_unreachable()` for a transport failure, since only it knows its HTTP library. `.retryable` is true for 429 and 5xx, and `.retry_after` carries Fish's hint |
| Types | `FishLatency`, `AudioFormat`, `AsrFormat`, `AsrModel`, `TtsModel`, `AsrBody`, `AsrSegment`, `AsrWord`, `OpenAIErrorBody`, `OpenAIErrorDetail`, `FishErrorBody` | Closed value sets and the JSON shapes the kit reads and builds, so callers type against them instead of `str` and `dict[str, Any]` |
| Captions | `CaptionCue`, `format_as_srt`, `format_as_vtt` | Timed text to SubRip or WebVTT |
| Timing | `elapsed_ms`, `MS_PER_S` | Milliseconds since a `time.perf_counter` reading. The record of a voice turn's times, `LatencySnapshot`, lives in voice (`fish_audio_suite_voice.session.latency`), which is its only user |

Docstrings on those functions are the contract, and the ones with an Examples section are run as doctests (`pytest --doctest-modules packages/kit/src`).

`kit.__version__` is the installed version.

## License

[MIT](../../LICENSE)
