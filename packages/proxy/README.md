# fish-audio-suite-proxy

OpenAI-compatible speech and transcription in front of [Fish Audio](https://fish.audio).

Part of [fish-audio-suite](../../README.md). Unofficial.

| Method | Path | Returns |
| --- | --- | --- |
| `GET` | `/health` | Process up and the settings in effect. Works with `FISH_API_KEY` unset |
| `GET` | `/v1/models` | OpenAI model list |
| `POST` | `/v1/audio/speech` | Audio bytes |
| `POST` | `/v1/audio/transcriptions` | JSON, or an `srt` / `vtt` file |

Default bind is `127.0.0.1:8849`. One worker. With `FISH_PROXY_API_KEYS` set, every route except `/health` needs one of the keys as a Bearer token. Fish 429 and 5xx are retried. Other 4xx are returned as-is.

**Security.** With no `FISH_PROXY_API_KEYS`, the proxy accepts any client. Anyone who can reach the port spends your Fish credits. Keep the default loopback bind, or set `FISH_PROXY_API_KEYS` before you listen on another address. The proxy logs a warning at startup when it does not. If `FISH_PROXY_API_KEYS` is set but holds no key (for example `" , "`), the proxy refuses to start instead of silently running without auth. Unset it, or leave it empty, to run without client auth. A `FISH_BASE` that is plain `http` to a non-loopback host also logs a warning, because the Fish key would travel in cleartext.

## Quick start

```bash
export FISH_API_KEY=...
uv run --package fish-audio-suite-proxy fish-audio-suite-proxy
curl -s http://127.0.0.1:8849/health
```

```bash
curl -s http://127.0.0.1:8849/v1/audio/speech \
  -H 'content-type: application/json' \
  -d '{"model":"s3-pro","voice":"YOUR_REFERENCE_ID","input":"Hello there."}' \
  --output hello.mp3
```

Speech and transcription return 503 until `FISH_API_KEY` is set, because the proxy has no key to send.

From the repository root:

```bash
docker build -t fish-audio-suite-proxy:latest .
docker run --rm -p 127.0.0.1:8849:8849 --env-file /path/to/env --stop-timeout 130 fish-audio-suite-proxy:latest
```

The image already listens on every interface inside the container. [INSTALL.md](../../docs/INSTALL.md#docker) covers Compose and the stop timeout.

## Open WebUI

Base URL `http://127.0.0.1:8849/v1`. Open WebUI rejects an empty key. Without `FISH_PROXY_API_KEYS` any non-empty string works; with it, use one of those keys. The Fish key stays on the proxy.

```bash
AUDIO_STT_ENGINE=openai
AUDIO_STT_OPENAI_API_BASE_URL=http://127.0.0.1:8849/v1
AUDIO_STT_OPENAI_API_KEY=sk-local
AUDIO_STT_MODEL=whisper-1
AUDIO_TTS_ENGINE=openai
AUDIO_TTS_OPENAI_API_BASE_URL=http://127.0.0.1:8849/v1
AUDIO_TTS_OPENAI_API_KEY=sk-local
AUDIO_TTS_MODEL=s3-pro
AUDIO_TTS_VOICE=your-fish-reference-id
```

The same fields are under Admin, Settings, Audio.

## How it works

| Client field | Fish |
| --- | --- |
| `model` `tts-1`, `tts-1-hd`, `gpt-4o-mini-tts` | The configured TTS model (`FISH_TTS_MODEL`). Add more with `FISH_PROXY_TTS_ALIASES` |
| `model` `whisper-1`, `gpt-4o-transcribe`, other ASR names | Default ASR model |
| `model` `fish-audio/s3-pro` | Prefix stripped |
| `voice` or `reference_id` | Fish reference id. A list is S2 multi-speaker |
| `response_format` `mp3`, `opus`, `wav`, `pcm`, `pcm16` | The same format. `pcm16` is PCM at 24 kHz unless `sample_rate` is set |
| `response_format` `aac`, `flac`, or anything else | 400. Fish cannot produce it, and other bytes would break the client's decoder |
| `speed` | Multiplied by `FISH_SPEED`, then clamped to 0.5–2.0. `s3-pro-free` and `s2.1-pro-free` take only `1`, so the proxy sends them that |
| `response_format=srt` or `vtt` | Caption file. Fish segments are single words, so they are grouped into phrase cues: a cue ends after a sentence end, a pause of 0.7 s or more, a speaker change, or before it passes 84 characters or 6 seconds. Punctuation and case come from the transcript, matched on its letters and digits, so a Chinese or Japanese sentence ends at its `。` and a word Fish wrote as `35` shows as the transcript's `3.5`. Speaker markers never show; a `[cue]` before a word stays with it unless `FISH_PROXY_ASR_STRIP_CUES` is on |
| Transcription `response_format` other than `json`, `text`, `verbose_json`, `srt`, `vtt` | 400, never a different format |
| `verbose_json` and word timestamps | `segments` always: the phrase cues above, each with an `id`. With `timestamp_granularities=word`, `words` lists every Fish word segment (`word`, `start`, `end`). `language` is the language name in lowercase, as OpenAI sends it (`english`), else Fish's code, else the hint sent |
| Transcription body | Multipart `file`, or JSON `input_audio` (base64, optional `data:` URI) |
| `references`, `input_references` | Decoded and sent as MessagePack. Without clips the body is JSON. In `input_references`, an audio part after the first good clip that fails to decode is skipped; a first part that fails is a 400 |
| `seed`, `use_memory_cache` | Forwarded (`on` / `off`) |
| `traceparent`, `tracestate` | Forwarded. A sampled `traceparent` is minted when the client omits one |

`GET /v1/models` lists the ids the proxy knows: the Fish ids, the TTS aliases, `whisper-1`, and the `fish-audio/` prefixed ids. The speech route also forwards any other single-token TTS model id as written, so a newer Fish model works before it is listed. Check its spelling: Fish does not refuse a name it does not know, such as `s3-pro-fre`, but serves it as `s3-pro` and bills it at that price.

Text that is only cues, `<|speaker:0|>`-style tokens or junk returns one frame of silence in the requested format. ASR `language` is omitted unless the request or `FISH_ASR_LANGUAGE` sets it.

Errors use `{error: {code, message, type}}`. A Fish body is `type: provider_error` with `metadata.provider_name: fish-audio`. `code` is always the HTTP status; when Fish sends its own error code (`transcribe-1-pro` does, such as `audio_too_long`) it is `metadata.provider_code`, and its request id (from the body or `x-request-id`) is `metadata.request_id`. The proxy logs both; quote the request id to Fish support. A missing `FISH_API_KEY` is 503. A wrong client key is 401. A body over the cap is 413.

`FISH_BASE=http://127.0.0.1:8080` targets self-hosted [fish-speech](https://github.com/fishaudio/fish-speech) (`POST /v1/tts`). Cloud stays `https://api.fish.audio`. Cloud `chunk_length` is clamped to 100–300. Self-host allows up to 1000.

### Request fields

Beyond the OpenAI fields, a speech request may set `latency`, `chunk_length`, `min_chunk_length`, `format`, `temperature`, `top_p`, `repetition_penalty`, `max_new_tokens`, `early_stop_threshold`, `condition_on_previous_chunks`, `normalize`, `normalize_loudness`, `volume`, `sample_rate`, `mp3_bitrate`, `opus_bitrate`, `quality_guard` (or `features: ["quality-guard"]`), `pronunciation_dictionary` (at most 3 dictionaries, inline or as `{id, version}` references), `language` (a BCP-47 tag such as `en` or `zh-CN`, which Fish uses to read numbers and dates; it does not change the voice), and `dialogue_only`. `s3-pro-free` and `s2.1-pro-free` take only a `volume` of 0, so the proxy sends them that. `temperature`, `top_p` and `early_stop_threshold` are clamped to 0–1, and the chunk lengths to the ranges under [Settings](#settings).

A transcription request may also set the pro-model fields, as form fields or JSON keys. They are sent to Fish only when the request resolves to `transcribe-2-pro` (the default model) or `transcribe-1-pro`, and are dropped for a custom model id set in `FISH_ASR_MODEL`. An invalid value is a 400.

| Field | Values |
| --- | --- |
| `diarize` | `auto`, `true` or `false`. With `auto` or `true`, Fish labels speakers |
| `num_speakers` | Exact speaker count, a whole number of at least 1. Not with `min_speakers` or `max_speakers` |
| `min_speakers`, `max_speakers` | Speaker count range, each at least 1, `min_speakers` no more than `max_speakers` |
| `tag_audio_events` | `true` or `false` (JSON booleans, or `1` / `0`). Fish adds cues such as `[laughter]` unless it is `false` |
| `text_format` | `written` (Fish's default: `3:30`, `20%`) or `spoken` (numbers in words, as said) |
| `verbatim` | `true` (Fish's default) keeps filler words, stutters and false starts. `false` leaves them out |
| `keyterms` | Up to 128 words or short phrases to spell as listed: repeat the form field (or `keyterms[]`) once per term, or send a JSON array or string. Blank terms are dropped and spaces collapsed. Each term is at most 50 characters and 8 words, with no comma, no `\ < > [ ] { }`, no tab, line break or other control or invisible character, and no leading `style:`, `format:`, `verbatim:`, `tags:`, `language hint:` or `glossary:`. Two terms that differ only in case or width are refused; an exact repeat is fine |

Speaker counts are hints, and none of them may be sent with `diarize=false`. `text_format`, `verbatim` and `keyterms` work on `transcribe-2-pro`; `transcribe-1-pro` ignores them. Fish may write numbers in digits even with `text_format=spoken` when key terms are sent.

### Text options

`dialogue_only` (or `FISH_TTS_DIALOGUE_ONLY`) keeps only the quoted speech from text that mixes dialogue with narration, such as fiction. It is off by default.

`FISH_TTS_MOOD_LEAD` turns a sentence that opens with a mood word (`Excited, ...`) into a cue (`[excited] ...`). `FISH_TTS_DROP_NARRATION` treats text that reads as narration as junk and returns silence. Both are off by default, because either can change ordinary sentences.

### Retries

Fish 429 and 5xx are retried until `FISH_PROXY_RETRY_ATTEMPTS` tries have been made in total, counting the first request (the default of 5 allows 4 retries), waiting longer each time with jitter and honoring `Retry-After`. A connection that never opened is retried. A read timeout is not, because Fish may already have made, and billed, the audio. The loop stops at `FISH_PROXY_RETRY_DEADLINE` seconds, or when the client disconnects. The deadline also cuts off a request that is still waiting on Fish, which then returns 504.

Transcription uses `FISH_PROXY_ASR_TIMEOUT` (900 seconds) as both its read timeout and its deadline, because Fish can work on a long recording for minutes. Speech keeps `FISH_PROXY_READ_TIMEOUT` and `FISH_PROXY_RETRY_DEADLINE`. A long recording also has to fit under `FISH_PROXY_MAX_BODY_BYTES`: an hour of 128 kbps MP3 is about 55 MiB and the default cap is 25 MiB, so raise it (for example to `67108864`, 64 MiB) to accept one.

### Fish's own compatible endpoints

Fish now serves OpenAI-compatible, OpenRouter-compatible and ElevenLabs-compatible endpoints under `https://api.fish.audio/compat`, which also cover subtitles, chat-modality audio and a realtime socket. This proxy is still the way to keep the Fish key off clients and to get this suite's cue scrubbing and phrase-style captions. Differences to know if you point a client at Fish directly:

- `response_format` defaults to `pcm`, not `mp3`; `instructions` and preset voice names (`nova`, `echo`) are a 400; `voice` is a Fish voice id.
- `whisper-1`, `gpt-4o-transcribe` and the like map to `transcribe-1`, not `transcribe-1-pro`, until Fish retires it on December 31, 2026 and serves them as `transcribe-2-pro`. A transcription's `language` field only echoes what you sent.
- WAV responses carry a placeholder header with a wrong length. Trust the byte count, or ask for MP3 or Opus.
- Synthesis defaults to `latency: "low"`; send `X-Fish-Latency: normal` for the best quality.
- `X-Fish-Model` (or `model` in `provider.options.fish-audio`) picks the speech model on synthesis, and must be an exact Fish model name such as `s3-pro`; anything else is a 400. So is a `speed` other than 1 with `s3-pro-free` or `s2.1-pro-free`. Other `provider.options.fish-audio` keys that are not TTS parameters are dropped and named in the `Fish-Ignored-Provider-Options` response header.

## Settings

Read once at startup. `GET /health` shows every setting in effect under `defaults`, except the client keys and `FISH_BASE`, and never a key. The TTS defaults are `tts_model`, `tts_format` and `tts_speed`.

| Variable | Default | Notes |
| --- | --- | --- |
| `FISH_API_KEY` | none | Speech and transcription return 503 until set |
| `FISH_BASE` | `https://api.fish.audio` | Cloud or self-hosted |
| `FISH_TTS_MODEL` | `s3-pro` | Also `s3-pro-free` at no cost under fair use, `s2.1-pro`, `s2-pro` and `drama-3` |
| `FISH_PROXY_TTS_ALIASES` | none | `alias=model,alias=model` on top of the OpenAI names |
| `FISH_ASR_MODEL` | `transcribe-2-pro` | Speaker turns, emotion and event cues, and recordings up to 60 minutes. `transcribe-1-pro` takes the same fields but ignores `text_format`, `verbatim` and `keyterms`. Fish retires `transcribe-1` on December 31, 2026, and a request that names it gets this default |
| `FISH_ASR_LANGUAGE` | omitted | A code (`en`, `yue`), a tag sent as its code (`en-US` as `en`), or an English name (`English`). `transcribe-1-pro` gets two-letter codes only; anything else is left out and Fish detects the language. A request's `language` overrides it when the model takes it; one it doesn't falls back to this setting |
| `FISH_LATENCY` | `normal` | `low`, `balanced`, `normal`. A request field `latency` overrides it. `s3-pro-free` does not offer `low`, so the proxy sends it `balanced` |
| `FISH_SPEED` | `1` | Multiplies a request's `speed`. 0.5–2.0. Ignored for `s3-pro-free` and `s2.1-pro-free`, which are always sent `1` |
| `FISH_CHUNK_LENGTH` | `200` | 100–300 on Fish's cloud, up to 1000 self-hosted. `s3-pro` chunks by itself, and ignores `temperature`, `top_p` and `repetition_penalty` |
| `FISH_MIN_CHUNK_LENGTH` | `50` | 0–100 |
| `FISH_TTS_FORMAT` | `mp3` | Format when a request names none: `mp3`, `opus`, `wav`, `pcm` or `pcm16` (24 kHz PCM, sent to Fish as `pcm`). Anything else is `mp3` |
| `FISH_MP3_BITRATE` | `128` | 64, 128, 192 |
| `FISH_QUALITY_GUARD` | off | Ask Fish for its quality guard by default. A request's `quality_guard` overrides it |
| `FISH_PROXY_ASR_STRIP_SPEAKERS` | on | Drop speaker labels such as `Speaker 1:` from the transcript. `transcribe-1-pro` labels speakers even when one person talks. `0` keeps them |
| `FISH_PROXY_ASR_STRIP_CUES` | off | Drop `[laughter]` style annotations |
| `FISH_TTS_DIALOGUE_ONLY` | off | |
| `FISH_TTS_MOOD_LEAD` | off | |
| `FISH_TTS_DROP_NARRATION` | off | |
| `FISH_PROXY_API_KEYS` | none | Comma list. Clients send one as a Bearer token. Set but without a key: the proxy will not start |
| `FISH_PROXY_MAX_BODY_BYTES` | `26214400` | 25 MiB. 0 turns the cap off. Raise it to transcribe long recordings: an hour of 128 kbps MP3 is about 55 MiB |
| `FISH_PROXY_MAX_INPUT_CHARS` | `4096` | 0 turns the cap off |
| `FISH_PROXY_LOG_TEXT` | off | Log a preview of spoken text |
| `FISH_PROXY_CONNECT_TIMEOUT` | `10` | Seconds |
| `FISH_PROXY_READ_TIMEOUT` | `120` | Seconds. Also the write timeout |
| `FISH_PROXY_POOL_TIMEOUT` | `5` | Seconds |
| `FISH_PROXY_RETRY_ATTEMPTS` | `5` | 1–10 |
| `FISH_PROXY_RETRY_DEADLINE` | `90` | Seconds. 0 means no deadline |
| `FISH_PROXY_ASR_TIMEOUT` | `900` | Seconds. Transcription only: its read and write timeout and its retry deadline, in place of the two above. `transcribe-1-pro` takes recordings up to 60 minutes and can take minutes to answer |
| `FISH_PROXY_HOST` | `127.0.0.1` | |
| `FISH_PROXY_PORT` | `8849` | |
| `FISH_PROXY_WORKERS` or `WEB_CONCURRENCY` | `1` | |
| `FISH_PROXY_KEEP_ALIVE` | `5` | Seconds |
| `FISH_PROXY_GRACEFUL_SHUTDOWN` | `120` | Seconds |
| `FISH_PROXY_LIMIT_CONCURRENCY` | `0` | Past this many open connections, new requests get 503. Unset or 0 means no cap |

## License

[MIT](../../LICENSE)
