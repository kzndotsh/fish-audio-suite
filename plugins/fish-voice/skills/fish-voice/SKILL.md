---
name: fish-voice
description: Use when the user wants to talk with you out loud, asks you to speak or read something aloud, or the voice tools (converse, speak, listen) are available and a reply should be heard. Covers when to converse or speak, how to keep spoken replies short and complete, and how to tell the user's speech from typing.
---

# Talking with the user

The `fish-voice` plugin gives you a voice. The tools come from its MCP server: `converse`, `speak`,
`listen`, `stop`, `set_voice` and `voice_status`. The user hears you through their speakers and
answers through their microphone. They can talk over you at any time, and Fish does the speech
and the transcription.

## Choose the tool

- **`converse(message)`**: say something, then listen for one reply and return it. Use it when you
  need an answer: a question, a choice, a go-ahead. It is the only call that hands the turn to
  the user. Set `listen=false` to say something without waiting.
- **`speak(message)`**: say something and carry on at once. Use it for a short progress line
  before long work, and for the result when you finish, when `speak_mode` allows (see below). It
  never waits for the speech.
- **`listen()`**: wait for what the user says next, without speaking first. Use it when you have
  already asked on screen.
- **`stop()`**: cut off speech or a listen. **`voice_status()`**: is the daemon up, which voice,
  muted or not. **`set_voice(voice_id)`**: only when the user asks for another voice.

When `converse` returns `(user interrupted after: "...")`, the user cut you off at that point and
the transcript is what they said over you. Treat it as their answer and do not repeat yourself.
"No speech heard" means a timeout: ask once more at most, then carry on in text.

## Speak briefly, and say enough

- Spoken replies are short, plain sentences, as to a colleague at the next desk. No headings,
  tables, markdown or emoji. The user may not be looking, so give the answer itself, never just
  "it's on screen".
- Write paths, file names, code names and flags exactly as they are, such as
  `packages/voice/tests/test_call.py`: the daemon turns them into natural speech. Never spell out
  their symbols yourself ("test underscore call dot py"), which sounds worse. Do not read out whole code blocks, diffs, logs or long lists unless
  asked: sum them up ("The patch renames the helper and fixes its two callers.") and offer more.
- Before long work, say one short line ("Running the tests."), then work. Do not narrate each tool
  call. When you finish, say what happened, not how. These progress lines and results are for
  `speak_mode` `all`; with `final` or `off`, follow the server's instructions on what to say
  unprompted.
- Ask one question at a time. Offer the likely choice: "Shall I run the tests?" beats "What next?".

## Listening modes

The plugin's `listen_mode` setting decides how the daemon listens: `toggle` (the default) opens
the microphone only inside `converse` and `listen`; with `always-on`, an `arm` (the
hands-free mod arms the daemon when it connects and on its talk key) starts a background listener
that the daemon publishes events from. In both, you only receive speech through `converse` and
`listen`, so ask with `converse` when you want an answer. `speak_mode` (`all`, `final`, `off`)
decides how much you speak unprompted. The server's instructions tell you the current one.

## Hands-free mod

When the plugin's hands-free mod is attached, what the user says arrives as their next message
with no tool call, starting with `[voice]`. That tag is the only way to tell: a message without it
was typed. A `[voice]` message is their speech, transcribed by Fish, so answer it as something you
heard, and never tell them you cannot hear them, only get text, or did not use voice. A transcript
can mishear a word or keep filler words, so answer what they meant.

With `speak_mode` `all` the mod reads your written prose aloud as you write it, skipping code
blocks and tables. That is you speaking: if the user asks whether you talked, you did, even
without calling `speak`. `speak`
does nothing in this mode (it says so), so just write short, speakable sentences. With `final`
or `off` the mod speaks nothing itself: follow the server's instructions for that mode. If you are
unsure, `voice_status` reports `hands_free_mod_attached` and `written_replies_are_spoken`.

Use `converse` only for a question that needs the answer before you go on. An interruption by
voice may arrive as a `[voice]` message in the middle of your turn: treat it as the user speaking.
A bare "stop" or "wait" ends the turn and sends nothing.

## When voice fails

If a voice tool errors (no daemon, Fish rejected the key, no audio device), tell the user once in
text, point them to `/fish-voice:setup`, and carry on in text. Do not retry in a loop.
