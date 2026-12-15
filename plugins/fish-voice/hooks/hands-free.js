// The hands-free mod of the fish-voice plugin.
//
// It runs inside Claude Code and talks to the plugin's voice daemon over localhost HTTP:
//   - turn.step      speaks Claude's text as it streams (speak_mode "all"), sentence by sentence
//   - utterances     the daemon's heard-speech events become prompts, with no tool call
//   - barge-in       talking over Claude stops the audio, and "stop", "wait", "actually ..." end the turn
//   - band + status  idle, listening, speaking or muted, the partial transcript, Mute and Stop
//                    (offline: a note on what starts the daemon, and no buttons)
//   - keys, /fish    toggle-to-talk and stop keys, and instant commands
//
// Nothing here waits on the network inside Claude's stream: text goes out through a queue that
// is drained in the background. A mod's fetch returns only when the body is complete, so events
// come from the daemon's long-poll route, one request at a time, on a timer.

import { createSpeaker } from './lib/speech.js'
import { judge, shouldAbort } from './lib/phrases.js'
import { keyMatcher } from './lib/keys.js'
import { parseState, stateDir, STATE_FILENAME } from './lib/daemon.js'

const TICK_MS = 250
const POLL_S = 20
const POLL_TIMEOUT_MS = 30_000
const QUICK_MS = 3_000
const RETRY_FIRST_MS = 1_000
const RETRY_MAX_MS = 30_000
const ATTACH_EVERY_MS = 60_000
const MAX_ALIASES = 8
const MAX_PENDING = 20
const KEY_SITES = ['Prompt', 'AbovePrompt']
const REFUSED = [
  'the session was stopped and nobody has sent input since',
  'was removed from the queue before it ran',
]
// Where a prompt the user sent comes from: Enter at the prompt, or a Remote Control client.
const USER_ORIGINS = ['composer', 'bridge']
const SPEAK_MODES = ['all', 'final', 'off']
// Marks a prompt as the user's speech. Claude sees only the text of a prompt, not where it came
// from, so without this it cannot tell a transcript from typing.
const VOICE_TAG = '[voice] '
const BARGE_IN_MODES = ['stop-audio', 'abort-turn']
const NOT_RUNNING =
  'The voice daemon is not running. It starts again with your next message, or ask Claude to say something.'
const USAGE = 'Usage: /fish on | off | mute | unmute | talk | stop | status | voice <id> | listen [always-on|toggle] | quit'

// Settings from the plugin's userConfig, set by register().
const cfg = {
  speakMode: 'all',
  bargeIn: 'stop-audio',
  talkKey: 'meta+h',
  stopKey: 'meta+k',
  listenMode: null, // null leaves the mode to the daemon
}

// Everything the mod knows at run time. A reload of the module starts it afresh.
const S = {
  sessionId: null,
  // Ids this process's conversation took later (a /resume or /clear): hooks name the one in use,
  // while the mod and the MCP server keep the first, so the daemon is told they are this mod.
  aliases: [],
  enabled: true, // /fish on and off
  daemon: null, // { port, token } while its state file is trusted
  online: false,
  everOnline: false,
  failures: 0,
  retryAt: 0,
  attachedAt: 0,
  isTicking: false,
  cursor: 0,
  // What the daemon is doing
  voiceState: 'idle',
  muted: false,
  armed: false,
  listenMode: 'toggle', // as the daemon last said
  partial: '',
  // Claude's side
  turnId: null,
  hushedTurn: null, // a stop key or command ended the speech of this turn
  abortedTurn: null, // $.turn.abort was called for this turn
  codeNotedTurn: null,
  step: null, // the speech of the model request that is streaming
  // Words heard and not yet in the conversation
  pending: [],
  lockout: false, // the session refuses plugin work until the user types
  isFlushing: false,
  lastStatus: undefined,
}

// -- pure helpers ----------------------------------------------------------------------------

function oneOf(value, allowed, fallback) {
  return allowed.includes(value) ? value : fallback
}

function configure(options) {
  cfg.speakMode = oneOf(options.speak_mode, SPEAK_MODES, 'all')
  cfg.bargeIn = oneOf(options.barge_in, BARGE_IN_MODES, 'stop-audio')
  if (typeof options.talk_key === 'string') cfg.talkKey = options.talk_key
  if (typeof options.stop_key === 'string') cfg.stopKey = options.stop_key
  // Only always-on is applied to a running daemon: toggle is the default, so it cannot tell a
  // choice from a setting left alone, and a daemon started always-on by hand keeps its mode.
  cfg.listenMode = options.listen_mode === 'always-on' ? 'always-on' : null
}

function refusalOf(result, error) {
  const text = error === undefined ? String(result?.drop ?? '') : String(error?.message ?? error)
  return REFUSED.some(reason => text.includes(reason))
}

function wantsStreaming(turnId) {
  return cfg.speakMode === 'all' && S.enabled && S.online && S.hushedTurn !== turnId
}

function statusText() {
  if (!S.enabled) return undefined
  if (S.lockout) return 'type anything to resume voice'
  if (!S.online) return undefined // the band says offline; one place is enough
  if (S.muted) return 'voice muted'
  if (S.voiceState === 'listening') return S.partial ? 'listening: ' + S.partial : 'listening'
  if (S.voiceState === 'speaking') return 'speaking'
  return undefined
}

function bandWord() {
  if (!S.online) return 'offline'
  if (S.muted) return 'muted'
  return S.voiceState === 'muted' ? 'muted' : S.voiceState
}

// -- the daemon -------------------------------------------------------------------------------

// One request to the daemon. Rejects when it cannot be reached; resolves with the status and the
// parsed body (null when it is not JSON) otherwise.
async function call($, method, path, body, timeoutMs) {
  const daemon = S.daemon
  if (daemon === null) throw new Error('the voice daemon is not connected')
  const response = await $.http.fetch('http://127.0.0.1:' + daemon.port + path, {
    method,
    headers: { authorization: 'Bearer ' + daemon.token, 'content-type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
    timeoutMs: timeoutMs ?? QUICK_MS,
  })
  let json = null
  try {
    json = JSON.parse(response.text)
  } catch {
    json = null
  }
  return { ok: response.ok, status: response.status, json }
}

async function findDaemon($) {
  const dir = stateDir({
    XDG_RUNTIME_DIR: await $.env.get('XDG_RUNTIME_DIR'),
    XDG_STATE_HOME: await $.env.get('XDG_STATE_HOME'),
    LOCALAPPDATA: await $.env.get('LOCALAPPDATA'),
    OS: await $.env.get('OS'),
    HOME: await $.env.get('HOME'),
    USERPROFILE: await $.env.get('USERPROFILE'),
  })
  if (dir === null) return null
  // The daemon makes the folder private (mode 0700). A mod cannot read the mode, but it can
  // refuse a folder that is a link, which whoever could change it might point elsewhere.
  const info = await $.fs.stat(dir)
  if (info.kind !== 'dir' || info.isLink) return null
  const separator = dir.includes('\\') ? '\\' : '/'
  return parseState(await $.fs.read(dir + separator + STATE_FILENAME))
}

function applyStatus(status) {
  S.voiceState = status.state ?? 'idle'
  S.muted = status.muted === true
  S.armed = status.armed === true
  S.listenMode = status.listen_mode ?? S.listenMode
}

// Say a mod is attached, so the MCP speak tool and the end-of-turn reading do not repeat
// what turn.step already speaks. The daemon forgets the note after two minutes.
async function attach($, now) {
  S.attachedAt = now
  const body = { session: S.sessionId, attached: true, speak_mode: cfg.speakMode }
  if (S.aliases.length > 0) body.aliases = S.aliases
  await call($, 'POST', '/v1/mod', body)
}

// Remember an id the conversation took, the newest last and at most a few, and tell the daemon.
function addAlias($, id) {
  if (typeof id !== 'string' || id === '' || id === S.sessionId || S.aliases.includes(id)) return
  S.aliases = [...S.aliases, id].slice(-MAX_ALIASES)
  if (S.online) void attach($, S.attachedAt).catch(() => {})
}

async function connect($, now) {
  S.daemon = await findDaemon($)
  if (S.daemon === null) throw new Error('no daemon state file')
  const status = await call($, 'GET', '/v1/status')
  if (!status.ok) throw new Error('the daemon refused the status request')
  applyStatus(status.json)
  // An always-on setting (or the last /fish listen) wins over the mode the daemon started in, so
  // it applies without restarting the daemon.
  if (cfg.listenMode !== null && S.listenMode !== cfg.listenMode) {
    const switched = await call($, 'POST', '/v1/listen-mode', { mode: cfg.listenMode })
    if (switched.ok) {
      S.listenMode = switched.json.listen_mode
      S.armed = switched.json.armed === true
    } else {
      // An older daemon has no /v1/listen-mode: keep its mode rather than never connecting.
      $.ui.log('fish-voice: the daemon kept its listening mode (' + String(switched.json?.message ?? switched.status) + ')')
    }
  }
  const start = await call($, 'GET', '/v1/events/poll')
  if (!start.ok) throw new Error('the daemon has no event polling')
  S.cursor = start.json.seq
  await call($, 'POST', '/v1/floor', { session: S.sessionId })
  await attach($, now)
  // In always-on mode the daemon listens in a loop that has to be started once.
  if (S.listenMode === 'always-on' && !S.armed) {
    const armed = await call($, 'POST', '/v1/arm', {})
    S.armed = armed.json?.armed === true
  }
  S.online = true
  S.everOnline = true
  S.failures = 0
}

function goOffline($, now, error) {
  const wasOnline = S.online
  S.online = false
  S.daemon = null
  S.failures += 1
  S.retryAt = now + Math.min(RETRY_MAX_MS, RETRY_FIRST_MS * 2 ** (S.failures - 1))
  S.voiceState = 'idle'
  S.partial = ''
  if (wasOnline) $.ui.log('fish-voice: lost the voice daemon (' + String(error?.message ?? error) + ')')
  show($)
}

async function pollOnce($, now) {
  if (now - S.attachedAt >= ATTACH_EVERY_MS) void attach($, now).catch(() => {})
  const reply = await call(
    $,
    'GET',
    '/v1/events/poll?after=' + S.cursor + '&timeout_s=' + POLL_S,
    undefined,
    POLL_TIMEOUT_MS,
  )
  if (!reply.ok) throw new Error('the daemon answered ' + reply.status)
  const { events, seq, lost } = reply.json
  // A daemon that restarted counts from 1 again.
  S.cursor = seq
  if (lost > 0 || events.some(event => event.type === 'overflow')) {
    const status = await call($, 'GET', '/v1/status')
    if (status.ok) applyStatus(status.json)
  }
  for (const event of events) handleEvent($, event)
  show($)
}

// One step of the background loop: connect (with backoff) or wait for events.
async function tick($) {
  if (S.isTicking || !S.enabled || S.sessionId === null) return
  S.isTicking = true
  let now = 0
  try {
    now = await $.clock.now()
    if (S.online) await pollOnce($, now)
    else if (now >= S.retryAt) {
      await connect($, now)
      show($)
    }
  } catch (error) {
    goOffline($, now, error)
  } finally {
    S.isTicking = false
  }
}

// -- what the user sees -----------------------------------------------------------------------

// Redraw the band and mirror the state on the status line, which stays visible when the user
// collapses the band.
function show($) {
  $.ui.invalidate('ui.render')
  const text = statusText()
  if (text !== S.lastStatus) {
    S.lastStatus = text
    $.ui.status(text)
  }
}

async function postQuiet($, path, body) {
  try {
    return await call($, 'POST', path, body)
  } catch {
    return null
  }
}

async function toggleTalk($) {
  if (!S.enabled) {
    $.ui.toast('Hands-free voice is off. Run /fish on.')
    return
  }
  if (!S.online) {
    $.ui.toast('The voice daemon is not running. Run /fish-voice:setup.')
    return
  }
  if (S.muted) {
    $.ui.toast('The microphone is muted. Run /fish unmute.')
    return
  }
  // Pressing the key while Claude speaks cuts the speech off first, then opens the mic.
  if (S.voiceState === 'speaking') await postQuiet($, '/v1/stop', stopBody())
  const reply = await postQuiet($, '/v1/arm', {})
  if (reply === null) return
  if (!reply.ok) $.ui.toast(String(reply.json?.message ?? 'The daemon refused to listen'))
  else {
    S.armed = reply.json.armed === true
    show($)
  }
}

// Stop this session's speech and listening, and nobody else's: another session may have speech
// queued. Without a session id yet there is nothing of ours to name, so everything stops.
function stopBody() {
  return S.sessionId === null ? {} : { session: S.sessionId }
}

async function stopVoice($) {
  S.hushedTurn = S.turnId
  S.partial = ''
  await postQuiet($, '/v1/stop', stopBody())
  show($)
}

async function setMuted($, muted) {
  const reply = await postQuiet($, '/v1/mute', { muted })
  if (reply === null) return NOT_RUNNING
  if (!reply.ok) return String(reply.json?.message ?? 'The daemon refused that.')
  S.muted = reply.json.muted === true
  show($)
  return null
}

// -- speaking Claude's text -------------------------------------------------------------------

function beginStep($, e) {
  const speaker = createSpeaker({
    onScreenNote: () => {
      if (S.codeNotedTurn === e.turnId) return null
      S.codeNotedTurn = e.turnId
      return 'The details are on screen.'
    },
  })
  return { id: e.turnId + ':' + e.index, speaker, outbox: [], isSending: false, isEnded: false, isSent: false, isDead: false }
}

function isTurnAbort(error) {
  return /\bturn-abort\b/.test(String(error?.message ?? error))
}

// Send what is waiting, in order, one request at a time, and never make the stream wait.
async function drain($, step) {
  try {
    while (!step.isDead && (step.outbox.length > 0 || (step.isEnded && !step.isSent))) {
      const text = step.outbox.length > 0 ? step.outbox.join(' ') + ' ' : ''
      step.outbox = []
      const end = step.isEnded
      const reply = await call($, 'POST', '/v1/speak/stream', { session: S.sessionId, stream: step.id, text, end }, 5_000)
      if (!reply.ok) {
        step.isDead = true
        $.ui.log('fish-voice: the daemon would not speak this reply (' + String(reply.json?.message ?? reply.status) + ')')
      } else if (reply.json?.active === false) step.isDead = true
      else if (end) step.isSent = true
    }
  } catch (error) {
    step.isDead = true
    // Ending the turn cancels the calls its stream made: the daemon is still there.
    if (!isTurnAbort(error)) goOffline($, await $.clock.now(), error)
  } finally {
    step.isSending = false
  }
}

function pushPieces($, step, pieces) {
  if (pieces.length > 0) step.outbox.push(...pieces)
  if (!step.isSending && !step.isDead) {
    step.isSending = true
    void drain($, step)
  }
}

function feedStep($, e, step, text) {
  if (step.isEnded || step.isDead || S.hushedTurn === e.turnId) return
  pushPieces($, step, step.speaker.feed(text))
}

function endStep($, e, step) {
  if (step.isEnded) return
  step.isEnded = true
  // A stop drops what is waiting but still closes the stream: a piece already on its way when
  // the stop came may have opened it, and an open stream holds the speaker until it idles out.
  const isHushed = S.hushedTurn === e.turnId
  if (isHushed) step.outbox = []
  pushPieces($, step, isHushed ? [] : step.speaker.finish())
}

// -- words from the user ----------------------------------------------------------------------

// Put what the user said into the conversation, tagged as speech: as their own prompt when
// Claude is idle, or into the running turn when Claude is working. A refused or dropped submit
// is kept, untagged, and tagged again when it is sent.
async function deliver($, text) {
  if (S.lockout) {
    keep($, text)
    return
  }
  const isBusy = S.turnId !== null
  let result
  let failure
  try {
    const tagged = VOICE_TAG + text
    result = await $.prompt.submit(isBusy ? { text: tagged, wait: false } : { text: tagged, asUser: true })
  } catch (error) {
    failure = error
  }
  if (refusalOf(result, failure)) {
    keep($, text)
    S.lockout = true
    show($)
  } else if (failure !== undefined || result?.drop !== undefined) {
    // A hook's refusal or a host's limit: not retried, but not lost without a word either.
    const reason = failure !== undefined ? String(failure?.message ?? failure) : String(result.drop)
    $.ui.log('fish-voice: could not send what you said (' + reason + ')')
  }
}

function keep($, text) {
  if (S.pending.length < MAX_PENDING) S.pending.push(text)
  else $.ui.log('fish-voice: too much is waiting to be sent, so this was dropped: ' + text)
}

async function flushPending($) {
  if (S.isFlushing || S.pending.length === 0 || S.lockout) return
  S.isFlushing = true
  const text = S.pending.join(' ')
  S.pending = []
  try {
    await deliver($, text)
  } finally {
    S.isFlushing = false
  }
}

async function abortTurn($, turnId) {
  if (S.abortedTurn === turnId) return
  S.abortedTurn = turnId
  try {
    await $.turn.abort({ turnId })
  } catch (error) {
    $.ui.log('fish-voice: could not stop the turn (' + String(error?.message ?? error) + ')')
  }
}

// What the user said, heard in the background. While Claude works, a stop phrase or a change of
// task ends the turn; anything else joins it. Only a stop phrase on its own sends nothing.
async function onUtterance($, event) {
  const text = String(event.text ?? '').trim()
  S.partial = ''
  if (text === '' || !S.enabled) return
  const turnId = S.turnId
  const isBargeIn = event.barge_in === true
  if (turnId !== null && shouldAbort(text, { isBargeIn, bargeIn: cfg.bargeIn })) {
    await abortTurn($, turnId)
    if (judge(text).isOnlyStop) {
      show($)
      return
    }
    // The turn is over: the words start the next one.
    S.turnId = null
  }
  await deliver($, text)
}

// The user talked over the speech. The daemon has cut the audio. With barge_in "abort-turn"
// the turn ends now; otherwise the words decide, when they arrive as an utterance.
async function onBargeIn($) {
  S.partial = ''
  if (cfg.bargeIn === 'abort-turn' && S.turnId !== null) await abortTurn($, S.turnId)
  show($)
}

function handleEvent($, event) {
  switch (event.type) {
    case 'state':
      S.voiceState = event.state
      if (event.state !== 'listening') S.partial = ''
      break
    case 'muted':
      S.muted = event.muted === true
      break
    case 'armed':
      S.armed = event.armed === true
      break
    case 'listen_mode':
      S.listenMode = event.listen_mode ?? S.listenMode
      break
    case 'interim':
      S.partial = String(event.text ?? '')
      break
    case 'utterance':
      if (event.session === S.sessionId) void onUtterance($, event)
      break
    case 'barge_in':
      if (event.session === S.sessionId) void onBargeIn($)
      break
    case 'error':
      if (event.fatal === true) $.ui.toast('Voice: ' + String(event.message ?? event.code))
      break
    default:
      break
  }
}

// -- /fish -------------------------------------------------------------------------------------

function describe() {
  const parts = [S.online ? 'voice daemon connected' : 'voice daemon not connected']
  if (!S.enabled) parts.push('hands-free off')
  else parts.push('speaking: ' + cfg.speakMode, 'barge-in: ' + cfg.bargeIn)
  if (S.muted) parts.push('muted')
  parts.push(bandWord())
  if (S.lockout) parts.push('waiting for you to type')
  return parts.join(', ')
}

const LISTEN_ALIASES = { always: 'always-on', 'always-on': 'always-on', toggle: 'toggle' }

// /fish listen [always-on|toggle]: report the mode, or switch it in the running daemon. Always-on
// starts listening right away, as it does when the mod connects.
async function setListenMode($, word) {
  if (word === '') return 'Listening mode: ' + S.listenMode + '.'
  const mode = LISTEN_ALIASES[word]
  if (mode === undefined) return 'Usage: /fish listen always-on | toggle'
  const reply = await postQuiet($, '/v1/listen-mode', { mode })
  if (reply === null) return NOT_RUNNING
  if (!reply.ok) return String(reply.json?.message ?? 'The daemon refused that mode.')
  S.listenMode = reply.json.listen_mode
  S.armed = reply.json.armed === true
  // Keep it for this session, so a reconnect does not put the plugin setting back.
  cfg.listenMode = S.listenMode
  if (mode === 'always-on' && !S.armed && !S.muted) {
    const armed = await postQuiet($, '/v1/arm', {})
    S.armed = armed?.ok === true && armed.json.armed === true
    if (!S.armed) {
      show($)
      return 'Always-on is set, but listening did not start: ' + String(armed?.json?.message ?? 'the daemon did not answer') + '. Run /fish talk to try again.'
    }
  }
  show($)
  return mode === 'always-on'
    ? 'Always listening' + (S.muted ? ' (muted: run /fish unmute).' : '.')
    : 'Listening on demand: press ' + cfg.talkKey + ' or run /fish talk.'
}

// /fish quit: stop the daemon itself. The next message (through its hook) or voice tool call
// starts it again with the current settings, and the mod reconnects to it on its own.
async function quitDaemon($) {
  // After /fish off the mod forgets the daemon, but it may still be running.
  if (S.daemon === null) S.daemon = await findDaemon($).catch(() => null)
  const reply = await postQuiet($, '/v1/shutdown', {})
  if (reply === null || !reply.ok) {
    if (!S.online) S.daemon = null
    return reply === null ? NOT_RUNNING : String(reply.json?.message ?? 'The daemon refused to stop.')
  }
  S.online = false
  S.daemon = null
  S.armed = false
  S.voiceState = 'idle'
  S.partial = ''
  S.failures = 0
  S.retryAt = 0
  show($)
  return 'Stopped the voice daemon. It starts again with your next message or voice tool call.'
}

async function runFish($, args) {
  const [word, ...rest] = args.trim().split(/\s+/)
  switch (word) {
    case 'on':
      S.enabled = true
      S.retryAt = 0
      S.failures = 0
      // A command cannot start the daemon: the next message's hook does.
      return S.online
        ? 'Hands-free voice is on.'
        : 'Hands-free voice is on. If the voice daemon is off, it starts with your next message.'
    case 'off':
      S.enabled = false
      S.online = false
      await postQuiet($, '/v1/stop', stopBody())
      await postQuiet($, '/v1/disarm', {})
      await postQuiet($, '/v1/mod', { session: S.sessionId, attached: false })
      S.daemon = null
      show($)
      return 'Hands-free voice is off. The voice tools still work.'
    case 'mute':
      return (await setMuted($, true)) ?? 'Microphone muted.'
    case 'unmute':
      return (await setMuted($, false)) ?? 'Microphone on.'
    case 'talk':
      await toggleTalk($)
      return 'Toggled the microphone.'
    case 'stop':
      await stopVoice($)
      return 'Stopped speaking.'
    case 'voice': {
      const id = rest.join(' ')
      if (id === '') return USAGE
      const reply = await postQuiet($, '/v1/voice', { voice_id: id })
      if (reply === null) return NOT_RUNNING
      return reply.ok ? 'Voice is now ' + reply.json.voice_id + '.' : String(reply.json?.message ?? 'The daemon refused that voice.')
    }
    case 'listen':
      return setListenMode($, rest.join(' '))
    case 'quit':
      return quitDaemon($)
    case '':
    case 'status':
      return describe()
    default:
      return USAGE
  }
}

// -- the mod ----------------------------------------------------------------------------------

export function register(on, options) {
  configure(options ?? {})

  on('session.start', async ($, e, next) => {
    // A -p run or the SDK has no screen to draw on and no one at the keys.
    if (e.surface === null || e.isInteractive === false) return next(e)
    S.sessionId = await $.session.id()
    $.clock.every(TICK_MS, () => tick($))
    for (const spec of [cfg.talkKey, cfg.stopKey]) {
      if (spec.trim() !== '' && keyMatcher(spec) === null) {
        $.ui.log('fish-voice: the key "' + spec + '" is not used: it needs ctrl or meta, or is F1 to F24')
      }
    }
    try {
      // Last, because a taken name makes this call throw and ends the hook.
      await $.command.register({
        name: 'fish',
        description: 'Hands-free voice: on, off, mute, unmute, talk, stop, status, voice <id>, listen, quit',
        argumentHint: 'on|off|mute|unmute|talk|stop|status|voice <id>|listen [always-on|toggle]|quit',
        immediate: true,
      })
    } catch (error) {
      $.ui.log('fish-voice: could not add /fish (' + String(error?.message ?? error) + ')')
    }
    return next(e)
  })

  on('session.end', async ($, e, next) => {
    if (S.online && e.reason !== 'clear') {
      // Short: the session is ending. The daemon forgets a mod that never says goodbye anyway.
      await call($, 'POST', '/v1/mod', { session: S.sessionId, attached: false }, 800).catch(() => {})
    }
    return next(e)
  })

  // A /resume or /clear binds another conversation to this process. Its hooks then name that
  // conversation's id, so the daemon learns it stands for this mod.
  // What next(e) settles to goes up as it is: a refused or dismissed swap is not this mod's.
  on('session.load', async ($, e, next) => {
    const result = await next(e)
    if (result?.id !== undefined) addAlias($, result.id)
    return result
  })

  on('command.run', { command: 'fish' }, async ($, e) => ({ text: await runFish($, e.args) }))

  // Claude is working: remember which turn, so a spoken interruption knows what to end.
  on('turn.start', async ($, e, next) => {
    if (e.agentId === undefined) {
      S.turnId = e.turnId
      show($)
      // Words kept after an Esc join the turn the user's typing started.
      if (S.pending.length > 0 && !S.lockout) void flushPending($)
    }
    return next(e)
  })

  on('turn.complete', async ($, e, next) => {
    if (e.agentId === undefined) {
      // A turn ended by voice may complete after the next one started.
      if (S.turnId === e.turnId) S.turnId = null
      show($)
      void flushPending($)
    }
    return next(e)
  })

  // The user typed (or sent from another client): they hold the floor, and voice may resume.
  // A notification, a peer or a schedule is not the user's input, and lifts no lockout. The
  // session id stays the first one, as the MCP server keeps its own across a /clear, so the
  // daemon's mod note and the floor keep naming the session the MCP tools speak for.
  on('prompt.submit', async ($, e, next) => {
    if (USER_ORIGINS.includes(e.origin?.kind) && S.sessionId !== null) {
      S.lockout = false
      if (S.online) void postQuiet($, '/v1/floor', { session: S.sessionId })
      show($)
    }
    return next(e)
  }).catch(async ($, e, next) => next(e))

  // Speak Claude's text while it streams. Subagents' requests are left alone.
  on('turn.step', async function* ($, e, next) {
    if (e.agentId !== undefined || !wantsStreaming(e.turnId)) return yield* next(e)
    const step = beginStep($, e)
    S.step = step
    const source = next(e)
    let isDone = false
    try {
      for (;;) {
        const piece = await source.next()
        if (piece.done) {
          isDone = true
          endStep($, e, step)
          return piece.value
        }
        if (piece.value.kind === 'text') feedStep($, e, step, piece.value.text)
        else if (piece.value.kind === 'stop') endStep($, e, step)
        yield piece.value
      }
    } finally {
      if (!isDone) {
        endStep($, e, step)
        await source.return?.(undefined)
      }
      if (S.step === step) S.step = null
    }
  })

  const talk = keyMatcher(cfg.talkKey)
  const stop = keyMatcher(cfg.stopKey)
  if (talk !== null) {
    on('ui.key', { component: KEY_SITES, ...talk }, async ($, e, next) => {
      // The hook has 50 ms: start the request and take the key at once.
      void toggleTalk($)
      return {}
    })
  }
  if (stop !== null && JSON.stringify(stop) !== JSON.stringify(talk)) {
    on('ui.key', { component: KEY_SITES, ...stop }, async ($, e, next) => {
      void stopVoice($)
      return {}
    })
  }

  // The band above the prompt: state, what is being heard, and two buttons.
  on('ui.render', { component: 'AbovePrompt' }, async ($, e, next) => {
    if (!S.enabled || (!S.online && !S.everOnline)) return next(e)
    const { Box, Text, Button } = $.ui.resolve(e)
    const word = bandWord()
    const children = [
      Text({ bold: true, color: S.muted ? 'warning' : undefined, children: ['voice ' + word] }),
    ]
    if (S.partial !== '') {
      children.push(Text({ dimColor: true, wrap: 'truncate-end', children: ['"' + S.partial + '"'] }))
    }
    if (S.lockout) children.push(Text({ color: 'warning', children: ['type anything to resume voice'] }))
    // Offline the buttons would do nothing. A mod cannot start the daemon, so say what does.
    if (!S.online) {
      children.push(Text({ dimColor: true, children: ['starts with your next message'] }))
      return Box({ flexDirection: 'row', columnGap: 2, children })
    }
    children.push(
      Button({
        key: 'mute',
        label: S.muted ? 'Unmute' : 'Mute',
        onPress: () => {
          void setMuted($, !S.muted)
        },
      }),
      Button({
        key: 'stop',
        label: 'Stop',
        onPress: () => {
          void stopVoice($)
        },
      }),
    )
    return Box({ flexDirection: 'row', columnGap: 2, children })
  })
}
