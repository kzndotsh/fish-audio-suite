import { expect, mock, test } from 'claude-code/testing'

// The manifest requires these two; the mod never reads them.
const BASE = { fish_api_key: 'k', voice_id: 'v' }
function t(name: string, body: any, options: any = {}) {
  test(name, { options: { ...BASE, ...options } }, body)
}

const SESSION = 'sess-1'
const REFUSED = 'the session was stopped and nobody has sent input since'
const TOKEN = 'tok-5ecret'

type Call = { method: string; path: string; body: any }

// A stand-in for the daemon, behind $.http.fetch, and for what the mod reads to find it.
function world(on: any, files: { daemon?: boolean } = {}) {
  const clock = mock.clock(on)
  const calls: Call[] = []
  const events: any[] = []
  const statuses: (string | undefined)[] = []
  const submits: any[] = []
  const aborts: string[] = []
  const toasts: string[] = []
  const logs: string[] = []
  const w = {
    clock,
    calls,
    events,
    statuses,
    submits,
    aborts,
    toasts,
    logs,
    registered: [] as any[],
    netDown: false,
    status: { state: 'idle', muted: false, armed: false, listen_mode: 'toggle' } as any,
    speakActive: true,
    speakRefused: false,
    listenRefused: false,
    armRefused: false,
    muteRefused: false,
    submitResult: (_e: any): any => ({ text: 'ok' }),
    daemonUp: files.daemon !== false,
    seq: 0,
    pushed: (e: any) => events.push({ seq: ++w.seq, ...e }),
    paths: (p: string) => calls.filter(c => c.path.startsWith(p)),
  }
  on('session.start', () => ({ cwd: '/work' }))
  on('command.register', (_: any, e: any) => {
    w.registered.push(e)
    return { value: undefined }
  })
  on('turn.start', (_: any, e: any) => ({ turnId: e.turnId }))
  on('turn.complete', () => ({ text: '' }))
  on('session.end', (_: any, e: any) => ({ sessionId: e.sessionId }))
  on('session.id', () => ({ value: SESSION }))
  on('env.get', (_: any, e: any) => ({ value: e.name === 'HOME' ? '/home/u' : undefined }))
  on('fs.stat', () => ({ value: { kind: 'dir', size: 0, mtimeMs: 0, isLink: false } }))
  on('fs.read', () => {
    if (!w.daemonUp) return { deny: 'no such file' }
    return { value: JSON.stringify({ protocol: 1, port: 4321, token: TOKEN, pid: 1, started_at: 'x' }) }
  })
  on('ui.status', (_: any, e: any) => {
    statuses.push(e.text)
    return { value: undefined }
  })
  on('ui.toast', (_: any, e: any) => {
    toasts.push(e.text)
    return { value: undefined }
  })
  on('ui.log', (_: any, e: any) => {
    logs.push(e.text)
    return { value: undefined }
  })
  on('http.fetch', (_: any, e: any) => {
    if (w.netDown) return { deny: 'connection refused' }
    const url = new URL(e.url)
    const body = e.init?.body ? JSON.parse(e.init.body) : undefined
    const method = e.init?.method ?? 'GET'
    expect(e.init.headers.authorization).toBe('Bearer ' + TOKEN)
    calls.push({ method, path: url.pathname + url.search, body })
    const json = (v: any) => ({ value: { status: 200, ok: true, headers: {}, text: JSON.stringify(v) } })
    if (url.pathname === '/v1/status') return json(w.status)
    if (url.pathname === '/v1/events/poll') {
      if (!url.searchParams.has('after')) return json({ events: [], seq: w.seq, lost: 0 })
      const after = Number(url.searchParams.get('after'))
      return json({ events: events.filter(x => x.seq > after), seq: w.seq, lost: 0 })
    }
    if (url.pathname === '/v1/speak/stream' && w.speakRefused) {
      const refusal = { error: 'too_many_streams', message: 'too many speech streams are open' }
      return { value: { status: 429, ok: false, headers: {}, text: JSON.stringify(refusal) } }
    }
    if (url.pathname === '/v1/speak/stream') return json({ accepted: true, active: w.speakActive })
    if (url.pathname === '/v1/arm' && w.armRefused) {
      return { value: { status: 409, ok: false, headers: {}, text: JSON.stringify({ error: 'muted', message: 'unmute before arming' }) } }
    }
    if (url.pathname === '/v1/arm') return json({ armed: true, listen_mode: 'toggle' })
    if (url.pathname === '/v1/mute' && w.muteRefused) {
      return { value: { status: 400, ok: false, headers: {}, text: JSON.stringify({ error: 'bad_request', message: 'muted must be a boolean' }) } }
    }
    if (url.pathname === '/v1/mute') return json({ muted: body.muted })
    if (url.pathname === '/v1/listen-mode') {
      if (w.listenRefused) return { value: { status: 400, ok: false, headers: {}, text: JSON.stringify({ error: 'bad_request', message: 'mode must be one of toggle, always-on' }) } }
      w.status.listen_mode = body.mode
      return json({ listen_mode: body.mode, armed: false })
    }
    if (url.pathname === '/v1/shutdown') {
      w.daemonUp = false
      return json({ stopping: true })
    }
    if (url.pathname === '/v1/voice') return json({ voice_id: body.voice_id })
    return json({})
  })
  on('prompt.submit', (_: any, e: any) => {
    submits.push(e)
    return w.submitResult(e)
  })
  on('turn.abort', (_: any, e: any) => {
    aborts.push(e.turnId)
    return { value: undefined }
  })
  return w
}

async function startedMod($: any, w: any) {
  await $.session.start({ surface: 'terminal', isInteractive: true, cwd: '/work' })
  await w.clock.advance(250)
}

t('it finds the daemon, claims the floor and says a mod is attached', async ($, on) => {
  const w = world(on)
  await startedMod($, w)
  const floor = w.paths('/v1/floor')[0]
  expect(floor.body).toEqual({ session: SESSION })
  expect(w.paths('/v1/mod')[0].body).toEqual({ session: SESSION, attached: true, speak_mode: 'all' })
  expect(w.paths('/v1/events/poll')[0].path).toBe('/v1/events/poll')
})

t('after a resume it tells the daemon the new id stands for this mod', async ($, on) => {
  const w = world(on)
  on('session.load', (_: any, e: any) => ({ value: { id: e.id } }))
  await startedMod($, w)
  await $.session.load({ id: 'resumed-1' })
  await w.clock.advance(250)
  const last = w.paths('/v1/mod').at(-1)
  expect(last.body).toEqual({ session: SESSION, attached: true, speak_mode: 'all', aliases: ['resumed-1'] })
  // Its own id stays the session it speaks as
  expect(w.paths('/v1/speak/stream').every((c: Call) => c.body.session === SESSION)).toBe(true)
})

t('it starts the always-on loop when the daemon listens always', async ($, on) => {
  const w = world(on)
  w.status.listen_mode = 'always-on'
  await startedMod($, w)
  expect(w.paths('/v1/arm')).toHaveLength(1)
})

t('with no daemon it backs off, and connects when one appears', async ($, on) => {
  const w = world(on, { daemon: false })
  await startedMod($, w)
  expect(w.calls).toHaveLength(0)
  await w.clock.advance(1000)
  expect(w.calls).toHaveLength(0)
  w.daemonUp = true
  await w.clock.advance(2000)
  await w.clock.advance(2000)
  expect(w.paths('/v1/floor')).toHaveLength(1)
})

function turnStep($: any, turnId: string, index: number, chunks: any[], agentId?: string) {
  return (async () => {
    const stream = $.turn.step({ turnId, index, model: 'm', messageCount: 1, ...(agentId ? { agentId } : {}) })
    let step = await stream.next()
    while (step.done !== true) step = await stream.next()
    return step.value
  })()
}

function stepStub(on: any, chunks: any[]) {
  on('turn.step', async function* (_: any, e: any) {
    for (const c of chunks) yield c
    return { turnId: e.turnId, index: e.index, answer: '', toolUses: [], stopReason: 'end_turn', usage: null }
  })
}

t('it speaks the main conversation as it streams, a sentence at a time, in order', async ($, on) => {
  const w = world(on)
  stepStub(on, [
    { kind: 'text', index: 0, text: 'Hello the' },
    { kind: 'text', index: 0, text: 're. Running tests' },
    { kind: 'text', index: 0, text: ' now. Almost' },
    { kind: 'stop', stopReason: 'end_turn', usage: null },
  ])
  await startedMod($, w)
  await turnStep($, 't1', 0, [])
  await w.clock.settle()
  const sent = w.paths('/v1/speak/stream').map(c => c.body)
  expect(sent.map(b => b.stream)).toEqual(sent.map(() => 't1:0'))
  expect(sent.map(b => b.text).join('')).toBe('Hello there. Running tests now. Almost ')
  expect(sent[sent.length - 1].end).toBe(true)
  expect(sent.every(b => b.session === SESSION)).toBe(true)
})

t('a subagent is never spoken', async ($, on) => {
  const w = world(on)
  stepStub(on, [{ kind: 'text', index: 0, text: 'Secret. ' }])
  await startedMod($, w)
  await turnStep($, 't1', 0, [], 'agent-1')
  await w.clock.settle()
  expect(w.paths('/v1/speak/stream')).toHaveLength(0)
})

t('speak_mode final tells the daemon so, and does not stream', async ($, on) => {
  const w = world(on)
  stepStub(on, [{ kind: 'text', index: 0, text: 'Hi there. ' }])
  await startedMod($, w)
  await turnStep($, 't1', 0, [])
  await w.clock.settle()
  expect(w.paths('/v1/speak/stream')).toHaveLength(0)
  expect(w.paths('/v1/mod')[0].body.speak_mode).toBe('final')
}, { speak_mode: 'final' })

t('the stream goes on without waiting when the daemon is slow, and stops sending once it ended', async ($, on) => {
  const w = world(on)
  w.speakActive = false
  stepStub(on, [
    { kind: 'text', index: 0, text: 'One. ' },
    { kind: 'text', index: 0, text: 'Two. ' },
    { kind: 'stop', stopReason: 'end_turn', usage: null },
  ])
  await startedMod($, w)
  const result = await turnStep($, 't1', 0, [])
  expect(result.stopReason).toBe('end_turn')
  await w.clock.settle()
  // The daemon said the stream was over: nothing more is sent after the first reply.
  expect(w.paths('/v1/speak/stream')).toHaveLength(1)
  expect(w.logs).toEqual([])
})

t('a reply the daemon refuses to speak is logged, and nothing more is sent', async ($, on) => {
  const w = world(on)
  w.speakRefused = true
  stepStub(on, [
    { kind: 'text', index: 0, text: 'One. ' },
    { kind: 'text', index: 0, text: 'Two. ' },
    { kind: 'stop', stopReason: 'end_turn', usage: null },
  ])
  await startedMod($, w)
  await turnStep($, 't1', 0, [])
  await w.clock.settle()
  expect(w.paths('/v1/speak/stream')).toHaveLength(1)
  expect(w.logs.some(line => line.includes('too many speech streams are open'))).toBe(true)
})

t('a heard utterance for this session starts a prompt as the user when idle', async ($, on) => {
  const w = world(on)
  await startedMod($, w)
  w.pushed({ type: 'utterance', text: 'run the tests', session: SESSION })
  w.pushed({ type: 'utterance', text: 'not mine', session: 'other' })
  await w.clock.advance(250)
  expect(w.submits.map(s => s.text)).toEqual(['[voice] run the tests'])
})

t('words heard while Claude works enter the running turn', async ($, on) => {
  const w = world(on)
  await startedMod($, w)
  await $.turn.start({ turnId: 't1', text: 'go' })
  w.pushed({ type: 'utterance', text: 'and the docs too', session: SESSION })
  await w.clock.advance(250)
  expect(w.submits.map((x: any) => x.text)).toEqual(['[voice] and the docs too'])
  expect(w.submits[0].origin.asUser).toBeUndefined()
  expect(w.aborts).toEqual([])
})

t('words heard while idle are the user\'s own prompt', async ($, on) => {
  const w = world(on)
  await startedMod($, w)
  w.pushed({ type: 'utterance', text: 'run the tests', session: SESSION })
  await w.clock.advance(250)
  expect(w.submits[0].text).toBe('[voice] run the tests')
  expect(w.submits[0].origin.asUser).toBe(true)
})

t('a refused submit is kept, shown, and sent again after the user types', async ($, on) => {
  const w = world(on)
  w.submitResult = () => ({ drop: REFUSED })
  await startedMod($, w)
  w.pushed({ type: 'utterance', text: 'run the tests', session: SESSION })
  await w.clock.advance(250)
  expect(w.submits).toHaveLength(1)
  expect(w.statuses[w.statuses.length - 1]).toBe('type anything to resume voice')
  // More speech while locked out is kept without another try.
  w.pushed({ type: 'utterance', text: 'and lint', session: SESSION })
  await w.clock.advance(250)
  expect(w.submits).toHaveLength(1)
  // The user types: the lockout ends and the kept words join that turn.
  w.submitResult = (e: any) => ({ text: e.text })
  await $.prompt.submit({ text: 'hello', origin: { kind: 'composer' }, wait: false })
  await $.turn.start({ turnId: 't9', text: 'hello' })
  await w.clock.settle()
  const last = w.submits[w.submits.length - 1]
  expect(last.text).toBe('[voice] run the tests and lint')
  expect(last.origin.asUser).toBeUndefined()
  expect(w.statuses[w.statuses.length - 1]).toBeUndefined()
})

t('a prompt the user did not send keeps the lockout', async ($, on) => {
  const w = world(on)
  w.submitResult = () => ({ drop: REFUSED })
  await startedMod($, w)
  w.pushed({ type: 'utterance', text: 'run the tests', session: SESSION })
  await w.clock.advance(250)
  w.submitResult = (e: any) => ({ text: e.text })
  await $.prompt.submit({ text: 'task done', origin: { kind: 'task-notification' }, wait: false })
  await $.turn.start({ turnId: 't2', text: 'task done' })
  await w.clock.settle()
  expect(w.submits.map((x: any) => x.text)).toEqual(['[voice] run the tests', 'task done'])
  expect(w.statuses[w.statuses.length - 1]).toBe('type anything to resume voice')
})

t('a dropped prompt is not resent at turn.complete until the user types', async ($, on) => {
  const w = world(on)
  w.submitResult = () => ({ drop: 'the prompt was removed from the queue before it ran' })
  await startedMod($, w)
  w.pushed({ type: 'utterance', text: 'check it', session: SESSION })
  await w.clock.advance(250)
  w.submitResult = (e: any) => ({ text: e.text })
  // Esc: the lockout holds until the user types, so a turn.complete alone does not resend.
  await $.turn.complete({ turnId: 't1', reason: 'aborted', answer: '', durationMs: 0, isAborted: true })
  await w.clock.settle()
  expect(w.submits).toHaveLength(1)
})

t('a prompt a hook refused is logged, not kept', async ($, on) => {
  const w = world(on)
  w.submitResult = () => ({ drop: 'a policy hook said no' })
  await startedMod($, w)
  w.pushed({ type: 'utterance', text: 'run the tests', session: SESSION })
  await w.clock.advance(250)
  expect(w.logs.some(line => line.includes('a policy hook said no'))).toBe(true)
  expect(w.statuses[w.statuses.length - 1]).toBeUndefined()
})

t('words heard after a turn ended by voice join the next turn, whenever the old one completes', async ($, on) => {
  const w = world(on)
  await startedMod($, w)
  await $.turn.start({ turnId: 't1', text: 'go' })
  w.pushed({ type: 'utterance', text: 'actually, use bun', session: SESSION })
  await w.clock.advance(250)
  await $.turn.start({ turnId: 't2', text: 'actually, use bun' })
  await $.turn.complete({ turnId: 't1', reason: 'aborted', answer: '', durationMs: 0, isAborted: true })
  w.pushed({ type: 'utterance', text: 'and the docs', session: SESSION })
  await w.clock.advance(250)
  const last = w.submits[w.submits.length - 1]
  expect(last.text).toBe('[voice] and the docs')
  expect(last.origin.asUser).toBeUndefined()
})

t('a stop phrase while Claude works ends the turn and is not sent', async ($, on) => {
  const w = world(on)
  await startedMod($, w)
  await $.turn.start({ turnId: 't1', text: 'go' })
  w.pushed({ type: 'barge_in', heard: 'Hel', session: SESSION })
  w.pushed({ type: 'utterance', text: 'wait', session: SESSION, barge_in: true })
  await w.clock.advance(250)
  expect(w.aborts).toEqual(['t1'])
  expect(w.submits).toEqual([])
})

t('a stop phrase with more words ends the turn, then the words start the next', async ($, on) => {
  const w = world(on)
  await startedMod($, w)
  await $.turn.start({ turnId: 't1', text: 'go' })
  w.pushed({ type: 'utterance', text: 'no, not that, use bun', session: SESSION, barge_in: true })
  await w.clock.advance(250)
  expect(w.aborts).toEqual(['t1'])
  expect(w.submits[0].text).toBe('[voice] no, not that, use bun')
  expect(w.submits[0].origin.asUser).toBe(true)
})

t('by default talking over Claude only stops the audio', async ($, on) => {
  const w = world(on)
  await startedMod($, w)
  await $.turn.start({ turnId: 't1', text: 'go' })
  w.pushed({ type: 'barge_in', heard: 'Hel', session: SESSION })
  w.pushed({ type: 'utterance', text: 'also check the logs', session: SESSION, barge_in: true })
  await w.clock.advance(250)
  expect(w.aborts).toEqual([])
  expect(w.submits[0].text).toBe('[voice] also check the logs')
  expect(w.submits[0].origin.asUser).toBeUndefined()
})

t('with barge_in abort-turn, talking over Claude ends the turn at once', async ($, on) => {
  const w = world(on)
  await startedMod($, w)
  await $.turn.start({ turnId: 't1', text: 'go' })
  w.pushed({ type: 'barge_in', heard: 'Hel', session: SESSION })
  await w.clock.advance(250)
  expect(w.aborts).toEqual(['t1'])
  w.pushed({ type: 'utterance', text: 'also check the logs', session: SESSION, barge_in: true })
  await w.clock.advance(250)
  expect(w.aborts).toEqual(['t1'])
  expect(w.submits).toHaveLength(1)
}, { barge_in: 'abort-turn' })

t('a barge-in for another session is ignored', async ($, on) => {
  const w = world(on)
  await startedMod($, w)
  await $.turn.start({ turnId: 't1', text: 'go' })
  w.pushed({ type: 'barge_in', heard: 'Hel', session: 'other' })
  await w.clock.advance(250)
  expect(w.aborts).toEqual([])
}, { barge_in: 'abort-turn' })

t('the status line mirrors listening, muted and the partial transcript', async ($, on) => {
  const w = world(on)
  await startedMod($, w)
  w.pushed({ type: 'state', state: 'listening' })
  w.pushed({ type: 'interim', text: 'run the te' })
  await w.clock.advance(250)
  expect(w.statuses[w.statuses.length - 1]).toBe('listening: run the te')
  w.pushed({ type: 'state', state: 'idle' })
  await w.clock.advance(250)
  expect(w.statuses[w.statuses.length - 1]).toBeUndefined()
  w.pushed({ type: 'muted', muted: true })
  await w.clock.advance(250)
  expect(w.statuses[w.statuses.length - 1]).toBe('voice muted')
})

const BAND = {
  plugin: 'fish-voice',
  component: 'AbovePrompt',
  requestId: 'fish-voice',
  viewport: { columns: 100, rows: 30 },
  props: { hasSurvey: false, isCollapsed: false, isWorking: false, maxRows: 8, bodyColumns: 90, scroll: { offset: 0, bodyRows: 8 }, view: {} },
} as const

t('the band shows the state, the words heard and works Mute and Stop', async ($, on) => {
  const w = world(on)
  await startedMod($, w)
  w.pushed({ type: 'state', state: 'listening' })
  w.pushed({ type: 'interim', text: 'hello there' })
  await w.clock.advance(250)
  const ui = await $.ui.mount({ ...BAND, surface: 'terminal' })
  expect(await ui.find({ type: 'Text', text: 'voice listening' })).toBeDefined()
  expect(await ui.find({ type: 'Text', text: '"hello there"' })).toBeDefined()
  await ui.press({ key: 'mute' })
  await w.clock.settle()
  expect(w.paths('/v1/mute')[0].body).toEqual({ muted: true })
  expect(await ui.find({ key: 'mute' })).toBeDefined()
  await ui.press({ key: 'stop' })
  await w.clock.settle()
  expect(w.paths('/v1/stop')).toHaveLength(1)
  await ui.unmount()
})

t('offline, the band says so and drops Mute and Stop', async ($, on) => {
  const w = world(on)
  await startedMod($, w)
  await $.command.run({ command: 'fish', args: 'quit' })
  const ui = await $.ui.mount({ ...BAND, surface: 'terminal' })
  expect(await ui.find({ type: 'Text', text: 'voice offline' })).toBeDefined()
  expect(await ui.find({ type: 'Text', text: 'starts with your next message' })).toBeDefined()
  expect(await ui.find({ key: 'mute' })).toBeUndefined()
  expect(await ui.find({ key: 'stop' })).toBeUndefined()
  await ui.unmount()
})

t('the band is not drawn until a daemon has been seen', async ($, on) => {
  const w = world(on, { daemon: false })
  on('ui.render', () => ({ type: 'Text', props: {}, children: ['engine'] }))
  await startedMod($, w)
  const ui = await $.ui.mount({ ...BAND, surface: 'terminal' })
  expect(await ui.find({ key: 'mute' })).toBeUndefined()
  await ui.unmount()
})

// The test kit cannot press a key, so the key hooks and /fish talk and /fish stop share the
// functions these tests drive through the command.
t('talk arms the microphone, and stops speech first when Claude is speaking', async ($, on) => {
  const w = world(on)
  await startedMod($, w)
  await $.command.run({ command: 'fish', args: 'talk' })
  expect(w.paths('/v1/arm')).toHaveLength(1)
  expect(w.paths('/v1/stop')).toHaveLength(0)
  w.pushed({ type: 'state', state: 'speaking' })
  await w.clock.advance(250)
  await $.command.run({ command: 'fish', args: 'talk' })
  expect(w.paths('/v1/stop')).toHaveLength(1)
  expect(w.paths('/v1/stop')[0].body).toEqual({ session: SESSION }) // only this session's speech
  expect(w.paths('/v1/arm')).toHaveLength(2)
})

t('talk after /fish off says hands-free is off and does not arm', async ($, on) => {
  const w = world(on)
  await startedMod($, w)
  await $.command.run({ command: 'fish', args: 'off' })
  await $.command.run({ command: 'fish', args: 'talk' })
  expect(w.paths('/v1/arm')).toHaveLength(0)
  expect(w.toasts).toEqual(['Hands-free voice is off. Run /fish on.'])
})

t('words that cannot be kept while locked out are logged, not dropped silently', async ($, on) => {
  const w = world(on)
  w.submitResult = () => ({ drop: REFUSED })
  await startedMod($, w)
  w.pushed({ type: 'utterance', text: 'item 0', session: SESSION })
  await w.clock.advance(250)
  for (let n = 1; n <= 20; n++) w.pushed({ type: 'utterance', text: 'item ' + n, session: SESSION })
  await w.clock.advance(250)
  expect(w.submits).toHaveLength(1)
  expect(w.logs.filter(line => line.includes('dropped'))).toEqual([
    'fish-voice: too much is waiting to be sent, so this was dropped: item 20',
  ])
})

t('talk while muted says so and does not arm', async ($, on) => {
  const w = world(on)
  w.status.muted = true
  await startedMod($, w)
  await $.command.run({ command: 'fish', args: 'talk' })
  expect(w.paths('/v1/arm')).toHaveLength(0)
  expect(w.toasts[0]).toContain('muted')
})

t('stop ends the voice, and the rest of that turn stays quiet', async ($, on) => {
  const w = world(on)
  stepStub(on, [{ kind: 'text', index: 0, text: 'Later. ' }])
  await startedMod($, w)
  await $.turn.start({ turnId: 't1', text: 'go' })
  await $.command.run({ command: 'fish', args: 'stop' })
  expect(w.paths('/v1/stop')).toHaveLength(1)
  await turnStep($, 't1', 1, [])
  await w.clock.settle()
  expect(w.paths('/v1/speak/stream')).toHaveLength(0)
})

t('a stop in the middle of a step still closes its stream, and says no more', async ($, on) => {
  const w = world(on)
  on('turn.step', async function* (_: any, e: any) {
    yield { kind: 'text', index: 0, text: 'One. ' }
    await $.command.run({ command: 'fish', args: 'stop' })
    yield { kind: 'text', index: 0, text: 'Two. ' }
    yield { kind: 'stop', stopReason: 'end_turn', usage: null }
    return { turnId: e.turnId, index: e.index, answer: '', toolUses: [], stopReason: 'end_turn', usage: null }
  })
  await startedMod($, w)
  await $.turn.start({ turnId: 't1', text: 'go' })
  await turnStep($, 't1', 0, [])
  await w.clock.settle()
  const sent = w.paths('/v1/speak/stream').map(c => c.body)
  expect(sent.map(b => b.text).join('')).not.toContain('Two')
  expect(sent[sent.length - 1]).toEqual(expect.objectContaining({ stream: 't1:0', end: true }))
})

t('/fish mutes, unmutes, stops, sets the voice and reports', async ($, on) => {
  const w = world(on)
  await startedMod($, w)
  const run = async (args: string) => (await $.command.run({ command: 'fish', args })).text
  expect(await run('mute')).toBe('Microphone muted.')
  expect(w.paths('/v1/mute')[0].body).toEqual({ muted: true })
  expect(await run('unmute')).toBe('Microphone on.')
  expect(await run('stop')).toBe('Stopped speaking.')
  expect(await run('voice abc123')).toBe('Voice is now abc123.')
  expect(await run('voice')).toContain('Usage')
  expect(await run('nonsense')).toContain('Usage')
  expect(await run('status')).toContain('voice daemon connected')
})

t('/fish listen reports the mode, switches it live and arms for always-on', async ($, on) => {
  const w = world(on)
  await startedMod($, w)
  const run = async (args: string) => (await $.command.run({ command: 'fish', args })).text
  expect(await run('listen')).toBe('Listening mode: toggle.')
  expect(await run('listen always')).toBe('Always listening.')
  expect(w.paths('/v1/listen-mode')[0].body).toEqual({ mode: 'always-on' })
  expect(w.paths('/v1/arm')).toHaveLength(1)
  expect(await run('listen')).toBe('Listening mode: always-on.')
  expect(await run('listen toggle')).toContain('Listening on demand')
  expect(w.paths('/v1/listen-mode')[1].body).toEqual({ mode: 'toggle' })
  expect(w.paths('/v1/arm')).toHaveLength(1)
  expect(await run('listen sideways')).toContain('Usage')
  w.pushed({ type: 'listen_mode', listen_mode: 'always-on' })
  await w.clock.advance(250)
  expect(await run('listen')).toBe('Listening mode: always-on.')
})

t('/fish listen says so when the mic is muted or the daemon refuses', async ($, on) => {
  const w = world(on)
  w.status.muted = true
  await startedMod($, w)
  const run = async (args: string) => (await $.command.run({ command: 'fish', args })).text
  expect(await run('listen always-on')).toBe('Always listening (muted: run /fish unmute).')
  expect(w.paths('/v1/arm')).toHaveLength(0)
  w.listenRefused = true
  expect(await run('listen toggle')).toBe('mode must be one of toggle, always-on')
  w.listenRefused = false
  w.status.muted = false
  await run('unmute')
  w.armRefused = true
  expect(await run('listen always-on')).toBe(
    'Always-on is set, but listening did not start: unmute before arming. Run /fish talk to try again.',
  )
})

t('the listening setting applies to a daemon that started in the other mode', async ($, on) => {
  const w = world(on)
  await startedMod($, w)
  expect(w.paths('/v1/listen-mode')[0].body).toEqual({ mode: 'always-on' })
  expect(w.paths('/v1/arm')).toHaveLength(1)
}, { listen_mode: 'always-on' })

t('the default listening setting leaves the mode the daemon started in alone', async ($, on) => {
  const w = world(on)
  w.status.listen_mode = 'always-on'
  await startedMod($, w)
  expect(w.paths('/v1/listen-mode')).toHaveLength(0)
  expect(w.paths('/v1/arm')).toHaveLength(1)
}, { listen_mode: 'toggle' })

t('/fish quit stops the daemon, and the mod reconnects when it is back', async ($, on) => {
  const w = world(on)
  await startedMod($, w)
  const run = async (args: string) => (await $.command.run({ command: 'fish', args })).text
  expect(await run('quit')).toBe('Stopped the voice daemon. It starts again with your next message or voice tool call.')
  expect(w.paths('/v1/shutdown')).toHaveLength(1)
  expect(await run('status')).toContain('voice daemon not connected')
  // A command cannot start the daemon, so on says what will.
  expect(await run('on')).toBe('Hands-free voice is on. If the voice daemon is off, it starts with your next message.')
  expect(await run('quit')).toBe(
    'The voice daemon is not running. It starts again with your next message, or ask Claude to say something.',
  )
  w.daemonUp = true
  await w.clock.advance(60_000)
  expect(await run('status')).toContain('voice daemon connected')
  expect(await run('on')).toBe('Hands-free voice is on.')
  // After /fish off the mod has let go of the daemon, but quit still finds and stops it.
  await run('off')
  expect(await run('quit')).toBe('Stopped the voice daemon. It starts again with your next message or voice tool call.')
  expect(w.paths('/v1/shutdown')).toHaveLength(2)
})

t('/fish mute reports a refusal from a running daemon as it is', async ($, on) => {
  const w = world(on)
  await startedMod($, w)
  const run = async (args: string) => (await $.command.run({ command: 'fish', args })).text
  w.muteRefused = true
  expect(await run('mute')).toBe('muted must be a boolean')
})

t('/fish off detaches the mod and silences everything, /fish on brings it back', async ($, on) => {
  const w = world(on)
  stepStub(on, [{ kind: 'text', index: 0, text: 'Hi there. ' }])
  await startedMod($, w)
  await $.command.run({ command: 'fish', args: 'off' })
  expect(w.paths('/v1/mod').map(c => c.body.attached)).toEqual([true, false])
  expect(w.paths('/v1/disarm')).toHaveLength(1)
  await turnStep($, 't1', 0, [])
  await w.clock.settle()
  expect(w.paths('/v1/speak/stream')).toHaveLength(0)
  await $.command.run({ command: 'fish', args: 'on' })
  await w.clock.advance(250)
  expect(w.paths('/v1/mod').map(c => c.body.attached)).toEqual([true, false, true])
})

t('a talk key that typing needs is not used, and the log says so', async ($, on) => {
  const w = world(on)
  await startedMod($, w)
  expect(w.logs.some(line => line.includes('"h" is not used'))).toBe(true)
}, { talk_key: 'h' })

t('/fish registers as an immediate command', async ($, on) => {
  const w = world(on)
  await startedMod($, w)
  expect(w.registered[0]).toEqual(expect.objectContaining({ name: 'fish', immediate: true }))
})

t('the daemon is told when the session ends', async ($, on) => {
  const w = world(on)
  await startedMod($, w)
  await $.session.end({ reason: 'exit', sessionId: SESSION })
  expect(w.paths('/v1/mod').map(c => c.body.attached)).toEqual([true, false])
})

t('a headless run connects to nothing', async ($, on) => {
  const w = world(on)
  await $.session.start({ surface: null, isInteractive: false, cwd: '/work' })
  await w.clock.advance(5000)
  expect(w.calls).toHaveLength(0)
})

t('losing the daemon shows it, then it reconnects with a growing wait', async ($, on) => {
  const w = world(on)
  await startedMod($, w)
  expect(w.paths('/v1/floor')).toHaveLength(1)
  w.netDown = true
  await w.clock.advance(250)
  // Only the band says so: the status line stays clear rather than repeat it.
  expect(w.statuses[w.statuses.length - 1]).toBeUndefined()
  const ui = await $.ui.mount({ ...BAND, surface: 'terminal' })
  expect(await ui.find({ type: 'Text', text: 'voice offline' })).toBeDefined()
  await ui.unmount()
  // The first retry is 1 s away, the second 2 s after that failure.
  w.netDown = false
  await w.clock.advance(500)
  expect(w.paths('/v1/floor')).toHaveLength(1)
  await w.clock.advance(750)
  expect(w.paths('/v1/floor')).toHaveLength(2)
  expect(w.statuses[w.statuses.length - 1]).toBeUndefined()
  // Failing on connect doubles the wait.
  w.netDown = true
  await w.clock.advance(250)
  await w.clock.advance(1000)
  await w.clock.advance(1000)
  w.netDown = false
  await w.clock.advance(250)
  expect(w.paths('/v1/floor')).toHaveLength(2)
  await w.clock.advance(1000)
  expect(w.paths('/v1/floor')).toHaveLength(3)
  // The token is in the request header only, never on screen or in the log.
  expect(JSON.stringify([w.logs, w.statuses, w.toasts])).not.toContain(TOKEN)
})
