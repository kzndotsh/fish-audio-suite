import { expect, test } from 'claude-code/testing'
import { createSpeaker, speakable, splitSentences } from '../hooks/lib/speech.js'
import { judge, shouldAbort } from '../hooks/lib/phrases.js'
import { keyMatcher } from '../hooks/lib/keys.js'
import { parseState, stateDir } from '../hooks/lib/daemon.js'

test('sentences are split at stops, not at abbreviations, decimals or list numbers', () => {
  const { sentences, rest } = splitSentences('Version 3.5 is out. Ask Dr. Smith, e.g. today! 1. First thing')
  expect(sentences.map(s => s.trim())).toEqual(['Version 3.5 is out.', 'Ask Dr. Smith, e.g. today!'])
  expect(rest).toBe(' 1. First thing')
})

test('a stop at the very end waits for what follows, unless the reply is over', () => {
  expect(splitSentences('It is 3.').sentences).toEqual([])
  expect(splitSentences('It is 3.', true).sentences).toEqual(['It is 3.'])
  // "No." before a number is the number sign; elsewhere it is the word no.
  expect(splitSentences('See No. 5 here. Then').sentences).toEqual(['See No. 5 here.'])
  expect(splitSentences('That is no. Then we left. And').sentences).toEqual(['That is no.', ' Then we left.'])
  expect(splitSentences('See No. ').sentences).toEqual([])
  expect(splitSentences('The answer is no. ', true).sentences).toEqual(['The answer is no.'])
})

test('a long run with no stop is cut at a comma', () => {
  const text = 'word '.repeat(30) + 'then, ' + 'more '.repeat(40)
  const { sentences, rest } = splitSentences(text)
  expect(sentences.length).toBeGreaterThan(0)
  expect(sentences.join('') + rest).toBe(text)
})

test('markdown is made speakable, and tables and bare marks say nothing', () => {
  expect(speakable('See [the docs](https://x.y) at https://a.b/c, **now**.')).toBe('See the docs at a link, now.')
  expect(speakable('| a | b |')).toBe('')
  expect(speakable('---')).toBe('')
  expect(speakable('## Heading')).toBe('Heading')
})

test('code names keep their underscores and backticks for the daemon to say', () => {
  expect(speakable('Call `speak_stream()` in _hands_free.js_ now.')).toBe('Call `speak_stream()` in hands_free.js now.')
  expect(speakable('Override `__init__` and foo__bar, *really*.')).toBe('Override `__init__` and foo__bar, really.')
  expect(speakable('Use ``a*b`c`` now, *ok*.')).toBe('Use ``a*b`c`` now, ok.')
})

test('the speaker buffers sentences across chunks and leaves code on screen', () => {
  const speaker = createSpeaker({ onScreenNote: () => 'On screen.' })
  const said: string[] = []
  for (const chunk of ['Hello the', 're. I ran it', '. Code:\n``', '`js\nconst a = 1.', '5\n```\nDone', ' now.']) {
    said.push(...speaker.feed(chunk))
  }
  said.push(...speaker.finish())
  expect(said).toEqual(['Hello there.', 'I ran it.', 'Code:', 'On screen.', 'Done now.'])
})

test('an unfinished code block is dropped when the reply ends', () => {
  const speaker = createSpeaker()
  expect(speaker.feed('Look:\n```py\nx = 1')).toEqual(['Look:'])
  expect(speaker.finish()).toEqual([])
})

test('stop phrases open an interruption, and a bare one carries no instruction', () => {
  expect(judge('stop')).toEqual({ isStop: true, isChange: false, isOnlyStop: true })
  expect(judge('No, not that!').isStop).toBe(true)
  expect(judge('wait, also run the linter').isOnlyStop).toBe(false)
  expect(judge('Actually, use bun').isChange).toBe(true)
  // "Actually" before stop phrases is still only a stop, so nothing is sent to Claude.
  expect(judge('Actually, no.')).toEqual({ isStop: false, isChange: true, isOnlyStop: true })
  expect(judge('actually stop').isOnlyStop).toBe(true)
  expect(judge('actually').isOnlyStop).toBe(false)
  expect(judge('actually no, use bun').isOnlyStop).toBe(false)
  expect(judge("don't stop").isOnlyStop).toBe(false)
  expect(judge('what about the tests').isStop).toBe(false)
  expect(judge('nobody home').isStop).toBe(false)
})

test('the setting decides whether plain talking over ends the turn', () => {
  expect(shouldAbort('and the tests', { isBargeIn: true, bargeIn: 'stop-audio' })).toBe(false)
  expect(shouldAbort('and the tests', { isBargeIn: true, bargeIn: 'abort-turn' })).toBe(true)
  expect(shouldAbort('and the tests', { isBargeIn: false, bargeIn: 'abort-turn' })).toBe(false)
  expect(shouldAbort('wait', { isBargeIn: false, bargeIn: 'stop-audio' })).toBe(true)
})

test('keys are spelled as ui.key matches them', () => {
  expect(keyMatcher('meta+h')).toEqual({ key: 'h', meta: true })
  expect(keyMatcher('Alt+Shift+K')).toEqual({ key: 'k', meta: true, shift: true })
  expect(keyMatcher('ctrl+x v')).toEqual({ key: 'ctrl+x v' })
  expect(keyMatcher('f9')).toEqual({ key: 'f9' })
  expect(keyMatcher('hyper+h')).toBeNull()
  expect(keyMatcher('  ')).toBeNull()
  // A key needed for typing would be taken from the prompt box.
  expect(keyMatcher('h')).toBeNull()
  expect(keyMatcher('return')).toBeNull()
  expect(keyMatcher('shift+h')).toBeNull()
  expect(keyMatcher('x v')).toBeNull()
  expect(keyMatcher('ctrl+shift+k')).toEqual({ key: 'k', ctrl: true, shift: true })
  // Every key of a chord is checked, and only real modifiers count.
  expect(keyMatcher('hyper+ctrl+x v')).toBeNull()
  expect(keyMatcher('ctrl+x hyper+v')).toBeNull()
  expect(keyMatcher('shift+ctrl+x v')).toEqual({ key: 'shift+ctrl+x v' })
  expect(keyMatcher('ctrl+constructor+h')).toBeNull()
  expect(keyMatcher('tostring+meta+h')).toBeNull()
})

test('the state folder follows the daemon rules', () => {
  expect(stateDir({ XDG_RUNTIME_DIR: '/run/user/1000', HOME: '/h' })).toBe('/run/user/1000/fish-voice')
  expect(stateDir({ XDG_RUNTIME_DIR: 'relative', XDG_STATE_HOME: '/s', HOME: '/h' })).toBe('/s/fish-voice')
  expect(stateDir({ HOME: '/home/a' })).toBe('/home/a/.local/state/fish-voice')
  expect(stateDir({ OS: 'Windows_NT', LOCALAPPDATA: 'C:\\L', HOME: 'C:\\h' })).toBe('C:\\L\\fish-voice')
  expect(stateDir({})).toBeNull()
})

test('a state file is trusted only for this protocol and a header-safe token', () => {
  const good = { protocol: 1, port: 4000, token: 'abc_DEF-1', pid: 1, started_at: 'x' }
  expect(parseState(JSON.stringify(good))).toEqual({ port: 4000, token: 'abc_DEF-1' })
  expect(parseState(JSON.stringify({ ...good, protocol: 2 }))).toBeNull()
  expect(parseState(JSON.stringify({ ...good, token: 'a b' }))).toBeNull()
  expect(parseState(JSON.stringify({ ...good, port: 0 }))).toBeNull()
  expect(parseState('nope')).toBeNull()
  expect(parseState('null')).toBeNull()
})
