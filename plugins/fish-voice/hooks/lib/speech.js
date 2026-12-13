// Turn the text of a streaming reply into pieces worth saying aloud.
//
// A turn.step hook sees a reply a few words at a time. `createSpeaker` buffers those words
// and hands back whole sentences, cleaned of markdown, with code blocks and tables left
// out (they stay on screen). It holds no clock and calls no API, so it is plain to test.

/** A sentence longer than this is cut at a comma or a space, so speech never waits for a period. */
export const MAX_SENTENCE = 280
const SOFT_CUT_FROM = 120

const ABBREVIATION = /(?:^|[\s(])(?:e\.g|i\.e|vs|etc|mr|mrs|ms|dr|st|fig|approx|cf)\.$/i
// "No." is short for number only before one ("No. 5"); otherwise it is the word no, ending a sentence.
const NUMBER_SIGN = /(?:^|[\s(])no\.$/i
const INITIAL = /(?:^|\s)[A-Z]\.$/
const LIST_NUMBER = /^\s*\d{1,3}\.$/
const FENCE = '```'

/**
 * Split off the finished sentences of a text.
 *
 * A sentence ends at . ! ? or an ellipsis followed by white space, and at a line break.
 * A terminator at the very end of the text is not final yet: more may follow ("3." then "5").
 *
 * @param {string} text what has arrived and has not been spoken
 * @param {boolean} [isFinal] the reply is over, so what is left ends a sentence too
 * @returns {{ sentences: string[], rest: string }}
 */
export function splitSentences(text, isFinal = false) {
  const sentences = []
  let start = 0
  let i = 0
  while (i < text.length) {
    const c = text[i]
    if (c === '\n') {
      sentences.push(text.slice(start, i))
      start = ++i
      continue
    }
    if (c === '.' || c === '!' || c === '?' || c === '…') {
      let end = i + 1
      while (end < text.length && /[.!?…"')\]”’]/.test(text[end])) end++
      const next = text[end]
      if (next === undefined && !isFinal) break
      if (next === undefined || /\s/.test(next)) {
        const head = text.slice(start, end)
        const after = text.slice(end).trimStart()
        // Whether "No." is a number sign rests on what comes next, which may not be here yet.
        if (NUMBER_SIGN.test(head) && after === '' && !isFinal) break
        const isNumberSign = NUMBER_SIGN.test(head) && /^\d/.test(after)
        const isStop =
          !ABBREVIATION.test(head) && !isNumberSign && !INITIAL.test(head) && !LIST_NUMBER.test(head)
        if (isStop) {
          sentences.push(head)
          start = end
        }
      }
      i = end
      continue
    }
    i++
  }
  let rest = text.slice(start)
  // Never sit on a long run with no stop in it.
  while (rest.length > MAX_SENTENCE) {
    const cut = softCut(rest)
    sentences.push(rest.slice(0, cut))
    rest = rest.slice(cut)
  }
  if (isFinal && rest.trim()) {
    sentences.push(rest)
    rest = ''
  }
  return { sentences, rest }
}

function softCut(text) {
  const window = text.slice(0, MAX_SENTENCE)
  const comma = Math.max(window.lastIndexOf(', '), window.lastIndexOf('; '), window.lastIndexOf(': '))
  if (comma >= SOFT_CUT_FROM) return comma + 2
  const space = window.lastIndexOf(' ')
  return space >= SOFT_CUT_FROM ? space + 1 : MAX_SENTENCE
}

/**
 * Make one sentence of markdown speakable: no emphasis marks, link labels instead of links,
 * "a link" instead of a bare URL. Code names and backticks are left for the daemon, which
 * says them as words. A table row, or a line with nothing to say, gives ''.
 *
 * @param {string} sentence
 * @returns {string}
 */
export function speakable(sentence) {
  const line = sentence.trim()
  if (line.startsWith('|')) return ''
  let text = line.replace(/^(?:#{1,6}|[-*+]|\d+[.)]|>)\s+/, '')
  text = text.replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1')
  text = text.replace(/https?:\/\/\S+?(?=[.,;:!?)]*(?:\s|$))/g, 'a link')
  // Inline code keeps its marks: the backticks tell the daemon it is code (`__init__`),
  // and the daemon drops them. Outside it, an underscore run inside a word is part of a name
  // (speak_stream, foo__bar); only one at a word's edge is emphasis.
  text = text.replace(
    /(`+)[^`][\s\S]*?(?<!`)\1(?!`)|[*~]|(?<![\p{L}\p{N}_])_+(?=[\p{L}\p{N}])|(?<=[\p{L}\p{N}])_+(?![\p{L}\p{N}_])/gu,
    (match) => (match.startsWith('`') ? match : ''),
  )
  text = text.replace(/\s+/g, ' ').trim()
  return /[\p{L}\p{N}]/u.test(text) ? text : ''
}

/** How much of the end of a buffer might be the start of a code fence, and is held back. */
function heldBackFence(text) {
  for (let n = Math.min(FENCE.length - 1, text.length); n > 0; n--) {
    if (FENCE.startsWith(text.slice(text.length - n))) return n
  }
  return 0
}

/**
 * A speaker for one stretch of streamed text (one model request).
 *
 * `feed(chunk)` takes the next piece of text and returns what can be said now, as an array
 * of speakable sentences (possibly empty). `finish()` returns what is left. Fenced code is
 * dropped, and `onScreenNote` (said once per fence that closes, if it returns true) stands in
 * for it, so a listener knows something was left on screen.
 *
 * @param {{ onScreenNote?: () => string | null }} [options]
 * @returns {{ feed: (chunk: string) => string[], finish: () => string[] }}
 */
export function createSpeaker(options = {}) {
  let raw = '' // text not looked at for fences yet
  let pending = '' // text outside a fence, waiting for its sentence to end
  let isInFence = false
  let isSkippingLine = false // the rest of a fence line: its language, or the closing line

  function say(isFinal) {
    const { sentences, rest } = splitSentences(pending, isFinal)
    pending = rest
    return sentences.map(speakable).filter(Boolean)
  }

  function feed(chunk) {
    raw += chunk
    const out = []
    for (;;) {
      if (isSkippingLine) {
        const newline = raw.indexOf('\n')
        if (newline === -1) {
          raw = ''
          return out
        }
        raw = raw.slice(newline + 1)
        isSkippingLine = false
      }
      const at = raw.indexOf(FENCE)
      if (isInFence) {
        if (at === -1) {
          raw = raw.slice(raw.length - heldBackFence(raw))
          return out
        }
        raw = raw.slice(at + FENCE.length)
        isInFence = false
        isSkippingLine = true
        const note = options.onScreenNote?.()
        if (note) out.push(note)
        continue
      }
      if (at === -1) {
        const held = heldBackFence(raw)
        pending += raw.slice(0, raw.length - held)
        raw = raw.slice(raw.length - held)
        out.push(...say(false))
        return out
      }
      pending += raw.slice(0, at)
      raw = raw.slice(at + FENCE.length)
      out.push(...say(true))
      isInFence = true
      isSkippingLine = true
    }
  }

  function finish() {
    const wasInFence = isInFence
    pending += wasInFence ? '' : raw
    raw = ''
    isInFence = false
    isSkippingLine = false
    return wasInFence ? [] : say(true)
  }

  return { feed, finish }
}
