// What a spoken interruption means: stop Claude, change the task, or just add to it.
//
// A plain phrase list, matched at the start of what was said. Good enough to start with; a
// model call could judge better, but costs a request and latency on every interruption.

/** Said alone, these mean "be quiet". Said first in a longer sentence, they still stop the turn. */
export const STOP_WORDS = [
  'stop',
  'wait',
  'hold on',
  'hang on',
  'hold up',
  'cancel',
  'abort',
  'quit',
  'enough',
  'never mind',
  'nevermind',
  'forget it',
  'forget that',
  'scratch that',
  'not that',
  'no',
  "that's wrong",
  'that is wrong',
  "that's not right",
  'undo that',
]

/** Said first, these change what Claude is doing: they replace the task rather than add to it. */
export const CHANGE_WORDS = [
  'actually',
  'instead',
  'rather',
  'change of plan',
  'new task',
  "let's do",
  'let us do',
  'switch to',
  "don't",
  'do not',
  'forget about',
  'ignore that',
]

/** Said before stop phrases, these add nothing: "actually, no" is still only a stop. */
const SOFTENERS = ['actually']

function normalise(text) {
  return text
    .toLowerCase()
    .replace(/[‘’]/g, "'")
    .replace(/[^\p{L}\p{N}' ]+/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

function startsWith(words, phrase) {
  return words === phrase || words.startsWith(phrase + ' ')
}

/**
 * Judge what someone said over, or after, Claude.
 *
 * @param {string} text the transcript
 * @returns {{ isStop: boolean, isChange: boolean, isOnlyStop: boolean }} `isStop`: it opens with
 *   a stop phrase; `isChange`: it opens with a change-of-task phrase; `isOnlyStop`: it is nothing
 *   but stop phrases, perhaps after "actually", so there is no instruction to pass on
 */
export function judge(text) {
  const words = normalise(text)
  const isStop = STOP_WORDS.some(p => startsWith(words, p))
  const isChange = CHANGE_WORDS.some(p => startsWith(words, p))
  const softener = SOFTENERS.find(p => startsWith(words, p))
  let rest = softener === undefined ? words : words.slice(softener.length).trim()
  let isOnlyStop = rest.length > 0
  while (rest.length > 0 && isOnlyStop) {
    const hit = STOP_WORDS.find(p => startsWith(rest, p))
    if (hit === undefined) isOnlyStop = false
    else rest = rest.slice(hit.length).trim()
  }
  return { isStop, isChange, isOnlyStop }
}

/**
 * Should the spoken words end the running turn?
 *
 * @param {string} text the transcript
 * @param {{ isBargeIn: boolean, bargeIn: 'stop-audio' | 'abort-turn' }} context `isBargeIn`: it
 *   was said over Claude's speech; `bargeIn`: the plugin's setting
 * @returns {boolean}
 */
export function shouldAbort(text, context) {
  const heard = judge(text)
  if (heard.isStop || heard.isChange) return true
  return context.isBargeIn && context.bargeIn === 'abort-turn'
}
