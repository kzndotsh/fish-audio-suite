// Spell a key as the ui.key event matches it.

const MODIFIERS = { ctrl: 'ctrl', control: 'ctrl', shift: 'shift', alt: 'meta', meta: 'meta', option: 'meta' }

/**
 * Turn a setting such as "meta+h" or "ctrl+x v" into a `ui.key` matcher.
 *
 * `ui.key` reports a modifier key as a flag that is present only when true, a plain key as its
 * name or character, and a chord whose last key is a letter (`ctrl+x v`) as one spelled-out key.
 *
 * A key the user types with (a letter, Enter, Space, shift with a letter) is refused: the hook
 * takes the key, so it could no longer be typed. A key needs ctrl or meta, or is a function key.
 *
 * @param {string} spec "meta+h", "ctrl+shift+k", "f9" or the chord "ctrl+x v"
 * @returns {{ key: string, ctrl?: true, shift?: true, meta?: true } | null} null for a blank
 *   spec, an unknown modifier, or a key that typing needs
 */
export function keyMatcher(spec) {
  const text = String(spec ?? '').trim().toLowerCase()
  if (text === '') return null
  if (/\s/.test(text)) {
    // A chord: every key in it is spelled right, and the first one needs ctrl or meta.
    const chord = text.replace(/\s+/g, ' ')
    const keys = chord.split(' ').map(parseKey)
    if (keys.includes(null)) return null
    return keys[0].ctrl || keys[0].meta ? { key: chord } : null
  }
  const matcher = parseKey(text)
  if (matcher === null) return null
  const isFunctionKey = /^f(?:[1-9]|1[0-9]|2[0-4])$/.test(matcher.key)
  return matcher.ctrl || matcher.meta || isFunctionKey ? matcher : null
}

// One key with its modifiers, such as "ctrl+shift+k"; null for an unknown modifier.
function parseKey(text) {
  const parts = text.split('+').filter(p => p !== '')
  if (parts.length === 0) return null
  // A lone "+" is the plus key.
  const key = text.endsWith('+') ? '+' : parts.pop()
  const matcher = { key }
  for (const part of parts) {
    // An own property only: "constructor" or "tostring" is not a modifier.
    if (!Object.hasOwn(MODIFIERS, part)) return null
    matcher[MODIFIERS[part]] = true
  }
  return matcher
}
