// Spell a key as the ui.key event matches it.

const MODIFIERS = { ctrl: 'ctrl', control: 'ctrl', shift: 'shift', alt: 'meta', meta: 'meta', option: 'meta' }

/**
 * Turn a setting such as "meta+h" or "ctrl+x v" into a `ui.key` matcher.
 *
 * `ui.key` reports a modifier key as a flag that is present only when true, a plain key as its
 * name or character, and a chord whose last key is a letter (`ctrl+x v`) as one spelled-out key.
 *
 * @param {string} spec "meta+h", "ctrl+shift+k", "f9" or the chord "ctrl+x v"
 * @returns {{ key: string, ctrl?: true, shift?: true, meta?: true } | null} null for a blank spec
 */
export function keyMatcher(spec) {
  const text = String(spec ?? '').trim().toLowerCase()
  if (text === '') return null
  if (/\s/.test(text)) return { key: text.replace(/\s+/g, ' ') }
  const parts = text.split('+').filter(p => p !== '')
  if (parts.length === 0) return null
  // A lone "+" is the plus key.
  const key = text.endsWith('+') ? '+' : parts.pop()
  const matcher = { key }
  for (const part of parts) {
    const modifier = MODIFIERS[part]
    if (modifier === undefined) return null
    matcher[modifier] = true
  }
  return matcher
}
