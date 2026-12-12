// Where the voice daemon's state file is, by the same rules as the daemon's state.py.

export const STATE_FILENAME = 'daemon.json'
export const PROTOCOL = 1

function isAbsolute(path) {
  return typeof path === 'string' && (path.startsWith('/') || /^[A-Za-z]:[\\/]/.test(path))
}

/**
 * The folder that holds the daemon's state file.
 *
 * @param {{ XDG_RUNTIME_DIR?: string, XDG_STATE_HOME?: string, LOCALAPPDATA?: string,
 *   OS?: string, HOME?: string, USERPROFILE?: string }} env the variables, undefined when unset
 * @returns {string | null} null when there is no home folder to look in
 */
export function stateDir(env) {
  const isWindows = env.OS === 'Windows_NT'
  const sep = isWindows ? '\\' : '/'
  const join = (base, ...rest) => [base.replace(/[\\/]+$/, ''), ...rest].join(sep)
  if (isAbsolute(env.XDG_RUNTIME_DIR)) return join(env.XDG_RUNTIME_DIR, 'fish-voice')
  if (isWindows && env.LOCALAPPDATA) return join(env.LOCALAPPDATA, 'fish-voice')
  if (isAbsolute(env.XDG_STATE_HOME)) return join(env.XDG_STATE_HOME, 'fish-voice')
  const home = env.HOME || (isWindows ? env.USERPROFILE : undefined)
  return home ? join(home, '.local', 'state', 'fish-voice') : null
}

/**
 * Read the state file's text the way the daemon's client does.
 *
 * @param {string} text the file's content
 * @returns {{ port: number, token: string } | null} null when it is not a state file for this
 *   protocol, or its token could not go in a header
 */
export function parseState(text) {
  let raw
  try {
    raw = JSON.parse(text)
  } catch {
    return null
  }
  if (raw === null || typeof raw !== 'object') return null
  const port = Number(raw.port)
  const token = String(raw.token ?? '')
  if (Number(raw.protocol) !== PROTOCOL) return null
  if (!Number.isInteger(port) || port < 1 || port > 65535) return null
  if (!token || !/^[\x21-\x7e]+$/.test(token)) return null
  return { port, token }
}
