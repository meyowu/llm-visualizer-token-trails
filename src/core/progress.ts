import { getParams } from './link'
import { pref } from './prefs'

/*
 * What the reader has seen, kept in this browser: the steps of each page they have reached, and
 * where they were last, for the rail's checkmarks and "Resume" on the start page.
 */

type Seen = Record<string, { steps: string[]; of: number }>
function read(): Seen {
  try {
    const s = JSON.parse(pref.get('seen') ?? '{}')
    return s && typeof s === 'object' && !Array.isArray(s) ? s : {}
  } catch { return {} }
}
function entry(s: Seen, route: string) {
  const e = s[route]
  return Array.isArray(e?.steps) && Number.isInteger(e.of) && e.of > 0 ? e : null
}

/** Record that a page's step was reached; `ids` are the page's steps (another page's, stored by an older version, are dropped). */
export function markSeen(route: string, phase: string, ids: string[]) {
  const s = read(), of = ids.length, e = entry(s, route) ?? { steps: [], of }
  const steps = [...new Set([...e.steps, phase])].filter((x) => ids.includes(x))
  if (steps.join() !== e.steps.join() || e.of !== of) { s[route] = { steps, of }; pref.set('seen', JSON.stringify(s)) }
  const query = getParams()
  const fields = route === 'lineage/compare' ? ['a', 'b']
    : route === 'anatomy' ? ['head', 'pass', 'prompt']
    : route === 'anatomy/attention' ? ['head', 'variant']
    : route === 'anatomy/unembed' ? ['prompt', 'T', 'strategy', 'k', 'p'] : []
  const params = Object.fromEntries(fields.filter((key) => query.has(key)).map((key) => [key, query.get(key)]))
  pref.set('last', JSON.stringify({ route, phase, ...params }))
}
/** How far the reader got on a page: steps seen and steps in all (0 of 0 if never opened). */
export function progress(route: string) {
  const e = entry(read(), route)
  return e ? { seen: e.steps.length, of: e.of } : { seen: 0, of: 0 }
}
/**
 * Model pages share a route. Keep their two ids in Resume, without copying unrelated
 * query parameters. Older saved places only have a route and phase.
 */
export function lastPlace(): { route: string; qs: string } | null {
  try {
    const last = JSON.parse(pref.get('last') ?? 'null')
    if (typeof last?.route !== 'string' || typeof last.phase !== 'string') return null
    const q = new URLSearchParams({ phase: last.phase })
    for (const key of ['a', 'b', 'head', 'variant', 'prompt', 'pass', 'T', 'strategy', 'k', 'p']) {
      if (typeof last[key] === 'string') q.set(key, last[key])
    }
    return { route: last.route, qs: q.toString() }
  } catch { return null }
}
