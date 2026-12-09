/*
 * The address carries the page and its state: /anatomy/unembed/?phase=softmax&head=6.6 on the site, one prerendered
 * HTML file per page so each can be found and shared; the Chinese pages have their own addresses under /zh/
 * (/zh/anatomy/unembed/). The single-file preview has only one address, so there the route lives in the hash
 * instead: #/anatomy/unembed?phase=softmax, and the language only in the reader's preference. Pages write their own
 * keys with setParams (history is replaced, not pushed) and read them back on mount. Old #/ links still open, on
 * either build.
 */

/** Routes in the hash (the single-file preview) or in the path (the site). */
export const HASH_ROUTES = import.meta.env.MODE === 'artifact'

/** Whether the address is a Chinese page (/zh/…); never in the preview. */
export const pathIsZh = () => !HASH_ROUTES && /^\/zh(\/|$)/.test(location.pathname)
let zhPath = false
/** Whether routeHref() writes Chinese addresses; core/i18n.ts keeps it in step with the language. */
export const setPathLang = (zh: boolean) => { zhPath = zh }

/*
 * Every model of the library has an address of its own on the site, so it can be found by its name: the model page
 * (route lineage/compare) with ?a=kimi-k3 lives at /models/kimi-k3/, its other keys (b, phase) stay in the query.
 * The preview keeps #/lineage/compare?a=kimi-k3.
 */
const MODEL_ROUTE = 'lineage/compare', MODEL_PATH = /^models\/([a-z0-9][a-z0-9.-]*)$/
/** The route's path segment and the query left once a model's id has moved into the path. */
function pathParts(route: string, qs: string): [string, string] {
  if (route !== MODEL_ROUTE) return [route, qs]
  const q = new URLSearchParams(qs), a = q.get('a')
  if (!a || !MODEL_PATH.test(`models/${a}`)) return [route, qs]
  q.delete('a')
  return [`models/${a}`, q.toString()]
}

/** The address of a route in a specific language: /anatomy/unembed/ or /zh/anatomy/unembed/ (#/… in the preview). */
export function routeHrefIn(route: string, zh: boolean, qs = ''): string {
  if (HASH_ROUTES) return `#/${route}${qs ? '?' + qs : ''}`
  const [seg, rest] = pathParts(route, qs)
  return (zh ? '/zh' : '') + (seg === 'home' ? '/' : `/${seg}/`) + (rest ? '?' + rest : '')
}

/** The address of a route in the current language. */
export const routeHref = (route: string, qs = ''): string => routeHrefIn(route, zhPath, qs)

/** The address of a route in the other language (for language-switch links). */
export const otherLangHref = (route: string, qs = ''): string => routeHrefIn(route, !zhPath, qs)

/** True for an unmodified primary click (lets Cmd/Ctrl/middle-click open an <a> in a new tab natively). */
export const plainClick = (e: MouseEvent): boolean => !e.metaKey && !e.ctrlKey && !e.shiftKey && !e.altKey && e.button === 0

/** The route and query in the address, from its path or an old #/ link ('' when the address names no route). */
export function readAddress(): { route: string; qs: string } {
  const h = location.hash
  if (HASH_ROUTES || h.startsWith('#/')) {
    const [route, qs] = h.replace(/^#\/?/, '').split('?')
    if (route || HASH_ROUTES) return { route, qs: qs ?? '' }
  }
  const route = location.pathname.replace(/^\/zh(?=\/|$)/, '').replace(/^\/+|\/+$/g, ''), qs = location.search.slice(1)
  // /models/kimi-k3/?b=kimi-k2 is the model page with a=kimi-k3 first in its query
  const m = MODEL_PATH.exec(route)
  if (m) {
    const q = new URLSearchParams(qs)
    q.delete('a')
    return { route: MODEL_ROUTE, qs: `a=${m[1]}${q.size ? '&' + q.toString() : ''}` }
  }
  return { route, qs }
}

/** Whether the address spells a page the old way (the model page with its model in the query, not the path). */
export const oldModelAddress = () => !HASH_ROUTES && /^(\/zh)?\/lineage\/compare\/?$/.test(location.pathname) && new URLSearchParams(location.search).has('a')

/** The query of the current route. */
export const getParams = () => new URLSearchParams(readAddress().qs)

/**
 * Set or clear keys in the address without adding a history entry. `owner` is the route of the page writing them: a
 * page whose successor's code is still loading, or that is fading out, no longer owns the address and writes nothing.
 */
export function setParams(values: Record<string, string | null>, owner: string) {
  const { route } = readAddress(), q = getParams()
  if (route !== owner) return
  for (const [k, v] of Object.entries(values)) if (v === null) q.delete(k); else q.set(k, v)
  const want = routeHref(route || 'home', q.toString())
  const now = HASH_ROUTES ? location.hash : location.pathname + location.search
  if (now !== want) try { history.replaceState(history.state, '', want) } catch { /* sandboxed frames may refuse */ }
}
