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

/** The address of a route in a specific language: /anatomy/unembed/ or /zh/anatomy/unembed/ (#/… in the preview). */
export function routeHrefIn(route: string, zh: boolean, qs = ''): string {
  const q = qs ? '?' + qs : ''
  if (HASH_ROUTES) return `#/${route}${q}`
  return (zh ? '/zh' : '') + (route === 'home' ? '/' : `/${route}/`) + q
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
  return { route: location.pathname.replace(/^\/zh(?=\/|$)/, '').replace(/^\/+|\/+$/g, ''), qs: location.search.slice(1) }
}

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
