/*
 * A page's own title and description for search results and share cards. The router writes the head from
 * exhibits/seo.ts after a page mounts; a page that is about something its route does not name (the model page, about
 * one model of the library) calls setMeta() instead, while it mounts or any time after, with the query that names
 * what it shows (the canonical address keeps only that).
 */
export interface PageMeta { title: string; desc: string; qs: string }

let held: PageMeta | null = null
let write: ((m: PageMeta) => void) | null = null

/** Name the page on screen: written at once when the router has finished mounting it, else when it does. */
export function setMeta(m: PageMeta) { held = m; write?.(m) }
/** For the router: what writes the head (null while a page mounts). */
export function metaWriter(f: ((m: PageMeta) => void) | null) { write = f }
/** For the router: what the page asked for while it mounted, once. */
export function takeMeta(): PageMeta | null { const m = held; held = null; return m }
