import './styles.css'
import { registerFonts } from './core/fonts'
import { rich } from './core/frame'
import { fallBackToEnglish, harvest, lang, loadLang, onLang, setLang, t, tf } from './core/i18n'
import { openAtPhase } from './core/player'
import { pref } from './core/prefs'
import { progress } from './core/progress'
import { getParams, oldModelAddress, otherLangHref, pathIsZh, plainClick, readAddress, routeHref, routeHrefIn, HASH_ROUTES } from './core/link'
import { metaWriter, takeMeta, type PageMeta } from './core/meta'
import { poke } from './core/stage'
import { watchTheme } from './core/theme'
import { reducedMotion } from './core/util'
import { SEO } from './exhibits/seo'
import { ALIASES, CATEGORIES, DEFAULT_MODEL, DEFAULT_ROUTE, FOUNDATIONS, GLOSSARY, ROUTES, START, exhibitsOf, isGroup, isHeading, type Exhibit, type Group, type Mount, type View } from './exhibits/registry'

// a Chinese reader's text arrives before anything is drawn. If it cannot be fetched (a deploy renamed its chunk, or the
// network failed), reload once for the new names as go() does for a page's code, then carry on in English
try { await loadLang(lang) } catch (err) {
  if (reloadOnce()) await new Promise(() => {}) // wait for the new document without mounting this one
  console.error(err)
  fallBackToEnglish()
}
// the page's text in the page file is for search engines and readers with scripts off (scripts/pages.mjs); the app
// draws the page instead (the list of pages in the rail is replaced when the rail is drawn)
document.querySelector('.static-page')?.remove()

registerFonts()
// light / dark: follow the system until the reader picks one
const themeBtn = document.querySelector('.theme-btn') as HTMLButtonElement
const THEMES = ['system', 'light', 'dark'] as const
function applyTheme(t: string) {
  if (t === 'light' || t === 'dark') document.documentElement.dataset.theme = t
  else delete document.documentElement.dataset.theme
  themeBtn.textContent = tr(t === 'light' ? '☀ Light' : t === 'dark' ? '☾ Dark' : '◐ System theme')
  themeBtn.setAttribute('aria-label', tr(`Theme: ${t}. Click to change.`))
}
function tr(s: string) { return t(s) }
applyTheme(pref.get('theme') ?? 'system')
themeBtn.addEventListener('click', () => {
  const next = THEMES[(THEMES.indexOf((pref.get('theme') ?? 'system') as (typeof THEMES)[number]) + 1) % THEMES.length]
  pref.set('theme', next); applyTheme(next)
})
// ?embed=1 drops the rail and tour chrome, for an iframe in slides or a course page
if (getParams().get('embed') === '1') document.querySelector('.app')!.classList.add('embed')
// presentation mode: no rail, larger captions; the Exit button (the rail and its Present button are hidden) or Escape
// leaves it, and focus moves between the two buttons so a keyboard reader is never left on a hidden one
const presentBtn = document.querySelector('.present-btn') as HTMLButtonElement
const exitBtn = document.querySelector('.present-exit') as HTMLButtonElement
const setPresent = (on: boolean) => {
  document.querySelector('.app')!.classList.toggle('present', on)
  presentBtn.setAttribute('aria-pressed', String(on))
  ;(on ? exitBtn : presentBtn).focus()
  poke()
}
presentBtn.addEventListener('click', () => setPresent(true))
exitBtn.addEventListener('click', () => setPresent(false))
window.addEventListener('keydown', (e) => { if (e.key === 'Escape' && document.querySelector('.app.present')) setPresent(false) })
/** The page on screen (set by the router below; read earlier by the skip link and the language switch). */
let current: { route: string; root: HTMLElement; destroy: () => void } | null = null
// the skip link lands on the current page's title
;(document.querySelector('.skip') as HTMLButtonElement).addEventListener('click', () => {
  const h1 = current?.root.querySelector('h1') as HTMLElement | null
  if (h1) { h1.tabIndex = -1; h1.focus() }
})
/* ---------- language: the fixed text of the page, and the switch ---------- */
const langBtn = document.querySelector('.lang-btn') as HTMLAnchorElement
/** The query that names what the page on screen shows (a model's id), kept by the switch to the other language. */
let headQs = ''
function syncLangLink(route: string) {
  langBtn.href = otherLangHref(route || 'home', headQs)
  langBtn.hreflang = lang === 'en' ? 'zh-Hans' : 'en'
}
/** Elements marked data-t (text), data-t-html (markup), data-t-title and data-t-aria keep their English in data-en*. */
function applyStatic() {
  document.querySelectorAll<HTMLElement>('[data-t], [data-t-html]').forEach((el) => {
    const html = el.hasAttribute('data-t-html')
    el.dataset.en ??= html ? el.innerHTML : el.textContent ?? ''
    if (html) el.innerHTML = t(el.dataset.en); else el.textContent = t(el.dataset.en)
  })
  document.querySelectorAll<HTMLElement>('[data-t-title]').forEach((el) => { el.dataset.enTitle ??= el.title; el.title = t(el.dataset.enTitle) })
  document.querySelectorAll<HTMLElement>('[data-t-aria]').forEach((el) => { el.dataset.enAria ??= el.getAttribute('aria-label') ?? ''; el.setAttribute('aria-label', t(el.dataset.enAria)) })
  // the switch names the other language, in that language
  langBtn.textContent = lang === 'en' ? '中文' : 'English'
  langBtn.lang = lang === 'en' ? 'zh-CN' : 'en'
  langBtn.setAttribute('aria-label', lang === 'en' ? '切换到中文' : 'Switch to English')
  syncLangLink(current?.route ?? readAddress().route)
}
applyStatic()
// Home and the rail share the same chunk, including its recovery path.
let switching = false
document.addEventListener('click', (e) => {
  if (!plainClick(e) || !(e.target as Element).closest?.('.lang-btn, .home-lang')) return
  e.preventDefault()
  if (switching) return
  if (lang === 'zh') { setLang('en'); return }
  // the Chinese chunk may be gone after a deploy (a later click fetches it again): reload once, into Chinese, for the new one
  switching = true
  loadLang('zh').then(() => setLang('zh'), (err) => {
    pref.set('lang', 'zh')
    if (!reloadOnce()) console.error(err)
  }).finally(() => { switching = false })
})
onLang(() => {
  // the address follows the language: /zh/… for Chinese
  const { route, qs } = readAddress()
  try { history.replaceState(history.state, '', routeHref(route || 'home', qs)) } catch { /* sandboxed frames may refuse */ }
  brand.href = routeHref('home')
  applyStatic()
  applyTheme(pref.get('theme') ?? 'system')
  syncRailBtn()
  remount()
})
// dev only: the harvest used to list every string a page shows (see scripts/i18n-harvest.mjs)
if (import.meta.env.DEV) import('./exhibits/learn').then(({ learnTexts }) => Object.assign(window, { __tt: { harvest, t, setLang, learnTexts } }))
if (pref.get('palette') === 'cvd') document.documentElement.dataset.palette = 'cvd'
watchTheme(poke)
// canvases drawn before a font arrived redraw with it
document.fonts?.addEventListener('loadingdone', poke)

const railNav = document.querySelector('.nav') as HTMLElement
const main = document.querySelector('.main') as HTMLElement
const app = document.querySelector('.app') as HTMLElement
// the logo opens the opening animation again
const brand = document.querySelector('.brand') as HTMLAnchorElement
brand.href = routeHref('home')
brand.addEventListener('click', (e) => { if (plainClick(e)) { e.preventDefault(); go('home') } })

/* ---------- rail: collapsible on wide screens, a drawer on phones ---------- */
const railBtn = document.querySelector('.rail-btn') as HTMLButtonElement
const phone = matchMedia('(max-width: 860px)')
function syncRailBtn() {
  const openNow = phone.matches ? app.classList.contains('menu-open') : !app.classList.contains('collapsed')
  railBtn.setAttribute('aria-expanded', String(openNow))
  railBtn.textContent = phone.matches ? t(openNow ? 'Close' : 'Menu') : openNow ? '‹' : '›'
  railBtn.setAttribute('aria-label', t(phone.matches ? (openNow ? 'Close the menu' : 'Open the menu') : openNow ? 'Collapse the sidebar' : 'Expand the sidebar'))
}
if (pref.get('rail') === 'collapsed') app.classList.add('collapsed')
railBtn.addEventListener('click', () => {
  if (phone.matches) {
    // opening the drawer shows the page the reader is on
    if (app.classList.toggle('menu-open')) requestAnimationFrame(() => {
      const nav = document.querySelector('.rail .nav'), el = nav?.querySelector('[aria-current="page"]')
      if (nav && el) nav.scrollTop += el.getBoundingClientRect().top - nav.getBoundingClientRect().top - nav.clientHeight / 2
    })
  } else pref.set('rail', app.classList.toggle('collapsed') ? 'collapsed' : 'open')
  syncRailBtn()
})
// the drawer also closes with Escape or a tap on the page around it
const closeDrawer = () => { if (app.classList.contains('menu-open')) { app.classList.remove('menu-open'); syncRailBtn() } }
window.addEventListener('keydown', (e) => { if (e.key === 'Escape' && app.classList.contains('menu-open')) { closeDrawer(); railBtn.focus() } })
document.addEventListener('pointerdown', (e) => { if (!(e.target as Element).closest?.('.rail')) closeDrawer() })
/** On phones and tablets the rail's footer is hidden: its theme and Present buttons go to the end of the drawer instead. */
const footBtns = document.querySelector('.foot-btns') as HTMLElement, railFoot = document.querySelector('.rail-foot') as HTMLElement
function placeFootBtns() {
  if (phone.matches) { if (footBtns.parentElement !== railNav) railNav.appendChild(footBtns) }
  else if (footBtns.parentElement !== railFoot) railFoot.appendChild(footBtns)
}
phone.addEventListener('change', () => { syncRailBtn(); placeFootBtns() })
syncRailBtn()

/* ---------- rail ---------- */
/** Categories that are open: those the reader opened, and the one holding a page when the reader arrives on it (it folds like the rest). */
const open = new Set<string>(['anatomy'])
/** The page whose category was last opened for it, so that a redraw on the same page does not reopen a folded category. */
let openedFor = ''

function exhibitLink(ex: Exhibit, active: string): HTMLElement {
  const li = document.createElement('li')
  const el = document.createElement(ex.route ? 'a' : 'div')
  el.className = 'ex' + (ex.route ? '' : ' soon')
  // the name only: what the page is about is on the page (the subtitle stays as a tooltip)
  el.innerHTML = '<span></span>'
  el.querySelector('span')!.textContent = t(ex.name)
  el.title = t(ex.tag).replace(/_\{?([^}\s·]+)\}?/g, '$1')
  if (!ex.route) {
    el.insertAdjacentHTML('beforeend', `<em class="soon-pill">${t('soon')}<span class="sr-only"> ${t('(coming soon)')}</span></em>`)
    el.title = t('In progress')
  } else {
    // how far this reader got: a check when every step was seen, else a fraction
    const pg = progress(ex.route)
    if (pg.of && pg.seen >= pg.of) el.insertAdjacentHTML('beforeend', `<em class="done" title="${t('Every step seen')}">✓<span class="sr-only"> ${t('seen')}</span></em>`)
    else if (pg.seen) el.insertAdjacentHTML('beforeend', `<em class="part" title="${t('Steps seen')}">${pg.seen}/${pg.of}<span class="sr-only"> ${t('steps seen')}</span></em>`)
  }
  if (ex.route) {
    const a = el as HTMLAnchorElement
    a.href = routeHref(ex.route)
    // fetch the page's code as soon as the pointer is on its way
    a.addEventListener('pointerenter', () => { ROUTES[ex.route!]?.().catch(() => {}) }, { once: true })
    if (ex.route === active) a.setAttribute('aria-current', 'page')
    a.addEventListener('click', (e) => { if (plainClick(e)) { e.preventDefault(); go(ex.route!) } })
  }
  li.appendChild(el)
  if (ex.children?.length) {
    // a page's steps: listed until the reader folds them, on any page, with the chevron
    const isOpen = fam.get(ex.name) ?? true
    chevron(el, ex.name, isOpen, active)
    if (isOpen) {
      const kids = document.createElement('ul')
      kids.className = 'kids'
      ex.children.forEach((c) => kids.appendChild(exhibitLink(c, active)))
      li.appendChild(kids)
    }
  }
  if (ex.route && ex.views?.length) {
    // a page with a list under it (a family's models): its link opens the page and the list; again on that page, it folds the list.
    const isOpen = viewsOpen(ex.name, ex.viewRoute ?? ex.route, ex.views, active, ex.route)
    chevron(el, ex.name, isOpen, active)
    el.addEventListener('click', (e) => {
      if (!plainClick(e as MouseEvent)) return
      fam.set(ex.name, active === ex.route ? !isOpen : true)
      if (active === ex.route) renderRail(active)
    })
    if (isOpen) li.appendChild(viewList(ex.viewRoute ?? ex.route, ex.views, active))
  }
  return li
}
/** The chevron after an entry's name: it opens and folds the list under the entry, from any page, without going anywhere. */
function chevron(el: HTMLElement, name: string, isOpen: boolean, active: string) {
  el.setAttribute('aria-expanded', String(isOpen))
  el.querySelector('span')!.insertAdjacentHTML('beforeend', `<i class="tog" title="${t(isOpen ? 'Fold the list' : 'Open the list')}"><i class="chev" aria-hidden="true"></i></i>`)
  el.addEventListener('click', (e) => {
    if (!(e.target as HTMLElement).closest('.tog')) return
    e.preventDefault(); e.stopImmediatePropagation()
    fam.set(name, !isOpen)
    renderRail(active)
  }, true)
}
/** Lists the reader opened or folded, by name. Until then a list is open on its own page and while it holds the view on screen. */
const fam = new Map<string, boolean>()
/** The view of `route` on screen, by its query's a (none on the library's own page, which shows DEFAULT_MODEL unnamed). */
const viewOnScreen = (route: string, active: string) =>
  active === route ? `a=${new URLSearchParams(readAddress().qs).get('a') ?? DEFAULT_MODEL}` : null
const viewsOpen = (name: string, route: string, views: View[], active: string, own?: string) =>
  fam.get(name) ?? (active === own || views.some((v) => v.query === viewOnScreen(route, active)))
function viewList(route: string, views: View[], active: string): HTMLElement {
  const kids = document.createElement('ul')
  kids.className = 'kids'
  const cur = viewOnScreen(route, active)
  for (const v of views) {
    const li = document.createElement('li')
    const a = document.createElement('a')
    a.className = 'ex'
    a.innerHTML = '<span></span>'
    a.querySelector('span')!.textContent = t(v.name)
    if (v.tag) a.title = t(v.tag)
    a.href = routeHref(route, v.query)
    if (v.query === cur) a.setAttribute('aria-current', 'page')
    a.addEventListener('pointerenter', () => { ROUTES[route]?.().catch(() => {}) }, { once: true })
    a.addEventListener('click', (e) => { if (plainClick(e)) { e.preventDefault(); go(`${route}?${v.query}`) } })
    li.appendChild(a)
    kids.appendChild(li)
  }
  return kids
}
/** A family with no page of its own: a button that opens its models. */
function groupEntry(g: Group, active: string): HTMLElement {
  const li = document.createElement('li')
  const isOpen = viewsOpen(g.group, g.viewRoute, g.views, active)
  const b = document.createElement('button')
  b.type = 'button'
  b.className = 'ex fam'
  b.dataset.fam = g.group
  b.title = t(g.tag)
  b.setAttribute('aria-expanded', String(isOpen))
  b.innerHTML = '<span></span>'
  b.querySelector('span')!.textContent = t(g.group)
  b.querySelector('span')!.insertAdjacentHTML('beforeend', '<i class="tog"><i class="chev" aria-hidden="true"></i></i>')
  b.addEventListener('click', () => {
    fam.set(g.group, !isOpen)
    renderRail(active)
  })
  li.appendChild(b)
  if (isOpen) li.appendChild(viewList(g.viewRoute, g.views, active))
  return li
}

function renderRail(active: string) {
  // the rail is rebuilt, so remember what had focus in it and give focus back afterwards
  const had = railNav.contains(document.activeElement) ? document.activeElement as HTMLElement : null
  const key = had?.getAttribute('href') ?? (had?.dataset.cat ? 'cat:' + had.dataset.cat : had?.dataset.fam ? 'fam:' + had.dataset.fam : null)
  railNav.innerHTML = ''
  const start = document.createElement('ul')
  start.className = 'start-link'
  start.append(exhibitLink(START, active), exhibitLink(FOUNDATIONS, active), exhibitLink(GLOSSARY, active))
  railNav.appendChild(start)
  for (const cat of CATEGORIES) {
    const every = exhibitsOf(cat), all = every.filter((e) => !e.hidden), live = all.filter((e) => e.route).length
    if (active !== openedFor && every.some((e) => e.route === active)) open.add(cat.id)
    const isOpen = open.has(cat.id)
    const sec = document.createElement('section')
    sec.className = 'group'
    const h = document.createElement('button')
    h.className = 'cat'
    h.type = 'button'
    h.setAttribute('aria-expanded', String(isOpen))
    h.innerHTML = '<span class="chev" aria-hidden="true"></span><span class="t"></span><span class="n"></span>'
    h.querySelector('.t')!.textContent = t(cat.title)
    h.querySelector('.n')!.textContent = `${live} / ${all.length}`
    h.querySelector('.n')!.setAttribute('aria-label', t(`${live} of ${all.length} live`))
    h.dataset.cat = cat.id
    h.addEventListener('click', () => { if (open.has(cat.id)) open.delete(cat.id); else open.add(cat.id); renderRail(active) })
    const ul = document.createElement('ul')
    ul.hidden = !isOpen
    for (const e of cat.entries) {
      if (isHeading(e)) {
        const li = document.createElement('li')
        li.className = 'subh'
        li.textContent = t(e.heading)
        ul.appendChild(li)
      } else if (isGroup(e)) ul.appendChild(groupEntry(e, active))
      else if (!e.hidden) ul.appendChild(exhibitLink(e, active))
    }
    sec.append(h, ul)
    railNav.appendChild(sec)
  }
  openedFor = active
  placeFootBtns()
  if (key) (railNav.querySelector(key.startsWith('cat:') ? `[data-cat="${key.slice(4)}"]` : key.startsWith('fam:') ? `[data-fam="${key.slice(4)}"]` : `[href="${key}"]`) as HTMLElement | null)?.focus()
}

/* ---------- the tour: previous / next ---------- */
/** Reading order across pages; the steps inside the model are numbered. */
const TOUR = ['start', 'foundations', 'anatomy', 'anatomy/tokenizer', 'anatomy/embedding', 'anatomy/layernorm', 'anatomy/attention', 'anatomy/mlp', 'anatomy/unembed', 'training/loss', 'training/backprop', 'training/optimizer', 'training/tokenizer', 'training/scaling', 'training/sft', 'training/dpo', 'training/lora', 'training/distill', 'lineage/transformer-2017', 'lineage/llama', 'lineage/mixtral', 'lineage/deepseek', 'lineage/bert', 'lineage/t5', 'lineage/vit', 'lineage/clip', 'lineage/dit', 'lineage/text-diffusion', 'lineage/mamba', 'lineage/hybrid', 'models', 'serving/kv-cache', 'serving/flashattention', 'serving/pagedattention', 'serving/prefix-caching', 'serving/continuous-batching', 'serving/speculative-decoding', 'serving/structured-output', 'serving/quantization', 'agents/in-context', 'agents/reasoning', 'agents/react', 'agents/tool-calling', 'agents/mcp', 'agents/rag', 'agents/multi-agent', 'agents/context', 'agents/harness']
const STEPS = TOUR.filter((r) => r.startsWith('anatomy/'))
const nameOf = (route: string) => [START, FOUNDATIONS, GLOSSARY, ...CATEGORIES.flatMap(exhibitsOf)].find((e) => e.route === route)?.name ?? route
const tourStep = (route: string, dir: number) => { const i = TOUR.indexOf(route); return i < 0 ? null : TOUR[i + dir] ?? null }

/** Top right of the page header: the step number and the previous and next pages of the tour. */
function chapterNav(route: string, root: HTMLElement) {
  const head = root.querySelector('.head')
  if (!head || !TOUR.includes(route)) return
  const row = document.createElement('nav')
  row.className = 'chapnav'
  row.setAttribute('aria-label', t('Tour'))
  const n = STEPS.indexOf(route)
  if (n >= 0) { const c = document.createElement('span'); c.className = 'count'; c.textContent = t(`step ${n + 1} of ${STEPS.length}`); row.appendChild(c) }
  for (const [dir, label] of [[-1, (t: string) => `‹ ${t}`], [1, (t: string) => `${t} ›`]] as const) {
    const to = tourStep(route, dir)
    if (!to) continue
    const a = document.createElement('a')
    a.href = routeHref(to)
    a.className = dir < 0 ? 'chap prev' : 'chap next'
    a.textContent = label(t(nameOf(to)))
    a.title = t(dir < 0 ? 'Previous page (Shift + ←)' : 'Next page (Shift + →)')
    a.addEventListener('click', (e) => { if (plainClick(e)) { e.preventDefault(); go(to) } })
    row.appendChild(a)
  }
  head.prepend(row)
  if (route.startsWith('anatomy')) pipeline(route, head)
}

/** Where this step sits in the forward pass: a clickable strip under the title. */
const PIPE: [string, string][] = [['tokenize', 'anatomy/tokenizer'], ['embed', 'anatomy/embedding'], ['ln', 'anatomy/layernorm'], ['attn', 'anatomy/attention'], ['ln', 'anatomy/layernorm'], ['mlp', 'anatomy/mlp'], ['× 12', 'anatomy'], ['ln_f · unembed · sample', 'anatomy/unembed']]
function pipeline(route: string, head: Element) {
  const strip = document.createElement('nav')
  strip.className = 'pipeline'
  strip.setAttribute('aria-label', t('Where this step sits in the forward pass'))
  PIPE.forEach(([label, to], i) => {
    if (i) strip.insertAdjacentHTML('beforeend', '<span class="sep" aria-hidden="true">→</span>')
    const a = document.createElement('a')
    a.href = routeHref(to)
    a.innerHTML = rich(t(label))
    if (to === route && !(label === 'ln' && i === 4)) a.setAttribute('aria-current', 'step')
    a.addEventListener('click', (e) => { if (plainClick(e)) { e.preventDefault(); go(to) } })
    strip.appendChild(a)
  })
  head.appendChild(strip)
}

window.addEventListener('keydown', (e) => {
  const tag = (e.target as HTMLElement).tagName
  if (!e.shiftKey || e.altKey || e.ctrlKey || e.metaKey || tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || !current) return
  const to = e.key === 'ArrowRight' ? tourStep(current.route, 1) : e.key === 'ArrowLeft' ? tourStep(current.route, -1) : null
  if (to) { e.preventDefault(); go(to) }
})

/** "Save frame": the drawing as it is now, as a PNG. */
function saveButton(route: string, root: HTMLElement) {
  const cv = root.querySelector('.stage canvas') as HTMLCanvasElement | null, meta = root.querySelector('.controls .meta')
  // the single-file preview runs where pages may not download files, so it has no Save button
  if (!cv || !meta || import.meta.env.MODE === 'artifact') return
  const b = document.createElement('button')
  b.type = 'button'; b.className = 'cycle'; b.textContent = t('Save frame'); b.title = t('Download the drawing as a PNG')
  b.addEventListener('click', () => cv.toBlob((blob) => {
    if (!blob) return
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob); a.download = `token-trails-${route.replace(/\//g, '-')}.png`
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000)
  }))
  meta.appendChild(b)
}

/* ---------- router ---------- */

/** A path that named no page, shown as a notice on the page put in its place. */
let missed = ''
/** The route (and ?query) in the address; old #/ links, old prefixes and unknown routes are rewritten in place. */
function parse(): string {
  let { route: h, qs } = readAddress()
  let fix = (!HASH_ROUTES && location.hash.startsWith('#/')) || oldModelAddress()
  if (!HASH_ROUTES) {
    // the path names the language: a reader who chose Chinese is taken to /zh/…, and ?lang= has done its work
    const q = new URLSearchParams(qs)
    if (q.has('lang')) { q.delete('lang'); qs = q.toString(); fix = true }
    // reloadOnce()'s cache-busting mark has done its work
    if (q.has('_r')) { q.delete('_r'); qs = q.toString(); fix = true }
    if (pathIsZh() !== (lang === 'zh')) fix = true
  }
  // the library's old address without a model is the library itself
  if (h === 'lineage/compare' && !new URLSearchParams(qs).get('a')) { h = 'models'; fix = true }
  for (const [from, to] of ALIASES) {
    if (h !== from && !h.startsWith(from + '/')) continue
    h = to + h.slice(from.length); fix = true
  }
  if (!h) h = DEFAULT_ROUTE
  // an address that names no page: the start of the tour, with a word that the page asked for does not exist
  if (!Object.hasOwn(ROUTES, h)) { missed = h; h = 'start'; qs = ''; fix = true }
  if (fix) try { history.replaceState(null, '', routeHref(h, qs)) } catch { /* sandboxed frames may refuse */ }
  return h + (qs ? '?' + qs : '')
}

const depth = (r: string) => r.split('/').length

/** The head of the page on screen: title, description, canonical address and its other language, share-card tags. */
function writeHead(route: string, m: PageMeta) {
  headQs = m.qs
  syncLangLink(route)
  document.title = m.title
  if (m.desc) document.querySelector('meta[name="description"]')?.setAttribute('content', m.desc)
  if (HASH_ROUTES) return
  const origin = 'https://tokentrails.org'
  const enUrl = origin + routeHrefIn(route, false, m.qs), zhUrl = origin + routeHrefIn(route, true, m.qs)
  const curUrl = lang === 'zh' ? zhUrl : enUrl
  const set = (sel: string, v: string) => document.querySelector(sel)?.setAttribute(sel.startsWith('link') ? 'href' : 'content', v)
  set('link[rel="canonical"]', curUrl)
  set('link[rel="alternate"][hreflang="en"]', enUrl)
  set('link[rel="alternate"][hreflang="zh-Hans"]', zhUrl)
  set('link[rel="alternate"][hreflang="x-default"]', enUrl)
  set('meta[property="og:type"]', route === 'home' ? 'website' : 'article')
  set('meta[property="og:locale"]', lang === 'zh' ? 'zh_CN' : 'en_US')
  set('meta[property="og:locale:alternate"]', lang === 'zh' ? 'en_US' : 'zh_CN')
  set('meta[property="og:title"]', m.title)
  set('meta[property="og:url"]', curUrl)
  set('meta[name="twitter:title"]', m.title)
  if (m.desc) { set('meta[property="og:description"]', m.desc); set('meta[name="twitter:description"]', m.desc) }
}

let navTicket = 0
/** The page mounted last (kept across a language switch's remount), and whether a pushed address is waiting for its page. */
let lastRoute: string | null = null, pendingPush = false
/** Open a route, e.g. 'anatomy/unembed' or 'anatomy/unembed?phase=sample' to start at a phase. */
async function go(target: string, origin?: { x: number; y: number }, push = true) {
  const [route, qs] = target.split('?')
  if (!Object.hasOwn(ROUTES, route)) return
  const load = ROUTES[route]
  // A rail click restarts the page. Back/Forward already moved the history cursor:
  // mount from that entry's full query even when both entries share a route.
  if (push && current?.route === route) {
    ++navTicket
    if (pendingPush) {
      pendingPush = false
      // A bare link cancels the departure. A model link needs its own entry in that slot.
      if (!qs) try { history.back(); return } catch { /* fall through */ }
    }
    const at = readAddress()
    if ((at.route || 'home') !== route) try { history.replaceState(history.state, '', routeHref(route, qs)) } catch { /* sandboxed frames may refuse */ }
    // another model from the rail is a page of its own (/models/<id>/): its own history entry, so Back returns to the last
    else if (qs && new URLSearchParams(qs).get('a') !== new URLSearchParams(at.qs).get('a')) try { history.pushState({ prev: route }, '', routeHref(route, qs)) } catch { /* sandboxed frames may refuse */ }
    // the page starts over; a query is the state to start in (a rail link to one of the page's views)
    current.root.dispatchEvent(new CustomEvent('tt-restart', { detail: qs ?? '' }))
    // the rail marks the view now on screen; on a phone the drawer closes, as for any other page
    app.classList.remove('menu-open'); syncRailBtn()
    renderRail(route); return
  }
  if (push) {
    // "← Forward pass" and the like: if that is where we came from, go back instead of stacking history
    if (!qs && history.state?.prev === route) { try { history.back(); return } catch { /* fall through */ } }
    // Only the most recent in-flight page can mount. Keep one provisional history entry
    // so cancelling or going Back always returns to the last page that actually opened.
    try {
      if (pendingPush) history.replaceState(history.state, '', routeHref(route, qs))
      else history.pushState({ prev: current?.route ?? null }, '', routeHref(route, qs))
      pendingPush = true
    } catch { /* sandboxed frames may refuse */ }
  } else pendingPush = false
  // each page is its own chunk: wait for its code; a newer navigation that starts meanwhile wins
  const ticket = ++navTicket
  let mount: Mount | null = null
  let loadErr: unknown = null
  try { mount = await load() } catch (err) {
    if (ticket !== navTicket) return
    // after a deploy the old chunk names are gone: reload once for the new ones
    if (reloadOnce()) return
    loadErr = err
  }
  if (ticket !== navTicket) return
  pendingPush = false
  // the step to open on, and the page before
  openAtPhase(new URLSearchParams(qs ?? '').get('phase'), lastRoute)
  harvest.route = route
  // Retire a reused route before its replacement reads or writes the same address.
  if (current?.route === route) {
    current.destroy(); current.root.remove()
    current = null
  }
  const old = current
  const root = document.createElement('div')
  root.className = 'view'
  main.appendChild(root)
  let destroy: () => void
  metaWriter(null); takeMeta()
  try {
    if (!mount) throw loadErr ?? new Error(`no code for ${route}`)
    destroy = mount(root, go)
    lastRoute = route
  } catch (err) {
    // a page that fails to start says so instead of leaving a blank screen
    console.error(err)
    root.innerHTML = `<header class="head"><div><p class="eyebrow">${t('Something went wrong')}</p><div class="titlebar"><h1>${t('This page did not load')}</h1></div><p class="start-body">${t('Try reloading the page; the error is in the browser console.')}</p><p class="err-line"><button class="theme-btn err-reload" type="button">${t('Reload')}</button> <code></code></p></div></header>`
    // the error itself, so a screenshot says what failed
    const code = root.querySelector('.err-line code')!
    code.textContent = String((err as Error)?.message ?? err).slice(0, 300)
    root.querySelector('.err-reload')!.addEventListener('click', () => freshLoad())
    destroy = () => {}
  }
  openAtPhase(null)
  chapterNav(route, root)
  saveButton(route, root)
  current = { route, root, destroy }
  // the title and description search results show (exhibits/seo.ts), in the reader's language
  const seo = SEO[route], cat = CATEGORIES.find((c) => exhibitsOf(c).some((e) => e.route === route))?.title
  const title = seo ? (route === 'home' ? t(seo[0]) : `${t(seo[0])} · Token Trails`) : [t(nameOf(route)), cat && t(cat), 'Token Trails'].filter(Boolean).join(' · ')
  writeHead(route, takeMeta() ?? { title, desc: seo ? t(seo[1]) : '', qs: '' })
  metaWriter((m) => writeHead(route, m))
  syncLangLink(route)
  // the opening animation has the whole window: no rail
  app.classList.toggle('home', route === 'home')
  if (missed) {
    const n = document.createElement('p')
    n.className = 'not-found'; n.setAttribute('role', 'status')
    n.textContent = tf('There is no page at {}. Here is the start of the tour.', `/${missed}/`)
    root.prepend(n); missed = ''
  }

  app.classList.remove('menu-open'); syncRailBtn()
  renderRail(route)
  // the next page of the tour is the likeliest next click: fetch its code while the reader reads this one
  const next = tourStep(route, 1)
  if (next) (window.requestIdleCallback ?? ((f: () => void) => setTimeout(f, 1500)))(() => { ROUTES[next]?.().catch(() => {}) })
  if (old) {
    old.root.inert = true // the leaving view can no longer take focus or be read
    // move focus to the new page's title so keyboard and screen-reader users land on it
    const h1 = root.querySelector('h1')
    if (h1 && push) { h1.tabIndex = -1; h1.focus({ preventScroll: true }) }
    transition(old, root, depth(route) >= depth(old.route) ? 'in' : 'out', origin)
  }
}

/** Zoom the old stage toward the clicked point (or away from it) while the views crossfade. */
function transition(old: { root: HTMLElement; destroy: () => void }, next: HTMLElement, dir: 'in' | 'out', origin?: { x: number; y: number }) {
  const done = () => { old.destroy(); old.root.remove() }
  if (reducedMotion()) { done(); return }
  old.root.classList.add('leaving')
  const ease = 'cubic-bezier(.45,0,.2,1)'
  const oldStage = old.root.querySelector('.stage') as HTMLElement | null
  const newStage = next.querySelector('.stage') as HTMLElement | null
  if (oldStage) {
    const r = oldStage.getBoundingClientRect()
    const ox = origin ? origin.x - r.left : r.width / 2, oy = origin ? origin.y - r.top : r.height / 2
    oldStage.style.transformOrigin = `${ox}px ${oy}px`
    oldStage.animate([{ transform: 'scale(1)' }, { transform: dir === 'in' ? 'scale(2.6)' : 'scale(0.86)' }], { duration: 520, easing: ease, fill: 'forwards' })
  }
  old.root.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 420, easing: ease, fill: 'forwards' })
  next.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 460, delay: 160, easing: ease, fill: 'backwards' })
  newStage?.animate([{ transform: dir === 'in' ? 'scale(0.94)' : 'scale(1.12)' }, { transform: 'scale(1)' }], { duration: 620, delay: 120, easing: ease, fill: 'backwards' })
  setTimeout(done, 540)
}

/** Rebuild the current page where it is (after a language switch): same route, same step. */
function remount() {
  if (!current) return
  const { route, qs } = readAddress(), target = (route || current.route) + (qs ? '?' + qs : '')
  const old = current
  current = null
  old.destroy(); old.root.remove()
  go(target, undefined, false)
}

/**
 * Reload the page when a page's code fails to load, as after a deploy renamed the chunks: once a minute at most, so a
 * page that fails for another reason shows its error instead of reloading for ever. Even a successful
 * mount can follow a failed language import, so let the timestamp expire on its own.
 */
function reloadOnce(): boolean {
  try {
    const at = Number(sessionStorage.getItem('tt-reloaded') ?? 0)
    if (Date.now() - at < 60_000) return false
    sessionStorage.setItem('tt-reloaded', String(Date.now()))
  } catch { return false }
  freshLoad()
  return true
}
/** Load this address again past any cached copy of the page file (a plain reload can reuse one that names old chunks). */
function freshLoad() {
  if (HASH_ROUTES) { location.reload(); return }
  const u = new URL(location.href)
  u.searchParams.set('_r', String(Date.now()))
  location.replace(u.href)
}
window.addEventListener('popstate', () => go(parse(), undefined, false))
go(parse(), undefined, false)
