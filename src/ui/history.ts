import { activePlayer } from '../core/player'

interface Page {
  route: string
  top: number
  focus?: string
  panel?: string
  expanded?: boolean
  readout?: boolean
  settings?: boolean
  frame?: { time: number; phase: string; playing: boolean }
}

// Store view details only in memory. The URL carries the shareable exhibit parameters.
const pages = new Map<string, Page>()
history.scrollRestoration = 'manual'

export function remember(root: HTMLElement) {
  const p = activePlayer
  const key = root.dataset.entry
  if (!key) return
  const focus = document.activeElement
  pages.set(key, {
    route: root.dataset.route!,
    top: scrollY,
    focus: focus && root.contains(focus) ? (focus.getAttribute('href') ?? undefined) : undefined,
    frame: p ? { time: p.t, phase: p.cur().id, playing: p.playing } : undefined,
    panel: root.querySelector<HTMLElement>('.tabs [aria-pressed="true"]')?.dataset.tab,
    expanded: !!root.querySelector('.cap-text:not(.clamp)'),
    readout: !!root.querySelector('.readout[open]'),
    settings: !!root.querySelector('.settings:not([hidden])'),
  })
  if (pages.size > 100) pages.delete(pages.keys().next().value!)
}

export function restore(root: HTMLElement, keep: boolean) {
  let key = history.state?.ttEntry
  if (!key) {
    key = Date.now().toString(36) + Math.random().toString(36)
    try {
      history.replaceState({ ...history.state, ttEntry: key }, '')
    } catch {
      /* embedded */
    }
  }
  root.dataset.entry = key
  const page = pages.get(key)
  if (!page || page.route !== root.dataset.route) {
    window.scrollTo(0, 0)
    return
  }
  const p = activePlayer
  if (page.frame && p && p.cur().id === page.frame.phase) {
    p.seek(page.frame.time)
    p.setPlaying(keep && page.frame.playing)
    p.updateUI()
    if (page.panel && page.panel !== 'flow') root.querySelector<HTMLElement>(`[data-tab="${page.panel}"]`)?.click()
    if (page.readout) root.querySelector('.readout')?.setAttribute('open', '')
    if (page.expanded) root.querySelector<HTMLElement>('.readmore')?.click()
    if (page.settings) root.querySelector<HTMLElement>('.tune')?.click()
  }
  if (!keep && page.focus)
    Array.from(root.querySelectorAll('a'))
      .find((a) => a.getAttribute('href') === page.focus)
      ?.focus({ preventScroll: true })
  window.scrollTo(0, page.top)
  if (page.top)
    requestAnimationFrame(() => {
      if (root.isConnected) window.scrollTo(0, page.top)
    })
}
