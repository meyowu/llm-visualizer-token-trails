import { localizeCanvas, t } from './i18n'
import { C, rgba } from './theme'

/**
 * A DPR-aware canvas that fills its host element. The drawing surface never shrinks below
 * minW × minH: a narrower host shows it scaled down to fit the width, and on phones a toggle
 * shows it at full size, scrolling sideways.
 */
export class Stage {
  readonly canvas: HTMLCanvasElement
  readonly ctx: CanvasRenderingContext2D
  W = 0
  H = 0
  dpr = 1
  onResize: (() => void) | null = null
  private ro: ResizeObserver
  private resizeFrame = 0
  private scroll: HTMLElement
  private zoomBtn: HTMLButtonElement
  /** On narrow screens: true shows the drawing at full size (scrolls), false scales it to fit. */
  private full = false
  /** Under the drawing on narrow screens: the full-size toggle and, on a phone held upright, a tip to turn it. */
  private zoomRow: HTMLDivElement
  private tip: HTMLSpanElement
  private life = new AbortController()
  /** Aborted by destroy(): listeners outside the page's own elements (document, matchMedia) pass it, so a left page is let go. */
  readonly signal = this.life.signal

  constructor(private host: HTMLElement, private minW: number, private minH: number, label: string) {
    this.scroll = document.createElement('div')
    this.scroll.className = 'stage-scroll'
    this.canvas = document.createElement('canvas')
    this.canvas.setAttribute('role', 'img')
    this.canvas.setAttribute('aria-label', t(label))
    this.scroll.appendChild(this.canvas)
    this.zoomBtn = document.createElement('button')
    this.zoomBtn.type = 'button'
    this.zoomBtn.className = 'stage-zoom'
    this.zoomBtn.addEventListener('click', () => { this.full = !this.full; this.resize() })
    this.tip = document.createElement('span')
    this.tip.className = 'stage-tip'
    this.zoomRow = document.createElement('div')
    this.zoomRow.className = 'stage-zoom-row'
    this.zoomRow.hidden = true
    this.zoomRow.append(this.tip, this.zoomBtn)
    host.append(this.scroll, this.zoomRow)
    this.scroll.addEventListener('scroll', () => this.edges(), { passive: true })
    this.ctx = this.canvas.getContext('2d')!
    localizeCanvas(this.ctx)
    // resize() can change the observed host's height. Write it outside the delivery cycle.
    this.ro = new ResizeObserver(() => {
      if (!this.resizeFrame) this.resizeFrame = requestAnimationFrame(() => { this.resizeFrame = 0; this.resize() })
    })
    this.ro.observe(host)
    this.watchDpr()
    // a taller or shorter window changes the room for the drawing without resizing its host
    addEventListener('resize', () => this.resize(), { signal: this.signal })
    this.resize()
  }

  resize() {
    // layout size, not getBoundingClientRect: that includes the transforms of the page transition
    const r = { width: this.host.clientWidth, height: this.host.clientHeight }
    const wide = !matchMedia('(max-width: 860px)').matches
    // narrower than the drawing: scale it down to fit; under 0.85 offer a full-size view that scrolls
    const k = r.width > 0 && r.width < this.minW ? r.width / this.minW : 1
    const small = k < 0.85
    let s = small && this.full ? 1 : k
    // on a wide screen a framed stage has a fixed height, its drawing's, so a card appearing lower down (the
    // recap) never resizes it; in a short window (a 1366 × 768 laptop) it takes only the room left above the
    // caption and the player, shrinking the drawing a little (down to 0.8 of its size) to keep them in view
    const room = wide ? this.room() : Infinity
    const fit = Math.max(0.8, Math.min(1, room / this.minH))
    if (fit < 1) s = Math.min(s, fit)
    const row = small ? 40 : 0
    const fixed = Number.isFinite(room) ? Math.max(Math.ceil(this.minH * s), Math.floor(Math.min(room, this.minH))) + row : 0
    const hostH = fixed || r.height
    this.W = s < 1 && (small || !wide) ? this.minW : Math.max(this.minW, Math.floor(r.width / s))
    this.H = Math.max(this.minH, Math.floor((hostH - row) / s))
    // elsewhere the page scrolls instead of clipping the bottom of the drawing
    const h = fixed ? fixed + 'px' : '', mh = fixed ? '' : Math.ceil(this.minH * s) + row + 'px'
    if (this.host.style.height !== h) this.host.style.height = h
    // its grid row then fits it instead of stretching to the window, which would open a gap under it
    this.host.closest('.view')?.classList.toggle('stage-fixed', !!fixed)
    if (this.host.style.minHeight !== mh) this.host.style.minHeight = mh
    this.scroll.style.bottom = row ? row + 'px' : ''
    const dpr = Math.min(2, window.devicePixelRatio || 1), cw = this.W * dpr, ch = this.H * dpr
    if (cw !== this.canvas.width || ch !== this.canvas.height) {
      // resizing clears the canvas until the next frame draws: keep the old picture for that frame
      const old = this.canvas.width && this.canvas.height ? document.createElement('canvas') : null
      if (old) { old.width = this.canvas.width; old.height = this.canvas.height; old.getContext('2d')!.drawImage(this.canvas, 0, 0) }
      this.canvas.width = cw
      this.canvas.height = ch
      if (old) {
        this.ctx.fillStyle = rgba(C.bg)
        this.ctx.fillRect(0, 0, cw, ch)
        this.ctx.drawImage(old, 0, 0)
      }
    }
    this.dpr = dpr
    this.canvas.style.width = this.W * s + 'px'
    this.canvas.style.height = this.H * s + 'px'
    this.zoomRow.hidden = !small
    this.zoomBtn.textContent = t(this.full ? 'Fit to screen' : 'Full size ⤢')
    this.tip.textContent = !this.full && innerHeight > innerWidth ? t('Turn the screen sideways for a larger drawing.') : ''
    this.edges()
    poke()
    this.onResize?.()
  }

  /** Height a framed stage can take on a wide screen with the caption and player still in view. */
  private room(): number {
    const host = this.host, view = host.closest<HTMLElement>('.view')
    if (!view || !host.classList.contains('stage')) return Infinity
    const cap = view.querySelector<HTMLElement>('.caption'), dock = view.querySelector<HTMLElement>('.dock')
    const end = host.offsetTop + host.offsetHeight
    const below = (cap && cap.offsetTop > end ? cap.offsetTop + cap.offsetHeight - end : 0) + (dock?.offsetHeight ?? 0)
    return view.clientHeight - (host.offsetTop - view.offsetTop) - below
  }

  /** Re-render at the new resolution when the window moves to a screen with another pixel ratio. */
  private watchDpr() {
    const mq = matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`)
    mq.addEventListener('change', () => { if (this.host.isConnected) { this.resize(); this.watchDpr() } }, { once: true, signal: this.signal })
  }

  /** Fade the edge the drawing continues past, while it scrolls sideways. */
  private edges() {
    const s = this.scroll, more = s.scrollWidth - s.clientWidth
    s.classList.toggle('more-r', more > 2 && s.scrollLeft < more - 2)
    s.classList.toggle('more-l', more > 2 && s.scrollLeft > 2)
  }

  /** Reset the transform and paint the background plus the faint dot grid. */
  begin() {
    const { ctx, W, H } = this
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0)
    ctx.fillStyle = rgba(C.bg)
    ctx.fillRect(0, 0, W, H)
    ctx.fillStyle = rgba(C.ink, C.dark ? 0.05 : 0.08)
    for (let x = 16; x < W; x += 24) for (let y = 16; y < H; y += 24) ctx.fillRect(x, y, 1, 1)
  }

  /** Pointer position in drawing coordinates (the canvas may be scaled to fit). */
  local(e: { clientX: number; clientY: number }): [number, number] {
    const r = this.canvas.getBoundingClientRect(), k = r.width ? this.W / r.width : 1
    return [(e.clientX - r.left) * k, (e.clientY - r.top) * k]
  }

  destroy() {
    this.ro.disconnect()
    cancelAnimationFrame(this.resizeFrame)
    this.life.abort()
  }
}

/** Time of the last pointer, key, wheel, resize or theme event: anything that can change a still frame. */
let lastPoke = performance.now()
export const poke = () => { lastPoke = performance.now() }
for (const ev of ['pointermove', 'pointerdown', 'pointerup', 'keydown', 'wheel', 'resize', 'focusin', 'input', 'change']) window.addEventListener(ev, poke, { passive: true, capture: true })

/**
 * requestAnimationFrame loop with a capped dt; returns a stop function. While `idle()` is true
 * (e.g. paused) and nothing has been poked for a moment, frames are skipped instead of redrawn.
 */
export function runLoop(step: (dt: number, now: number) => void, idle: () => boolean = () => false): () => void {
  let last = performance.now()
  let id = 0, reported = false
  const tick = (now: number) => {
    // the next frame is booked first: an error in one frame must not stop the page for good
    id = requestAnimationFrame(tick)
    // the first frame's timestamp can precede performance.now() at start: never step backwards
    const dt = Math.max(0, Math.min(0.05, (now - last) / 1000))
    last = now
    try {
      if (!idle() || now - lastPoke < 700) step(dt, now)
    } catch (err) {
      if (!reported) { reported = true; console.error(err) }
    }
  }
  id = requestAnimationFrame(tick)
  return () => cancelAnimationFrame(id)
}
