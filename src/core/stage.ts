import { localizeCanvas, t } from './i18n'
import { C, rgba } from './theme'

/**
 * A DPR-aware canvas that fills its host element. The drawing surface never shrinks below
 * minW × minH: a narrower host shows it scaled down to fit the width, and zoom allows scrolling in either direction.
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
  private full = false
  private life = new AbortController()
  /** Aborted by destroy(): listeners outside the page's own elements (document, matchMedia) pass it, so a left page is let go. */
  readonly signal = this.life.signal

  constructor(
    private host: HTMLElement,
    private minW: number,
    private minH: number,
    label: string,
  ) {
    this.scroll = document.createElement('div')
    this.scroll.className = 'stage-scroll'
    this.canvas = document.createElement('canvas')
    this.canvas.setAttribute('role', 'img')
    this.canvas.setAttribute('aria-label', t(label))
    this.scroll.appendChild(this.canvas)
    host.append(this.scroll)
    const zoom = host.closest('.view')?.querySelector<HTMLElement>('.zoom')
    if (zoom)
      zoom.onclick = () => {
        const full = this.zoom()
        zoom.querySelector('span')!.textContent = full ? '−' : '＋'
        zoom.setAttribute('aria-label', t(full ? 'Fit' : 'Zoom'))
      }
    this.scroll.addEventListener('scroll', () => this.edges(), { passive: true })
    this.ctx = this.canvas.getContext('2d')!
    localizeCanvas(this.ctx)
    // resize() can change the observed host's height. Write it outside the delivery cycle.
    this.ro = new ResizeObserver(() => {
      if (!this.resizeFrame)
        this.resizeFrame = requestAnimationFrame(() => {
          this.resizeFrame = 0
          this.resize()
        })
    })
    this.ro.observe(host)
    this.watchDpr()
    // a taller or shorter window changes the room for the drawing without resizing its host
    addEventListener('resize', () => this.resize(), { signal: this.signal })
    this.resize()
  }

  resize() {
    const home = this.host.classList.contains('home-stage'),
      w = this.host.clientWidth || this.minW,
      isFullScreen = this.host.closest('.cinema') !== null,
      h = Math.max(160, innerHeight - 156)
    this.W = this.minW
    this.H = this.minH
    const base = w / this.W,
      z = home ? 1 : this.full ? Math.max(1.48, Math.min(2.5, 1 / base)) : 1
    const s = (isFullScreen ? Math.min(base, h / this.H) : base) * z
    const pxW = Math.round(this.W * s),
      pxH = Math.round(this.H * s)
    const ratio = Math.min(3, window.devicePixelRatio || 1)
    this.dpr = ratio
    if (this.canvas.width !== Math.round(this.W * ratio) || this.canvas.height !== Math.round(this.H * ratio)) {
      this.canvas.width = Math.round(this.W * ratio)
      this.canvas.height = Math.round(this.H * ratio)
    }
    this.host.style.height = (isFullScreen ? Math.max(160, h) : pxH) + 'px'
    this.canvas.style.width = pxW + 'px'
    this.canvas.style.height = pxH + 'px'

    this.host.classList.toggle('zoomed', this.full)
    this.edges()
    poke()
    this.onResize?.()
  }
  zoom() {
    this.full = !this.full
    this.resize()
    this.scroll.scrollLeft = (this.scroll.scrollWidth - this.scroll.clientWidth) * 0.4
    this.scroll.scrollTop = 0
    this.edges()
    return this.full
  }
  /** Re-render at the new resolution when the window moves to a screen with another pixel ratio. */
  private watchDpr() {
    const mq = matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`)
    mq.addEventListener(
      'change',
      () => {
        if (this.host.isConnected) {
          this.resize()
          this.watchDpr()
        }
      },
      { once: true, signal: this.signal },
    )
  }

  /** Fade the edge the drawing continues past, while it scrolls sideways. */
  private edges() {
    const s = this.scroll,
      more = s.scrollWidth - s.clientWidth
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
    const r = this.canvas.getBoundingClientRect(),
      k = r.width ? this.W / r.width : 1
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
export const poke = () => {
  lastPoke = performance.now()
}
for (const ev of ['pointermove', 'pointerdown', 'pointerup', 'keydown', 'wheel', 'resize', 'focusin', 'input', 'change'])
  window.addEventListener(ev, poke, { passive: true, capture: true })

/**
 * requestAnimationFrame loop with a capped dt; returns a stop function. While `idle()` is true
 * (e.g. paused) and nothing has been poked for a moment, frames are skipped instead of redrawn.
 */
export function runLoop(step: (dt: number, now: number) => void, idle: () => boolean = () => false): () => void {
  let last = performance.now()
  let id = 0,
    reported = false
  const tick = (now: number) => {
    // the next frame is booked first: an error in one frame must not stop the page for good
    id = requestAnimationFrame(tick)
    // the first frame's timestamp can precede performance.now() at start: never step backwards
    const dt = Math.max(0, Math.min(0.05, (now - last) / 1000))
    last = now
    try {
      if (!idle() || now - lastPoke < 700) step(dt, now)
    } catch (err) {
      if (!reported) {
        reported = true
        console.error(err)
      }
    }
  }
  id = requestAnimationFrame(tick)
  return () => cancelAnimationFrame(id)
}
