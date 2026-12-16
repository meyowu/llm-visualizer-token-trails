import { ico, escHTML } from '../ui/icons'
import { phaseTitle } from '../ui/topics'
import { passDrilldown, passRoutes } from '../ui/pass'
import { copyText } from '../ui/copy'
import { poke } from './stage'
import { rich } from './frame'
import { withTerms } from './glossary'
import { t as tr } from './i18n'
import { readAddress, setParams } from './link'
import { markSeen } from './progress'
import { pref } from './prefs'
import { clamp, reducedMotion } from './util'

export interface Phase {
  id: string
  /** Full name, shown in the caption. */
  name: string
  /** Timeline label; defaults to name. */
  short?: string
  dur: number
}
/** A predict-then-reveal question asked when playback reaches the start of `phase`. */
export interface Check {
  phase: string
  q: string
  options: string[]
  answer: number
  why: string
}
/** Lines of real code for this view; `at` lists the lines each phase runs. */
export interface Code {
  lines: string[]
  at: Record<string, number[]>
}

export interface TimedPhase extends Phase {
  start: number
  end: number
}

const SPEEDS = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2]
const tm = (n: number) => Math.floor(n / 60) + ':' + String(Math.floor(n % 60)).padStart(2, '0')
export let activePlayer: Player | undefined
/** Questions already answered right in this browser are not asked again. */
/** 0 … n−1 in an order fixed by the seed text (FNV-1a hash, then a Fisher–Yates shuffle driven by it). */
function shuffled(n: number, seed: string): number[] {
  let h = 2166136261
  for (let i = 0; i < seed.length; i++) h = Math.imul(h ^ seed.charCodeAt(i), 16777619)
  const next = () => {
    h = Math.imul(h ^ (h >>> 15), 2246822519)
    h ^= h >>> 13
    return (h >>> 0) / 4294967296
  }
  const a = Array.from({ length: n }, (_, i) => i)
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(next() * (i + 1))
    ;[a[i], a[j]] = [a[j], a[i]]
  }
  return a
}
const answered = (c: Check) => {
  try {
    return !!JSON.parse(pref.get('checks') ?? '{}')[c.q]
  } catch {
    return false
  }
}

/** The phase the next Player should open on, set by the router from a link like #/anatomy/unembed?phase=sample. */
let pendingPhase: string | null = null
/** While a page mounts: the route of the page before it (itself after a language switch). */
export const arrival = { from: null as string | null }
export const openAtPhase = (id: string | null, from: string | null = null) => {
  pendingPhase = id
  arrival.from = from
}

/**
 * Owns the phase timeline of one exhibit: time, play/pause, step buttons, speed, pacing, the
 * scrubbable segmented timeline, and the Space / ← / → shortcuts. Everything a view draws is a
 * function of `t`. In step pacing (the default) playback holds at the end of every phase until
 * the reader continues.
 */
export class Player {
  readonly phases: TimedPhase[]
  readonly total: number
  t = 0
  speed = Number(pref.get('speed')) || 1
  playing = true
  /** Step pacing: hold at the end of each phase. */
  guided = pref.get('pace') !== 'auto'
  /** Stop for a question before key steps; off unless the reader turns it on. */
  quiz = pref.get('quiz') === 'on'
  /** Holding at the end of a phase; playing again moves on to the next one. */
  held = false
  /** Called when t reaches the end. Without it the player stops at the last frame. */
  onEnd: (() => void) | null = null
  /** Caption text and shape of phase i, for the list of all steps. */
  describe: ((i: number) => [string, string]) | null = null
  /** Questions to answer before a phase plays. */
  checks: Check[] = []
  /** Three takeaways shown when the last step ends. */
  recap: string[] = []
  /** Slot for exhibit-specific controls (head switcher, temperature…). */
  readonly meta: HTMLElement
  private byId: Record<string, TimedPhase> = Object.create(null)
  private segs: { el: HTMLButtonElement; fill: HTMLElement }[] = []
  private steps: HTMLDetailsElement
  private shown = -1
  private card: HTMLElement
  private codeEl: HTMLElement | null = null
  private code: Code | null = null
  private asked = new Set<string>()
  private controls: HTMLElement
  private btn: HTMLButtonElement
  private nextBtn: HTMLButtonElement
  private syncCaption: () => void
  private slider: HTMLInputElement
  private counter: HTMLElement
  private lastTime = -1
  private playState = ''
  private previous: HTMLButtonElement
  private offKeys: () => void
  /** The page this player was mounted on: the address may name the next one while that one's code loads. */
  private route = readAddress().route

  constructor(phases: Phase[], controls: HTMLElement, opts: { playing?: boolean } = {}) {
    let acc = 0
    this.phases = phases.map((p) => {
      const tp = { ...p, start: acc, end: acc + p.dur }
      acc += p.dur
      this.byId[p.id] = tp
      return tp
    })
    this.total = acc

    const root = controls.closest<HTMLElement>('.view')!
    const q = <T extends HTMLElement = HTMLElement>(s: string) => root.querySelector<T>(s)!
    const bar = q('.transport')
    bar.innerHTML = `<button class="play"></button>
    <button class="step skip-back" aria-label="${tr('Previous phase')}">${ico('rew', 19)}</button>
    <button class="step skip-fwd" aria-label="${tr('Next phase')}">${ico('fwd', 19)}</button>
    <div class="timeline"><div class="segments">${this.phases.map((p) => '<i style="flex:' + p.dur + '"><s></s></i>').join('')}</div>
    <input class="scrub" type="range" max="${this.total}" min="0" step="0.01" value="0" aria-label="${tr('Position')}"></div>
    <div class="timer"><span>0:00</span><span> / ${tm(this.total)}</span></div>
    <button class="rate"></button>
    <button class="enlarge" aria-label="${tr('Expand canvas')}">${ico('resize', 18)}</button>`

    this.btn = q('.play')
    this.previous = q('.skip-back')
    this.nextBtn = q('.skip-fwd')
    this.btn.onclick = () => this.setPlaying(!this.playing)
    this.previous.onclick = () => this.jump(this.curIndex() - 1)
    this.nextBtn.onclick = () => this.jump(this.curIndex() + 1)
    this.slider = q('.scrub')
    this.counter = q('.timer span')
    this.slider.oninput = () => {
      this.setPlaying(false)
      this.seek(Number(this.slider.value))
      this.updateUI()
    }
    const enlarge = q('.enlarge'),
      video = q('.video')
    enlarge.onclick = () => {
      const on = video.classList.toggle('cinema')
      document.body.classList.toggle('fixed', on)
      enlarge.innerHTML = ico(on ? 'exit' : 'resize', 18)
      enlarge.setAttribute('aria-label', tr(on ? 'Exit' : 'Expand canvas'))
      window.dispatchEvent(new Event('resize'))
    }
    const seq = q('.sequence')
    seq.innerHTML = this.phases
      .map(
        (p) =>
          `<div class="point"><button type="button" class="seg"><i></i><strong>${rich(phaseTitle(this.route, p))}</strong><time>${tm(p.start)}</time></button></div>`,
      )
      .join('')
    const progress = bar.querySelectorAll<HTMLElement>('.segments s')
    seq.querySelectorAll('button').forEach((el, i) => {
      el.onclick = () => this.jump(i)
      this.segs.push({ el, fill: progress[i] })
    })
    const cap = q('.caption'),
      mobile = matchMedia('(max-width:930px)'),
      live = document.createElement('div')
    live.className = 'liveTitle'
    this.syncCaption = () => {
      const el = this.segs[this.curIndex()].el
      if (mobile.matches) {
        live.innerHTML = el.innerHTML
        q('.flowPane').prepend(live, cap)
      } else {
        live.remove()
        el.after(cap)
      }
      if (this.route === 'anatomy') q('.openDetail').innerHTML = passDrilldown(this.cur().id)
    }
    mobile.addEventListener('change', this.syncCaption)
    this.meta = document.createElement('div')
    this.meta.className = 'meta'
    if (!SPEEDS.includes(this.speed)) this.speed = 1
    // speed and pacing as single buttons that cycle, to keep the control bar on one line
    const cycle = (label: string, show: () => [string, string], next: () => void) => {
      const b = document.createElement('button')
      b.type = 'button'
      b.className = 'cycle'
      const sync = () => {
        const [t, title] = show().map(tr)
        b.textContent = t
        b.title = title
        b.setAttribute('aria-label', `${tr(label)}: ${title}`)
      }
      b.addEventListener('click', () => {
        next()
        sync()
      })
      sync()
      return b
    }
    const pace = cycle(
      'Pacing',
      () =>
        this.guided ? ['Step ⏸', 'Pause after each step (click for Auto)'] : ['Auto ▶', 'Play straight through (click for Step)'],
      () => {
        this.guided = !this.guided
        pref.set('pace', this.guided ? 'step' : 'auto')
        this.syncLive()
      },
    )
    const speed = cycle(
      'Speed',
      () => [this.speed + '×', `Speed ${this.speed}× (click to change)`],
      () => {
        this.speed = SPEEDS[(SPEEDS.indexOf(this.speed) + 1) % SPEEDS.length]
        pref.set('speed', String(this.speed))
      },
    )
    const quiz = cycle(
      'Questions',
      () =>
        this.quiz
          ? ['Questions on', 'Stop for a question before key steps (click to turn off)']
          : ['Questions off', 'Questions before key steps are off (click to turn on)'],
      () => {
        this.quiz = !this.quiz
        pref.set('quiz', this.quiz ? 'on' : 'off')
        // turned off while one is showing: put it away
        if (!this.quiz && !this.card.hidden && this.card.dataset.kind === 'check') this.card.hidden = true
      },
    )
    this.meta.append(pace, quiz)
    speed.className = 'rate'
    q('.rate').replaceWith(speed)
    // every step with its explanation, to read at leisure or jump to
    this.steps = document.createElement('details')
    this.steps.className = 'steps'
    this.steps.innerHTML = `<summary>${tr('All steps')}</summary><ol></ol>`
    this.steps.addEventListener('toggle', () => {
      if (this.steps.open) this.renderSteps()
    })
    // a card above the controls for questions and the end-of-page recap
    this.card = document.createElement('section')
    this.card.className = 'coach'
    this.card.hidden = true
    this.card.setAttribute('aria-live', 'polite')
    this.controls = controls
    activePlayer = this
    bar.closest('.video')!.after(this.card)
    controls.prepend(this.meta)
    controls.append(this.steps)
    for (const el of [bar, controls])
      el.addEventListener('click', (e) => {
        if (e.detail > 0) (e.target as HTMLElement).closest('button')?.blur()
      })
    const linked = !!pendingPhase && !!this.byId[pendingPhase]
    if (pendingPhase) {
      const p = this.byId[pendingPhase]
      if (p) this.t = p.start + Math.max(0.001, p.dur * 0.46)
      pendingPhase = null
    }
    // clicking the current page in the rail starts it over
    controls.closest('.view')?.addEventListener('tt-restart', () => {
      this.card.hidden = true
      this.seek(0)
      this.setPlaying(true)
    })

    const onKey = (e: KeyboardEvent) => {
      if (document.querySelector('dialog[open]')) return
      if (e.key === 'Escape') {
        if (video.classList.contains('cinema')) enlarge.click()
        else if (!q('.settings').hidden) q('.close').click()
      }
      if (!this.btn.isConnected || this.btn.closest('[inert]')) return
      const tag = (e.target as HTMLElement).tagName
      if (
        e.defaultPrevented ||
        tag === 'INPUT' ||
        tag === 'TEXTAREA' ||
        tag === 'SELECT' ||
        e.altKey ||
        e.ctrlKey ||
        e.metaKey ||
        e.shiftKey
      )
        return
      if (e.code === 'Space' && tag !== 'BUTTON' && tag !== 'SUMMARY' && tag !== 'A') {
        e.preventDefault()
        this.setPlaying(!this.playing)
      } else if (e.key === 'ArrowRight') {
        e.preventDefault()
        this.step(1)
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault()
        this.step(-1)
      }
      // , and . nudge time while paused, for a frame-by-frame look
      else if ((e.key === ',' || e.key === '.') && !this.playing)
        this.seek(clamp(this.t + (e.key === '.' ? 0.1 : -0.1), 0, this.total - 0.001))
    }
    document.addEventListener('keydown', onKey)
    this.offKeys = () => {
      document.removeEventListener('keydown', onKey)
      mobile.removeEventListener('change', this.syncCaption)
      document.body.classList.remove('fixed')
    }
    this.setPlaying(!linked && (opts.playing ?? true))
    // dev only: the translation harvest (scripts/i18n-harvest.mjs) steps the newest player directly
    if (import.meta.env.DEV) Object.assign(window, { __ttPlayer: this })
  }

  prog(id: string) {
    const p = this.byId[id]
    return clamp((this.t - p.start) / p.dur)
  }
  start(id: string) {
    return this.byId[id].start
  }
  curIndex() {
    for (let i = this.phases.length - 1; i >= 0; i--) if (this.t >= this.phases[i].start) return i
    return 0
  }
  cur() {
    return this.phases[this.curIndex()]
  }

  setPlaying(v: boolean) {
    // Choosing Play while a question is open has the same effect as Skip.
    if (v) this.card.hidden = true
    if (v && this.held) {
      const ci = this.curIndex()
      this.t = ci === this.phases.length - 1 ? this.total : this.phases[ci + 1].start + 0.001
      const q = ci < this.phases.length - 1 && this.pending(this.phases[ci + 1].id)
      if (q) {
        this.setHeld(false)
        this.ask(q)
        return
      }
    }
    if (v && !this.onEnd && this.t >= this.total) this.t = 0
    this.setHeld(false)
    this.playing = v
    this.syncLive()
    this.syncPlay()
    poke()
  }

  private syncPlay() {
    const done = !this.onEnd && (this.t >= this.total || (this.held && this.curIndex() === this.phases.length - 1))
    const state = this.playing ? 'Pause' : done ? 'Replay' : 'Play'
    if (this.playState === state) return
    this.playState = state
    this.btn.innerHTML = ico(this.playing ? 'pause' : done ? 'refresh' : 'play')
    this.btn.setAttribute('aria-label', tr(state))
    this.btn.title = tr(state)
  }

  /** Captions are announced when the reader is in charge (paused, or stepping), not during Auto playback. */
  private syncLive() {
    this.btn
      .closest('.view')
      ?.querySelector('.caption')
      ?.setAttribute('aria-live', this.playing && !this.guided ? 'off' : 'polite')
  }

  /**
   * Move to time t (a step's label, Replay, a pill on the canvas). A hold at the end of a step is let go, or the next
   * Play would jump past the step just chosen.
   */
  seek(t: number) {
    this.card.hidden = true
    this.setHeld(false)
    this.t = clamp(t, 0, this.total)
    this.syncPlay()
    poke()
  }

  private setHeld(v: boolean) {
    this.held = v
    this.btn.classList.toggle('held', v)
    this.nextBtn.classList.toggle('held', v)
  }

  /** Jump to the next step, or back to the start of this one (the previous one when already there), and play it. */
  step(dir: number) {
    this.seekPhase(dir)
    const q = dir > 0 && this.pending(this.cur().id)
    if (q) {
      this.setPlaying(false)
      this.ask(q)
      return
    }
    if (this.t < this.total || this.onEnd) this.setPlaying(true)
  }
  /** The question waiting at a phase, if it has not been asked here or answered before. */
  private pending(phase: string) {
    if (!this.quiz) return null
    return this.checks.find((c) => c.phase === phase && !this.asked.has(phase) && !answered(c)) ?? null
  }

  seekPhase(dir: number) {
    const ci = this.curIndex()
    if (dir > 0) this.seek(ci === this.phases.length - 1 ? this.total : this.phases[ci + 1].start + 0.001)
    else
      this.seek(this.t - this.phases[ci].start > 0.4 ? this.phases[ci].start + 0.001 : this.phases[Math.max(0, ci - 1)].start + 0.001)
  }

  private jump(index: number) {
    const phase = this.phases[index]
    if (!phase) return
    if (passRoutes.includes(this.route)) this.setPlaying(false)
    this.seek(phase.start + (this.playing ? 0.001 : phase.dur * 0.7))
    this.updateUI()
  }

  tick(dt: number) {
    if (this.playing) {
      const end = this.phases[this.curIndex()].end,
        nt = this.t + dt * this.speed
      // a question waits at the start of its phase
      const crossing =
        this.quiz &&
        this.checks.find((c) => {
          const p = this.byId[c.phase]
          return p && this.t < p.start && nt >= p.start
        })
      const q = crossing && this.pending(crossing.phase)
      if (q) {
        this.t = this.byId[q.phase].start + 0.001
        this.setPlaying(false)
        this.ask(q)
        return
      }
      if (this.guided && this.t < end && nt >= end) {
        this.t = end - 1e-4
        this.setPlaying(false)
        this.setHeld(true)
        return
      }
      this.t = nt
    }
    if (this.t >= this.total) {
      if (this.onEnd) {
        if (this.playing) this.onEnd()
      } else {
        this.t = this.total
        if (this.playing) this.setPlaying(false)
      }
    }
  }

  /** A different model or diff can change both the captions and the resume link at the same step. */
  refreshSteps() {
    this.shown = -1
    this.updateUI()
  }

  updateUI() {
    const ci = this.curIndex()
    // the recap shows once the last step has played to its end
    const atEnd =
      !this.onEnd &&
      this.recap.length > 0 &&
      ci === this.phases.length - 1 &&
      (this.held || (!this.playing && this.t >= this.total - 0.01))
    if (atEnd && this.card.hidden) this.showRecap()
    else if (!atEnd && this.card.dataset.kind === 'recap' && !this.card.hidden) this.card.hidden = true
    this.syncPlay()
    if (this.lastTime !== this.t) {
      this.lastTime = this.t
      this.slider.value = String(this.t)
      this.counter.textContent = tm(this.t)
      this.segs.forEach(({ fill }, i) => {
        fill.style.transform = `scaleX(${this.prog(this.phases[i].id)})`
      })
    }
    if (ci !== this.shown) {
      this.segs.forEach(({ el }, i) => {
        el.classList.toggle('on', i === ci)
        el.parentElement!.classList.toggle('current', i === ci)
        el.parentElement!.classList.toggle('past', i < ci)
        el.setAttribute('aria-pressed', String(i === ci))
        if (i === ci) el.setAttribute('aria-current', 'step')
        else el.removeAttribute('aria-current')
      })
      this.previous.disabled = ci === 0
      this.nextBtn.disabled = ci === this.phases.length - 1
      this.syncCaption()
      // written on the first frame even while folded away, so every step's text is in the page for search engines;
      // while open, the list follows the current step
      if (this.steps.open || this.shown < 0) this.renderSteps()
      this.shown = ci
      this.linkPhase(ci, this.phases[ci].id)
      this.markCode()
    }
  }

  /** Reduced motion can open on a later still, so the first step needs an explicit phase there. */
  private linkPhase(ci: number, id: string) {
    if (!this.btn.isConnected || this.btn.closest('.leaving') || readAddress().route !== this.route) return
    setParams({ phase: ci === 0 && !reducedMotion() ? null : id }, this.route)
    markSeen(
      this.route,
      id,
      this.phases.map((p) => p.id),
    )
  }

  /** Show a question card; playback waits until it is answered or skipped. */
  private ask(c: Check) {
    this.asked.add(c.phase)
    this.card.dataset.kind = 'check'
    this.card.hidden = false
    this.card.innerHTML = `<p class="coach-k">${tr('Predict first')}</p><p class="coach-q">${withTerms(rich(tr(c.q)))}</p><div class="coach-opts"></div><p class="coach-why" hidden></p><div class="coach-go"><button type="button" class="chap">${tr('Skip')}</button></div>`
    const opts = this.card.querySelector('.coach-opts')!,
      why = this.card.querySelector('.coach-why') as HTMLElement,
      go = this.card.querySelector('.coach-go button') as HTMLButtonElement
    // the options in a shuffled order that is the same every time for this question, so the answer is not always first
    const order = shuffled(c.options.length, c.q)
    order.forEach((i) => {
      const o = c.options[i]
      const b = document.createElement('button')
      b.type = 'button'
      b.dataset.i = String(i)
      b.innerHTML = rich(tr(o))
      b.addEventListener('click', () => {
        const ok = i === c.answer
        opts.querySelectorAll<HTMLButtonElement>('button').forEach((x) => {
          x.disabled = true
          if (Number(x.dataset.i) === c.answer) x.classList.add('right')
          else if (x === b) x.classList.add('wrong')
        })
        why.hidden = false
        why.innerHTML = `${tr(ok ? 'Right.' : 'Not quite.')} ${withTerms(rich(tr(c.why)))}`
        go.textContent = tr('Watch it ›')
        go.focus()
        if (ok)
          try {
            const m = JSON.parse(pref.get('checks') ?? '{}')
            m[c.q] = 1
            pref.set('checks', JSON.stringify(m))
          } catch {
            /* ignore */
          }
      })
      opts.appendChild(b)
    })
    go.addEventListener('click', () => {
      this.card.hidden = true
      this.setPlaying(true)
    })
    ;(opts.firstElementChild as HTMLElement | null)?.focus({ preventScroll: true })
  }

  private showRecap() {
    this.card.dataset.kind = 'recap'
    this.card.hidden = false
    this.card.innerHTML = `<p class="coach-k">${tr('Recap')}</p><ul>${this.recap.map((r) => `<li>${withTerms(rich(tr(r)))}</li>`).join('')}</ul><div class="coach-go"><button type="button" class="chap replay">${tr('↺ Replay')}</button></div>`
    const go = this.card.querySelector('.coach-go')!
    this.card.querySelector('.replay')!.addEventListener('click', () => {
      this.card.hidden = true
      this.seek(0)
      this.setPlaying(true)
    })
    const next = this.btn.closest('.view')?.querySelector('.runEdge.following') as HTMLElement | null
    if (next) {
      const b = document.createElement('button')
      b.type = 'button'
      b.className = 'chap primary'
      b.textContent = next.textContent ?? 'Next ›'
      b.addEventListener('click', () => next.click())
      go.appendChild(b)
    }
  }

  setRefs(refs: [string, string][]) {
    const pane = this.controls.closest('.view')!.querySelector('.refsPane')!
    pane.innerHTML =
      refs
        .map(
          ([name, url]) =>
            `<a target="_blank" rel="noopener noreferrer" href="${escHTML(url)}"><span>${escHTML(tr(name))}<small>${escHTML(url.split('/')[2] || '')}</small></span>${ico('share', 16)}</a>`,
        )
        .join('') || tr('No external references.')
  }

  setCode(code: Code) {
    this.code = code
    const pane = this.controls.closest('.view')!.querySelector<HTMLElement>('.codePane')!
    this.codeEl = pane
    pane.innerHTML = `<div class="paneTitle">${tr('Code')}<button class="copycode" aria-label="${tr('Copy code')}">${ico('copy')}</button></div><pre><code></code></pre>`
    const body = pane.querySelector('code')!
    code.lines.forEach((line, i) => {
      const row = document.createElement('span')
      row.textContent = line || ' '
      row.dataset.line = String(i + 1)
      body.append(row)
    })
    pane.querySelector('button')!.onclick = () => copyText(code.lines.join('\n'))
    this.markCode()
  }
  private markCode() {
    if (!this.code || !this.codeEl) return
    const on = new Set(this.code.at[this.phases[this.curIndex()].id] ?? [])
    this.codeEl.querySelectorAll('pre span').forEach((el, i) => el.classList.toggle('lineOn', on.has(i)))
  }

  private renderSteps() {
    const ol = this.steps.querySelector('ol')!,
      ci = this.curIndex()
    ol.innerHTML = ''
    this.phases.forEach((p, i) => {
      const [text, shape] = this.describe?.(i) ?? ['', '']
      const li = document.createElement('li')
      if (i === ci) li.setAttribute('aria-current', 'step')
      li.innerHTML = `<button type="button"><b>${rich(tr(p.name))}</b></button><p>${withTerms(rich(tr(text)))}</p>${shape ? `<code>${rich(tr(shape))}</code>` : ''}`
      li.querySelector('button')!.addEventListener('click', () => this.seek(p.start + 0.001))
      ol.appendChild(li)
    })
  }

  destroy() {
    if (activePlayer === this) activePlayer = undefined
    this.offKeys()
  }
}
