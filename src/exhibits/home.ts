import { F, chipW, drawChip, plate, rr, serifAt, spaced, tokText, useCtx, upper } from '../core/draw'
import { raw, t } from '../core/i18n'
import { Stage, runLoop } from '../core/stage'
import { C, blend, mixc, rgba, type RGB } from '../core/theme'
import { clamp, eio, eout, lerp, reducedMotion } from '../core/util'
import opening from '../data/opening.json'
import { symbolText } from '../lib/gpt2/bpe'
import { cand, mixing, nextDistOn, unpackAttention } from '../lib/gpt2/decode'
import { ref, resumeLink } from '../ui/links'
import { ico } from '../ui/icons'
import { groups, title, tile, tiles } from '../ui/topics'
// the moments of the animation, in seconds
const TYPE: [number, number] = [0.2, 1.3],
  SPLIT: [number, number] = [1.6, 2.6],
  LANES: [number, number] = [2.6, 6.2]
const NEXT: [number, number] = [6.2, 8.0]
const BLOCKS = 12
const span = (T: number, [a, b]: [number, number]) => clamp((T - a) / (b - a))

export function mountHome(root: HTMLElement) {
  const q = <T extends HTMLElement = HTMLElement>(s: string) => root.querySelector<T>(s)!
  root.innerHTML = `<div class="hero"><div class="heroText"><h1>${t('A <em>token</em><br>in motion.')}</h1>
 <p>${t('How does GPT-2 choose the next token in a sentence?')}</p>
 ${ref('explore', t('Explore'), 'grid', 'mint')}</div>
 <div class="heroPreview">
 <div class="sampleLine">The cat sat on the <b class="previewLabel">floor</b></div>
 <div class="home-stage"></div>
 <div class="heroLinks"><button class="replay"></button>${ref('anatomy', t('GPT-2 forward pass'), 'arrow')}</div>
 </div></div>
 <div class="sectionhead"><h2>${t('Topics')}</h2>${ref('explore', t('View all'), 'list')}</div>
 <div class="topics">${groups.map((_, i) => tile(i)).join('')}</div>
 <div class="quick">${['anatomy', 'anatomy/attention', 'serving/kv-cache', 'agents/react', 'start'].map((r) => ref(r, title(r), '', r === 'start' ? 'home-start' : '')).join('')}${ref('models?compare=1', t('Compare models'))}${resumeLink()}</div>`
  tiles(root)
  const stage = new Stage(
    q('.home-stage'),
    1010,
    354,
    'Each lane follows a token through the 12 blocks of GPT-2 small. Colors illustrate how attention mixes information. The bars show the top five predictions, and the highest-probability token completes the example.',
  )
  const ctx = stage.ctx

  // the real run: GPT-2 small on "The cat sat on the"
  // only this pass's slice of the run (scripts/opening-export.mjs), so the home page loads a few KiB of data
  const pass = {
    texts: opening.syms.map(symbolText),
    att: unpackAttention(opening.attn, opening.ids.length),
    next: { ...opening.next, top: opening.next.top.map(cand) },
  }
  const texts = pass.texts,
    N = texts.length
  const mix = mixing(pass.att)
  const dist = nextDistOn(opening.tGrid, pass.next, 1, 5)
  const top = dist.rows[0]
  const hue = (i: number): RGB => C.tok[i % 7]
  /** Lane i's colour after block l: the tokens it has taken in, blended by the real attention. */
  const laneCol = (i: number, l: number): RGB =>
    l < 0
      ? hue(i)
      : blend(
          texts.map((_, k) => hue(k)),
          mix[l][i],
        )

  let T = reducedMotion() ? 7.95 : 4.58,
    running = !reducedMotion()
  function draw() {
    useCtx(ctx)
    stage.begin()
    const { W, H } = stage
    const wide = W >= 760
    // wide: tokens, blocks and next-token bars in one row, centred; narrow: the bars go under the blocks
    const Wc = wide ? Math.min(W - 64, 1180) : W - 32,
      left = (W - Wc) / 2
    const chip = wide ? F.mono(14, 500) : F.chip,
      chipH = wide ? 30 : 24
    const gap = wide ? clamp(H * 0.07, 30, 50) : clamp(H * 0.055, 26, 38)
    const cy = wide ? H * 0.52 : H * 0.36
    const y = (i: number) => cy + (i - (N - 1) / 2) * gap
    const xChip = left,
      rowH = wide ? 32 : 24
    const bw = wide ? Math.min(330, Wc * 0.27) : Wc
    const bars = wide ? { x: left + Wc - bw, y: cy - 2.5 * rowH, w: bw } : { x: left, y: y(N) + gap * 2.6, w: bw }
    const x0 = xChip + Math.max(...texts.map((s) => chipW(s, chip))) + 14,
      xe = wide ? bars.x - clamp(Wc * 0.08, 60, 110) : W - 18
    const px = (l: number) => lerp(x0 + (xe - x0) * 0.1, xe - (xe - x0) * 0.08, l / (BLOCKS - 1))

    /* 1. the prompt, typed, then split into token chips */
    const sent = texts.join(''),
      size = wide ? 52 : 30,
      sy = cy
    ctx.font = serifAt(size)
    const widths = raw(() => texts.map((s) => ctx.measureText(s).width)),
      full = widths.reduce((a, b) => a + b, 0)
    const sx0 = W / 2 - full / 2
    const typed = Math.round(eout(span(T, TYPE)) * sent.length),
      split = eio(span(T, SPLIT))
    let off = 0,
      at = 0
    texts.forEach((s, i) => {
      const lead = raw(() => ctx.measureText(s.match(/^\s*/)![0]).width)
      const wx = sx0 + off + lead
      // the part of this word typed so far
      const shown = s.slice(0, Math.max(0, typed - at)).trimStart()
      off += widths[i]
      at += s.length
      if (split <= 0) {
        ctx.font = serifAt(size)
        ctx.textAlign = 'left'
        ctx.textBaseline = 'middle'
        ctx.fillStyle = rgba(C.ink)
        raw(() => ctx.fillText(shown, wx, sy))
      } else if (split < 1) {
        // the word shrinks into its chip on the way to its lane
        const x = lerp(wx, xChip, split),
          yy = lerp(sy, y(i), split)
        ctx.font = serifAt(size * lerp(1, 0.5, split))
        ctx.textAlign = 'left'
        ctx.textBaseline = 'middle'
        ctx.fillStyle = rgba(mixc(C.ink, hue(i), split), 1 - split)
        raw(() => ctx.fillText(s.trimStart(), x, yy))
        drawChip(x, yy, { text: s, c: i }, eout(split), chipH, false, chip)
      } else drawChip(xChip, y(i), { text: s, c: i }, 1, chipH, false, chip)
    })
    if (T >= SPLIT[1] - 0.2) label('tokens', xChip, y(0) - gap * 0.9, eout(clamp((T - SPLIT[1] + 0.2) / 0.4)), 'left')

    /* 2. the lanes, through the 12 blocks, taking in each other's colours */
    const la = span(T, [LANES[0] - 0.2, LANES[0] + 0.3])
    if (la > 0) {
      const yt = y(0) - gap * 0.9,
        yb = y(N - 1) + gap * 0.9
      const heads = texts.map((_, i) => lerp(x0, xe, eio(clamp((T - LANES[0] - i * 0.08) / (LANES[1] - LANES[0] - 0.5)))))
      for (let l = 0; l < BLOCKS; l++) {
        const act = Math.max(0, ...heads.map((h) => 1 - Math.abs(h - px(l)) / 50)) * 0.9
        ctx.globalAlpha = la
        plate(px(l), yt, yb, act, { w: 7, d: 8 })
        ctx.globalAlpha = 1
      }
      const stops = [x0, ...Array.from({ length: BLOCKS }, (_, l) => px(l)), xe]
      texts.forEach((_, i) => {
        ctx.lineWidth = 2.2
        ctx.lineCap = 'round'
        for (let s = 0; s + 1 < stops.length; s++) {
          const a = stops[s],
            b = Math.min(stops[s + 1], heads[i])
          if (b <= a) break
          ctx.strokeStyle = rgba(laneCol(i, s - 1), 0.9)
          ctx.beginPath()
          ctx.moveTo(a, y(i))
          ctx.lineTo(b, y(i))
          ctx.stroke()
        }
      })
      label(`${BLOCKS} blocks`, (px(0) + px(BLOCKS - 1)) / 2, yt - 16, la, 'center')
      const ca = eout(clamp((T - LANES[0] - 1.2) / 0.5))
      if (ca > 0) {
        ctx.font = F.small
        ctx.textAlign = 'center'
        ctx.textBaseline = 'alphabetic'
        ctx.fillStyle = rgba(C.mute, ca)
        ctx.fillText('attention mixes the lanes', (px(0) + px(BLOCKS - 1)) / 2, yb + 26)
      }
    }

    /* 3. the last lane becomes the next-token distribution */
    const na = span(T, NEXT)
    if (na > 0) {
      const ye = y(N - 1),
        labW = wide ? 100 : 86
      const col = laneCol(N - 1, BLOCKS - 1)
      ctx.strokeStyle = rgba(col, 0.9)
      ctx.lineWidth = 2.2
      // it runs into the top row: the token that is picked and appended
      const fy = bars.y + rowH / 2,
        f = eout(clamp(na * 3)),
        path: [number, number][] = []
      if (wide) {
        const bx = bars.x - 12,
          mx = (xe + bx) / 2
        for (let s = 0; s <= 32; s++) {
          const u = s / 32,
            v = 1 - u
          path.push([
            v * v * v * xe + 3 * v * v * u * mx + 3 * v * u * u * mx + u * u * u * bx,
            v * v * v * ye + 3 * v * v * u * ye + 3 * v * u * u * fy + u * u * u * fy,
          ])
        }
      } else path.push([xe, ye], [xe, fy], [xe - 8, fy])
      ctx.beginPath()
      ctx.moveTo(xe, ye)
      polyTo(path, f)
      ctx.stroke()
      label('next token', bars.x, bars.y - 16, eout(clamp(na * 3)), 'left')
      dist.rows.forEach((r, k) => {
        const g = eout(clamp((na - 0.25 - k * 0.06) / 0.35)),
          yy = bars.y + k * rowH + rowH / 2
        if (g <= 0) return
        const on = k === 0 && T >= NEXT[0] + 1.2
        raw(() => tokText(bars.x, yy, r.text, g * (on || k > 0 ? 1 : 0.85), on ? hue(N) : null, F.mono(wide ? 14 : 12)))
        const w = (bars.w - labW - (wide ? 44 : 70)) * (r.p / top.p) * g
        rr(bars.x + labW, yy - 5, Math.max(2, w), 10, 3)
        ctx.fillStyle = rgba(on ? hue(N) : C.ink2, on ? 0.9 : 0.45)
        ctx.fill()
        ctx.font = F.mono(wide ? 12.5 : 11)
        ctx.textAlign = 'left'
        ctx.textBaseline = 'middle'
        ctx.fillStyle = rgba(on ? C.ink : C.mute, g)
        raw(() => ctx.fillText(`${(r.p * 100).toFixed(r.p < 0.1 ? 1 : 0)}%`, bars.x + labW + w + 8, yy))
      })
    }
  }

  /** Line along a polyline up to fraction f of its length. */
  function polyTo(pts: [number, number][], f: number) {
    const seg = pts.slice(1).map((q, i) => Math.hypot(q[0] - pts[i][0], q[1] - pts[i][1])),
      total = seg.reduce((a, b) => a + b, 0)
    let left = total * f
    for (let i = 0; i < seg.length && left > 0; i++) {
      const u = Math.min(1, left / (seg[i] || 1)),
        [x0, y0] = pts[i],
        [x1, y1] = pts[i + 1]
      ctx.lineTo(lerp(x0, x1, u), lerp(y0, y1, u))
      left -= seg[i]
    }
  }

  function label(s: string, x: number, y: number, a: number, align: CanvasTextAlign) {
    if (a <= 0) return
    ctx.font = F.label
    spaced(true)
    ctx.textAlign = align
    ctx.textBaseline = 'alphabetic'
    ctx.fillStyle = rgba(C.mute, a)
    ctx.fillText(upper(s), x, y)
    spaced(false)
  }

  const ctrl = q<HTMLButtonElement>('.replay'),
    labelB = q('.previewLabel')
  labelB.textContent = top.text.trim()
  function sync() {
    const final = T >= 7.95
    ctrl.innerHTML = ico(final ? 'refresh' : running ? 'pause' : 'play', 16) + t(final ? 'Replay' : running ? 'Pause' : 'Play')
    labelB.classList.toggle('on', T > 7.35)
  }
  function replay() {
    T = 0
    running = true
    sync()
  }
  ctrl.onclick = () => {
    if (T >= 7.95) return replay()
    running = !running
    sync()
  }
  root.addEventListener('tt-restart', replay)
  const stop = runLoop(
    (dt) => {
      if (running) {
        T = Math.min(7.95, T + dt)
        if (T >= 7.95) {
          running = false
          sync()
        }
        if (T > 7.35) labelB.classList.add('on')
      }
      draw()
    },
    () => !running,
  )
  sync()
  return () => {
    stop()
    stage.destroy()
  }
}
