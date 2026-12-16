import { chipW, drawChip, F, plate, rr, serifAt, spaced, subLabel, tokDisp, tokLabel, tokText, useCtx } from '../../core/draw'
import { raw, t as tr, tf } from '../../core/i18n'
import { createFrame, toggle } from '../../core/frame'
import { getParams, readAddress, setParams } from '../../core/link'
import { pref } from '../../core/prefs'
import { MatrixKit, fmt, gemm, type M, type Rect } from '../../core/matrix'
import { Player } from '../../core/player'
import { Stage, runLoop } from '../../core/stage'
import { C, blend, rgba, type RGB } from '../../core/theme'
import { clamp, eio, eout, lerp, reducedMotion } from '../../core/util'
import { PROMPT_LABELS, VOCAB, mixing, nextDist, presets, type Next } from '../../lib/gpt2/data'
import { teach } from '../learn'
import type { Nav } from '../registry'

/*
 * The last position's vector goes through ln_f and is dotted with every row of W_E (GPT-2 ties
 * the LM head to the embedding), with the numbers of a real GPT-2 small run. The GEMM draws 8 of
 * the 768 dimensions for the six most likely tokens; each logit is the full 768-term sum. Then
 * temperature and softmax over the whole vocabulary, and a sampling strategy.
 */

const PHASES = [
  { id: 'lnf', name: 'Final LayerNorm', short: 'ln_f', dur: 3.5 },
  { id: 'logits', name: 'Logits', short: 'x · W_Eᵀ', dur: 7.5 },
  { id: 'temp', name: 'Temperature', short: '÷ T', dur: 4 },
  { id: 'softmax', name: 'Softmax', dur: 4 },
  { id: 'sample', name: 'Sample', dur: 5.5 },
]
/** Candidates drawn in the GEMM and as bars; dimensions of x drawn; tokens whose logits are stored exactly. */
const K6 = 6, D = 8, TOPN = 256
const STRATS = ['sample', 'greedy', 'top-k', 'top-p'] as const
/** The logit chart shows gaps to the top logit down to this value. */
const GAP_MIN = -12

interface Tok { text: string; id: number; c: number }
interface Run {
  seq: Tok[]
  h: Float32Array
  xf: Float32Array
  mu: number
  sigma: number
  cands: { text: string; id: number; z: number }[]
  xs: M
  WT: M
  Z: M
  next: Next
  /** Where each lane's information came from, for its colour. */
  mix: number[][]
}

function load(k: number, seq: Tok[]): Run {
  const pass = presets()[k].passes[0], u = pass.unembed!
  seq.length = 0
  pass.texts.forEach((text, i) => seq.push({ text, id: pass.ids[i], c: i % 7 }))
  const dot = (a: Float32Array, b: Float32Array, from = 0) => { let s = 0; for (let t = from; t < a.length; t++) s += a[t] * b[t]; return s }
  const mu = u.h.reduce((s, v) => s + v, 0) / u.h.length
  const sigma = Math.sqrt(u.h.reduce((s, v) => s + (v - mu) ** 2, 0) / u.h.length + 1e-5)
  const cands = u.rows.map((r) => ({ text: r.text, id: r.id, z: dot(u.xf, r.v) }))
  const mix = mixing(pass.att)[11]
  return {
    seq, h: u.h, xf: u.xf, mu, sigma, cands,
    xs: [Array.from(u.xf.subarray(0, D))],
    WT: Array.from({ length: D }, (_, d) => u.rows.map((r) => r.v[d])),
    Z: [cands.map((c) => c.z)],
    next: pass.next,
    mix,
  }
}
/** More decimals than fmt(): GPT-2's logits sit near −80 and differ in the first decimal. */
const fz = (v: number) => (v < 0 ? '−' : '') + Math.abs(v).toFixed(2)
const pctS = (p: number) => (p < 0.001 ? '<0.1%' : (p * 100).toFixed(p < 0.1 ? 1 : 0) + '%')

export function mountUnembed(root: HTMLElement, nav: Nav): () => void {
  const reduced = reducedMotion()
  const seq: Tok[] = []
  // Resolve a shared experiment before device preferences, on the same grid as the controls.
  const q = getParams(), here = readAddress().route
  function parameter(key: string, setting: string, init: number, min: number, max: number, ticks: number) {
    const n = Number(q.get(key) || pref.get(setting) || init)
    return Number.isFinite(n) ? Math.round(clamp(n, min, max) * ticks) / ticks : init
  }
  const strategy = STRATS.findIndex((v) => v === q.get('strategy'))
  const saved = Number(pref.get('strategy'))
  const S = {
    T: parameter('T', 'temperature', 0.8, 0.2, 2, 20),
    strat: strategy >= 0 ? strategy : Number.isInteger(saved) && STRATS[saved] ? saved : 0,
    k: parameter('k', 'top-k', 3, 1, 20, 1), pp: parameter('p', 'top-p', 0.9, 0.5, 0.99, 100),
    u: 0.22, preset: Math.max(0, presets().findIndex((p) => p.key === q.get('prompt'))),
    tally: null as number[] | null,
  }
  const linkSampling = () => setParams({
    T: S.T.toFixed(2), strategy: STRATS[S.strat], prompt: presets()[S.preset].key,
    k: STRATS[S.strat] === 'top-k' ? String(S.k) : null,
    p: STRATS[S.strat] === 'top-p' ? S.pp.toFixed(2) : null,
  }, here)
  linkSampling()
  const stratName = () => (STRATS[S.strat] === 'top-k' ? `top-k ${S.k}` : STRATS[S.strat] === 'top-p' ? `top-p ${S.pp.toFixed(2)}` : STRATS[S.strat])
  let R = load(S.preset, seq)

  const frame = createFrame(root, {
    legend: ['tokens', 'lanes', 'plates', 'cells', 'gemm', 'inspect'],
    formula: true,
    eyebrow: 'Inside the model · Unembed & Sampling',
    title: 'Unembed & Sampling',
    subtitle: 'LM head · tied to W_E · GPT-2 small',
    back: { label: 'Forward pass', onClick: () => nav('anatomy?phase=unembed') }, // back to the step that opens this view
    specs: [
      { label: 'shown', value: 'real GPT-2' },
      { label: 'd_model', value: '768', real: `${D} drawn`, realLabel: '' },
      { label: 'vocab', value: '50,257' },
      { label: 'LM head', value: 'W_Eᵀ, tied' },
    ],
  })
  const stage = new Stage(frame.stageHost, 1040, 470, 'GPT-2 small unembedding and sampling: the final position passes through ln_f, projects against the vocabulary embeddings to produce logits, scales by temperature, applies softmax and samples a token.')
  const ctx = stage.ctx
  const player = new Player(PHASES, frame.controls, { playing: !reduced })
  teach(player, 'unembed')
  const prog = (id: string) => player.prog(id)
  const mk = new MatrixKit(stage, seq, frame.setFormula)
  const nextCol = () => C.tok[seq.length % 7]
  /** A token's text on the picked (filled) segment: Ġ as a paler shade of the background colour, so it stays readable on the fill. */
  const onFill = (x: number, y: number, text: string) => raw(() => {
    const lab = tokLabel(text), g = lab[0] === 'Ġ'
    ctx.font = F.mono(11); ctx.textAlign = 'left'; ctx.textBaseline = 'middle'
    if (g) { ctx.fillStyle = rgba(C.bg, 0.72); ctx.fillText('Ġ', x, y + 0.5) }
    ctx.fillStyle = rgba(C.bg); ctx.fillText(g ? lab.slice(1) : lab, x + (g ? ctx.measureText('Ġ').width : 0), y + 0.5)
  })
  /** A new draw is shown from the start of the Sample phase, so a changed setting never silently swaps the token. */
  const redraw = () => {
    S.tally = null
    linkSampling()
    if (player.t > player.start('sample')) player.seek(player.start('sample') + 0.001)
    player.refreshSteps()
  }

  // controls: prompt, strategy, resample, temperature
  const temp = document.createElement('label')
  temp.className = 'temp'; temp.htmlFor = 'un-temp'
  temp.innerHTML = `<small>${tr('temperature')}</small><span>T</span>` + '<input id="un-temp" type="range" min="0.2" max="2" step="0.05"><output></output>'
  player.meta.append(temp)
  const tIn = temp.querySelector('input')!, tOut = temp.querySelector('output')!
  const tText = () => { tOut.textContent = S.T.toFixed(2); tIn.setAttribute('aria-valuetext', `${S.T.toFixed(2)}: ${tr(S.T < 1 ? 'more decisive' : S.T > 1 ? 'more random' : 'the model as trained')}`) }
  tIn.value = String(S.T); tText()
  tIn.addEventListener('input', () => { S.T = +tIn.value; tText(); pref.set('temperature', tIn.value); redraw() })
  const resample = document.createElement('button')
  resample.className = 'resample'; resample.textContent = tr('Resample')
  resample.addEventListener('click', () => { S.u = Math.random(); if (player.t < player.start('sample')) player.seek(player.start('sample') + 0.001); else redraw() })
  player.meta.prepend(resample)
  // k or p for the strategies that cut the tail
  const param = document.createElement('label')
  param.className = 'temp'
  param.innerHTML = '<span></span><input type="range"><output></output>'
  const pSpan = param.querySelector('span')!, pIn = param.querySelector('input')!, pOut = param.querySelector('output')!
  function syncParam() {
    const st = STRATS[S.strat]
    param.hidden = st !== 'top-k' && st !== 'top-p'
    if (st === 'top-k') { pSpan.textContent = 'k'; pIn.min = '1'; pIn.max = '20'; pIn.step = '1'; pIn.value = String(S.k); pOut.textContent = String(S.k); pIn.setAttribute('aria-label', tr('k, tokens kept')) }
    if (st === 'top-p') { pSpan.textContent = 'p'; pIn.min = '0.5'; pIn.max = '0.99'; pIn.step = '0.01'; pIn.value = String(S.pp); pOut.textContent = S.pp.toFixed(2); pIn.setAttribute('aria-label', tr('p, probability kept')) }
  }
  pIn.addEventListener('input', () => {
    if (STRATS[S.strat] === 'top-k') { S.k = +pIn.value; pref.set('top-k', pIn.value) } else { S.pp = +pIn.value; pref.set('top-p', pIn.value) }
    syncParam(); redraw()
  })
  player.meta.prepend(param)
  const many = document.createElement('button')
  many.className = 'resample'; many.textContent = tr('Sample 100×')
  many.addEventListener('click', () => {
    const sm = sampling(S.T), cdfs: number[] = []
    let c = 0
    sm.keep.forEach((q) => { c += q; cdfs.push(c) })
    const t = new Array(K6 + 1).fill(0)
    for (let n = 0; n < 100; n++) {
      const u = Math.random(), k = STRATS[S.strat] === 'greedy' ? 0 : cdfs.findIndex((v) => u < v)
      t[k >= 0 && k < K6 ? k : K6]++
    }
    S.tally = t
    player.seek(player.start('sample') + 0.001)
    player.setPlaying(true)
  })
  player.meta.prepend(many)
  toggle(player.meta, 'Sampling strategy', [...STRATS], S.strat, (i) => { S.strat = i; pref.set('strategy', String(i)); syncParam(); redraw() })
  syncParam()
  toggle(player.meta, 'Prompt', presets().map((p) => PROMPT_LABELS[p.key] ?? p.text), S.preset, (i) => { S.preset = i; R = load(i, seq); S.tally = null; linkSampling(); player.refreshSteps() })

  /* ---------- the distribution under the current strategy ---------- */
  function sampling(T: number) {
    const d = nextDist(R.next, T, TOPN), st = STRATS[S.strat], p = d.rows.map((r) => r.p)
    let keep = p.slice(), tail = d.rest
    if (st === 'greedy') { keep = p.map((_, k) => (k === 0 ? 1 : 0)); tail = 0 }
    else if (st === 'top-k') { keep = p.map((v, k) => (k < S.k ? v : 0)); tail = 0 }
    else if (st === 'top-p') {
      let c = 0
      keep = p.map((v) => { const k = c < S.pp; c += v; return k ? v : 0 })
      tail = c < S.pp ? Math.min(d.rest, S.pp - c) : 0 // the nucleus reaches past the 256 stored tokens
    }
    const kz = keep.reduce((a, b) => a + b, 0) + tail
    keep = keep.map((v) => v / kz); tail /= kz
    // inverse CDF: lay the kept probabilities end to end on [0, 1) and take the slice u lands in
    let pick = -1, lo = 0
    if (st === 'greedy') pick = 0
    else for (let k = 0, c = 0; k < keep.length; k++) { if (S.u < c + keep[k]) { pick = k; lo = c; break } c += keep[k] }
    if (pick < 0) lo = 1 - tail
    const hi = pick < 0 ? 1 : lo + keep[pick]
    const tok = pick < 0 ? null : { text: d.rows[pick].text, id: d.rows[pick].id }
    return { d, p, keep, tail, pick, lo, hi, tok }
  }

  /* ---------- layout ---------- */
  const pad = 36, top = 60, bot = 46, tokW = 150
  const L = { lx: 0, lnX: 0, xr: r0(), B: r0(), C: r0(), restW: 60, ch: { x0: 0, x1: 0, y0: 0, y1: 0, slot: 40 }, cdf: { x0: 0, x1: 0, y: 0, h: 22 }, sentY: 0 }
  function r0(): Rect { return { x: 0, y: 0, c: 26 } }
  function geom() {
    const { W, H } = stage, avail = H - top - bot
    const c = Math.floor(clamp(Math.min((avail - 130) / (D + 2.5), (W - 2 * pad - tokW - 520) / (D + K6 + 3)), 18, 30))
    const x0 = pad + tokW + 10, y0 = top + 52
    L.sentY = top + 16
    L.xr = { x: x0, y: y0 + (D + 1.2) * c, c }
    L.B = { x: x0 + (D + 1.2) * c, y: y0, c }
    L.C = { x: L.B.x, y: L.xr.y, c }
    L.restW = 2.6 * c
    L.lx = pad; L.lnX = x0 - 44
    const cx0 = L.B.x + K6 * c + L.restW + 60
    L.ch = { x0: cx0, x1: W - pad, y0: y0 + 16, y1: L.C.y + c, slot: 0 }
    L.ch.slot = Math.min(46, (L.ch.x1 - L.ch.x0) * 0.5 / K6)
    L.cdf = { x0: pad, x1: W - pad, y: Math.min(H - bot - 36, L.C.y + c + 58), h: 22 }
  }
  stage.onResize = geom
  geom()

  /* ---------- pieces ---------- */
  function sentence(appendA: number, text: string) {
    ctx.font = serifAt(26); ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic'
    let xx0 = pad
    seq.forEach((t) => { const s = tokDisp(t.text); ctx.fillStyle = rgba(C.ink); ctx.fillText(s, xx0, L.sentY); xx0 += ctx.measureText(s).width })
    if (appendA > 0) { ctx.fillStyle = rgba(nextCol(), appendA); ctx.fillText(tokDisp(text), xx0, L.sentY); xx0 += ctx.measureText(tokDisp(text)).width }
    ctx.fillStyle = rgba(C.ink, reduced || !player.playing ? 1 : 0.5 + 0.5 * Math.sin(performance.now() / 180)); ctx.fillRect(xx0 + 4, L.sentY - 19, 1.5, 23)
    return xx0
  }
  /** Logit of the token at a rank (1-based): exact for the top 256, from 64 quantiles beyond. */
  function zAtRank(rank: number) {
    const n = R.next
    if (rank <= TOPN) return n.top[rank - 1].z
    const q = ((rank - TOPN - 1) / (n.tailCount - 1)) * (n.tailQuantiles.length - 1), q0 = Math.floor(q)
    return lerp(n.tailQuantiles[q0], n.tailQuantiles[Math.min(q0 + 1, n.tailQuantiles.length - 1)], q - q0)
  }
  /** Top-6 bars in fixed slots, then ranks 7 → 50,257 on a log scale. mode 0 = gaps to the top logit ÷ T, 1 = probabilities. */
  function chart(mode: number, T: number, grow: (k: number) => number, tailA: number, a: number) {
    const { ch } = L, sm = sampling(T), zTop = R.next.zmax, p0 = sm.p[0]
    const yL = (g: number) => lerp(ch.y1, ch.y0, (clamp(g, GAP_MIN, 0) - GAP_MIN) / -GAP_MIN)
    const yP = (p: number) => lerp(ch.y1, ch.y0, clamp(p))
    const y = (g: number, p: number) => lerp(yL(g), yP(p), mode), base = ch.y1
    ctx.strokeStyle = rgba(C.ink, 0.25 * a); ctx.lineWidth = 1
    ctx.beginPath(); ctx.moveTo(ch.x0, ch.y1); ctx.lineTo(ch.x1, ch.y1); ctx.stroke()
    ctx.font = F.mono(10.5); ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; ctx.fillStyle = rgba(C.mute, a)
    if (mode < 0.5) for (const v of [0, -4, -8, -12]) ctx.fillText(String(v).replace('-', '−'), ch.x0 - 6, yL(v))
    else for (const v of [0, 0.5, 1]) ctx.fillText(String(v), ch.x0 - 6, yP(v))
    ctx.font = F.label; spaced(true); ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic'; ctx.fillStyle = rgba(C.mute, a)
    ctx.fillText(mode < 0.5 ? `${T === 1 ? 'LOGIT − TOP' : `(LOGIT − TOP) ÷ ${T.toFixed(2)}`} · TOP = ${fz(zTop)}` : 'PROBABILITIES', ch.x0, ch.y0 - 22); spaced(false)
    const settled = prog('sample') > 0.45
    R.cands.forEach((cd, k) => {
      const g = grow(k)
      if (g <= 0) return
      const bx = ch.x0 + 8 + k * ch.slot, bw = ch.slot * 0.5, gap = (R.next.top[k].z - zTop) / T, p = sm.p[k]
      const yt = lerp(base, y(gap, p), eout(g))
      const chosen = settled && sm.pick === k
      ctx.fillStyle = chosen ? rgba(nextCol(), a) : rgba(C.ink, (sm.keep[k] > 0 || mode < 1 ? 0.75 : 0.2) * a)
      ctx.fillRect(bx, Math.min(yt, base), bw, Math.max(1, Math.abs(base - yt)))
      ctx.font = F.mono(10.5); ctx.textAlign = 'center'; ctx.textBaseline = 'bottom'; ctx.fillStyle = rgba(C.ink2, a * g)
      ctx.fillText(mode < 0.5 ? fmt(gap) : pctS(p), bx + bw / 2, Math.min(yt, base) - 3)
      ctx.save(); ctx.translate(bx + bw / 2, ch.y1 + 8); ctx.rotate(-Math.PI / 4)
      tokText(-chipW(cd.text, F.mono(10.5)) + 10, 0, cd.text, a * g, chosen ? nextCol() : null, F.mono(10.5)); ctx.restore()
    })
    if (tailA > 0) {
      const tx0 = ch.x0 + 8 + K6 * ch.slot + 14, tx1 = ch.x1, l0 = Math.log(K6 + 1), l1 = Math.log(VOCAB)
      const rankX = (r: number) => lerp(tx0, tx1, (Math.log(r) - l0) / (l1 - l0))
      ctx.font = F.mono(10.5); ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillStyle = rgba(C.mute, a * tailA); ctx.fillText('⋯', tx0 - 8, ch.y1 - 8)
      ctx.fillStyle = rgba(C.ink, 0.35 * a * tailA)
      for (let xpx = tx0; xpx < tx1; xpx += 2) {
        const r = Math.round(Math.exp(lerp(l0, l1, (xpx - tx0) / (tx1 - tx0)))), g = (zAtRank(r) - zTop) / T
        const yy = y(g, Math.exp(g) * p0)
        if (base - yy >= 0.5) ctx.fillRect(xpx, yy, 1, base - yy)
      }
      // tick where the 256 exactly stored logits end
      const x256 = rankX(TOPN)
      ctx.fillStyle = rgba(C.mute, a * tailA); ctx.fillRect(x256, base, 1, 4)
      ctx.font = F.mono(10.5); ctx.textAlign = 'left'; ctx.textBaseline = 'top'
      ctx.fillText('7', tx0, base + 6); ctx.textAlign = 'center'; ctx.fillText('256', x256, base + 6)
      ctx.textAlign = 'right'; ctx.fillText('50,257', tx1, base + 6)
      ctx.textAlign = 'left'; ctx.textBaseline = 'bottom'
      const rest = 1 - sm.p.slice(0, K6).reduce((s, v) => s + v, 0)
      ctx.fillText(mode < 0.5 ? 'rank, log scale' : `50,251 others · ${(rest * 100).toFixed(rest < 0.01 ? 2 : 1)}% together`, tx0, ch.y0 - 2)
      // a sampled token outside the top 6
      if (settled && sm.pick !== 0 && (sm.pick >= K6 || sm.pick < 0)) {
        const px = sm.pick < 0 ? (rankX(TOPN) + tx1) / 2 : rankX(sm.pick + 1)
        ctx.fillStyle = rgba(nextCol(), a); ctx.beginPath(); ctx.moveTo(px, base - 2); ctx.lineTo(px - 5, base - 11); ctx.lineTo(px + 5, base - 11); ctx.closePath(); ctx.fill()
        if (sm.pick < 0) { ctx.textAlign = 'center'; ctx.textBaseline = 'bottom'; ctx.fillText('rank > 256', px, base - 14) }
        else tokText(px - chipW(sm.tok!.text, F.mono(10.5)) / 2 + 6, base - 20, sm.tok!.text, a, nextCol(), F.mono(10.5))
      }
    }
    return sm
  }

  /* ---------- scenes ---------- */
  function lanesIn(a: number, lnAct: number) {
    const yl = L.xr.y + L.xr.c / 2, N = seq.length
    for (let i = 0; i < N; i++) {
      const y = yl + (i - (N - 1)) * 10, last = i === N - 1
      ctx.strokeStyle = rgba(blend(seq.map((t) => C.tok[t.c]), R.mix[i]), (last ? 0.9 : 0.25) * a); ctx.lineWidth = last ? 1.8 : 1
      ctx.beginPath(); ctx.moveTo(L.lx, y); ctx.lineTo(last ? L.lnX - 8 : L.lnX - 30, y); ctx.stroke()
      if (last) { ctx.beginPath(); ctx.moveTo(L.lnX + 8, y); ctx.lineTo(L.xr.x - 4, y); ctx.stroke() }
    }
    plate(L.lnX, yl - 6 - (N - 1) * 10, yl + 12, lnAct, { w: 7, d: 8 })
    subLabel('ln_f', L.lnX, yl - 24 - (N - 1) * 10, lnAct > 0.5)
    drawChip(L.lx, yl + 26, seq[N - 1], a, 20)
    ctx.font = F.small; ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillStyle = rgba(C.mute, a)
    ctx.fillText('last position only', L.lx, yl + 52)
  }
  function drawX(a: number, reveal?: (i: number, j: number) => number) {
    mk.drawMat({ r: L.xr, vals: R.xs, kind: 'row', alpha: a, name: 'x', shape: '1 × 768', real: `${D} drawn`, label: 'bottom', rowCols: [mk.tokRGB(seq.length - 1)], reveal })
  }
  function drawB(a: number) {
    mk.drawMat({ r: L.B, vals: R.WT, kind: 'w', alpha: a, name: 'W_Eᵀ', shape: '768 × 50,257' })
    const rx = L.B.x + K6 * L.B.c + 6, rh = D * L.B.c
    mk.slab(rx, L.B.y, L.restW, rh, a)
    ctx.fillStyle = rgba(C.ink, 0.04 * a); ctx.fillRect(rx, L.B.y, L.restW, rh)
    ctx.strokeStyle = rgba(C.ink, 0.08 * a); ctx.lineWidth = 1
    for (let xx = rx + 3; xx < rx + L.restW; xx += 3) { ctx.beginPath(); ctx.moveTo(xx, L.B.y); ctx.lineTo(xx, L.B.y + rh); ctx.stroke() }
    ctx.strokeStyle = rgba(C.ink, 0.22 * a); ctx.strokeRect(rx + 0.5, L.B.y + 0.5, L.restW - 1, rh - 1)
    ctx.font = F.mono(10.5); ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ctx.fillStyle = rgba(C.mute, a)
    ctx.fillText('+50,251', rx + L.restW / 2, L.B.y + rh + 8)
    R.cands.forEach((cd, j) => {
      // steeper than 45° so neighbouring labels (one cell apart) keep a gap between them
      ctx.save(); ctx.translate(L.B.x + (j + 0.5) * L.B.c - 3, L.B.y - 30); ctx.rotate(-Math.PI / 3)
      tokText(0, 0, cd.text, a, null, F.mono(10.5)); ctx.restore()
    })
  }
  const drawZ = (a: number, reveal?: (i: number, j: number) => number) =>
    mk.drawMat({ r: L.C, vals: R.Z, kind: 'score', alpha: a, name: 'z', shape: '1 × 50,257', real: 'logits', label: 'bottom', reveal, text: (_, j) => R.Z[0][j].toFixed(1) })

  function sceneLnf(p: number) {
    const a = eout(clamp(p / 0.2))
    sentence(0, '')
    lanesIn(a, p > 0.2 && p < 0.6 ? 1 : 0)
    drawX(eout(clamp((p - 0.35) / 0.3)))
    mk.formula = { segs: [['x  =  ln_f(h[', C.mute], [String(seq.length - 1), C.ink], ['])  =  γ ⊙ (h − μ) / σ + β', C.mute], ['   ·   μ = ', C.mute], [fmt(R.mu), C.ink2], ['   σ = ', C.mute], [fmt(R.sigma), C.ink2]], note: tf('After all 12 blocks, h is the residual stream at {}. Its attention layers have already used the keys and values at earlier positions.', tokLabel(seq[seq.length - 1].text)) }
  }

  function sceneLogits(p: number) {
    sentence(0, '')
    lanesIn(1 - eout(clamp(p / 0.15)), 0)
    drawX(1)
    drawB(eout(clamp(p / 0.12)))
    const g = gemm((p - 0.1) / 0.72, 1, K6, D, 'slow')
    drawZ(1, g.rev)
    const restA = clamp((p - 0.84) / 0.12), rx = L.C.x + K6 * L.C.c + 6
    ctx.fillStyle = rgba(C.ink, 0.12 * restA); ctx.fillRect(rx, L.C.y + 1, L.restW * restA, L.C.c - 2)
    ctx.font = F.mono(10.5); ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillStyle = rgba(C.mute, restA)
    ctx.fillText('…', rx + L.restW / 2, L.C.y + L.C.c / 2)
    mk.hit('Z', L.C, 1, K6)
    chart(0, 1, (k) => (g.rev(0, k) ? 1 : 0), restA, eout(clamp((p - 0.15) / 0.2)))
    const f = mk.resolve({ Z: { g, K: D } })
    if (f) {
      const cd = R.cands[f.j]
      mk.gemmOverlay({
        A: L.xr, Av: R.xs, B: L.B, Bv: R.WT, C: L.C, f, names: ['z', 'x', 'W_Eᵀ'], fmtC: fz,
        more: { n: 768 - D, sum: (_, j) => { let s = 0; const v = presets()[S.preset].passes[0].unembed!.rows[j].v; for (let t = D; t < 768; t++) s += R.xf[t] * v[t]; return s } },
        note: tf('Logit for {} (ID {}) is the dot product of x and row {} of W_E, the same row used for its embedding.', tokLabel(cd.text), cd.id, cd.id),
      })
    } else if (restA > 0) mk.formula = { segs: [['z  =  x · W_Eᵀ', C.ink], ['   ·   1 × 768 · 768 × 50,257  →  50,257 logits', C.ink2]], note: 'One GEMM scores every token: 768 × 50,257 ≈ 38.6M multiply-adds, or 77M FLOPs, per generated token.' }
  }

  function staticGemm(a = 1, withSentence = true) {
    if (withSentence) sentence(0, '')
    drawX(a); drawB(a); drawZ(a)
    mk.hit('Z', L.C, 1, K6)
  }

  function sceneTemp(p: number) {
    staticGemm()
    const T = lerp(1, S.T, eio(clamp(p / 0.5)))
    chart(0, T, () => 1, 1, 1)
    const g1 = R.next.top[1].z - R.next.zmax
    mk.formula = { segs: [['z / T', C.ink], ['   ·   T = ', C.mute], [S.T.toFixed(2), C.ink], ['   ·   gap to ', C.mute], [`${tokLabel(R.cands[1].text)}: ${fmt(g1)} → ${fmt(g1 / S.T)}`, C.ink2]], note: 'Only differences between logits affect softmax. A temperature below 1 widens the scaled gaps. A temperature above 1 narrows them.' }
  }

  function sceneSoftmax(p: number) {
    staticGemm()
    const sm = chart(eio(clamp(p / 0.6)), S.T, () => 1, 1, 1), rest = 1 - sm.p.slice(0, K6).reduce((s, v) => s + v, 0)
    mk.formula = { segs: [['p  =  softmax(z / T)  =  exp(z / T) / Σ exp(z / T)', C.ink], ['   ·   ', C.mute], [`${tokLabel(R.cands[0].text)} ${pctS(sm.p[0])}`, C.ink2]], note: `Softmax uses all 50,257 logits. The 50,251 tokens outside the top 6 account for ${(rest * 100).toFixed(1)}% of the probability.` }
  }

  function sceneSample(p: number) {
    staticGemm(0.5, false)
    const sm = chart(1, S.T, () => 1, 1, 1)
    const { cdf } = L, w = cdf.x1 - cdf.x0, settled = p > 0.45, col = nextCol()
    ctx.font = F.label; spaced(true); ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ctx.fillStyle = rgba(C.mute)
    ctx.fillText(`${stratName().toUpperCase()} · KEPT, RENORMALISED, END TO END`, (cdf.x0 + cdf.x1) / 2, cdf.y + cdf.h + 6); spaced(false)
    // 100 random draws: their counts approach the kept probabilities above
    if (S.tally) {
      const ty = cdf.y + cdf.h + 26
      let tx = cdf.x0
      S.tally.forEach((n, k) => {
        if (!n) return
        const sw = (n / 100) * w
        ctx.fillStyle = rgba(k < K6 ? C.ink : C.mute, k < K6 ? 0.3 + 0.1 * (k % 2) : 0.15); ctx.fillRect(tx + 0.5, ty, Math.max(1, sw - 1), 12)
        if (sw > 58) { ctx.font = F.mono(10.5); ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillStyle = rgba(C.ink); ctx.fillText(`${k < K6 ? tokLabel(sm.d.rows[k].text) : 'others'} ${n}`, tx + 4, ty + 6.5) }
        tx += sw
      })
      ctx.font = F.small; ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.fillStyle = rgba(C.mute); ctx.fillText('100 draws from the selected distribution', cdf.x0, ty + 16)
    }
    let cx = cdf.x0
    sm.keep.forEach((q, k) => {
      if (q <= 0) return
      const sw = q * w, chosen = settled && sm.pick === k
      if (k < K6 || chosen) {
        rr(cx + 0.5, cdf.y, Math.max(1, sw - 1), cdf.h, 3)
        ctx.fillStyle = chosen ? rgba(col, 0.9) : rgba(C.ink, 0.14 + 0.1 * (k % 2)); ctx.fill()
        if (sw > 44 && k < K6) { ctx.save(); ctx.beginPath(); ctx.rect(cx, cdf.y, sw, cdf.h); ctx.clip(); chosen ? onFill(cx + 6, cdf.y + cdf.h / 2, sm.d.rows[k].text) : tokText(cx + 6, cdf.y + cdf.h / 2, sm.d.rows[k].text, 1, null, F.mono(11)); ctx.restore() }
      } else { ctx.fillStyle = rgba(C.ink, 0.07 + 0.06 * (k % 2)); ctx.fillRect(cx, cdf.y, sw, cdf.h) }
      cx += sw
    })
    if (sm.tail > 0) {
      const sw = sm.tail * w, chosen = settled && sm.pick < 0
      ctx.fillStyle = chosen ? rgba(col, 0.5) : rgba(C.ink, 0.04); ctx.fillRect(cx, cdf.y, sw, cdf.h)
      ctx.strokeStyle = rgba(C.ink, 0.1); ctx.lineWidth = 1
      ctx.save(); ctx.beginPath(); ctx.rect(cx, cdf.y, sw, cdf.h); ctx.clip()
      for (let xx = cx - cdf.h; xx < cx + sw; xx += 5) { ctx.beginPath(); ctx.moveTo(xx, cdf.y + cdf.h); ctx.lineTo(xx + cdf.h, cdf.y); ctx.stroke() }
      if (sw > 90) { ctx.font = F.mono(11); ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillStyle = rgba(C.mute); ctx.fillText('rank > 256', cx + 6, cdf.y + cdf.h / 2) }
      ctx.restore()
    }
    ctx.font = F.mono(10.5); ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.fillStyle = rgba(C.mute)
    ctx.fillText('0', cdf.x0, cdf.y + cdf.h + 5); ctx.textAlign = 'right'; ctx.fillText('1', cdf.x1, cdf.y + cdf.h + 5)
    // u falls onto the bar
    const greedy = STRATS[S.strat] === 'greedy'
    const ux = greedy ? cdf.x0 + (sm.keep[0] * w) / 2 : cdf.x0 + S.u * w, drop = eout(clamp(p / 0.4))
    const uy = lerp(cdf.y - 60, cdf.y - 2, drop)
    ctx.fillStyle = rgba(C.ink); ctx.beginPath(); ctx.moveTo(ux, uy); ctx.lineTo(ux - 5, uy - 9); ctx.lineTo(ux + 5, uy - 9); ctx.closePath(); ctx.fill()
    ctx.font = F.mono(10.5); ctx.textAlign = 'center'; ctx.textBaseline = 'bottom'; ctx.fillStyle = rgba(C.ink2)
    ctx.fillText(greedy ? 'argmax' : `u = ${S.u.toFixed(2)}`, ux, uy - 11)
    // the chosen token flies up to the end of the prompt
    const text = sm.tok ? sm.tok.text : ' …'
    const endX = sentence(clamp((p - 0.85) / 0.1), text)
    if (p > 0.5 && p < 0.95) {
      const f = eio(clamp((p - 0.5) / 0.35)), tx = endX + 12, ty = L.sentY - 8
      const qx = lerp(ux, tx, f), qy = lerp(cdf.y, ty, f) - Math.sin(f * Math.PI) * 60
      drawChip(qx - 20, qy, { text, c: seq.length % 7 }, 1 - clamp((p - 0.85) / 0.1), 20, true)
    }
    const segs: [string, RGB][] = [[stratName(), C.ink], ['   →   ', C.mute]]
    if (sm.tok) segs.push(
      [tokLabel(sm.tok.text), C.ink], ['   ·   p_model = ', C.mute], [pctS(sm.p[sm.pick]), C.ink2],
      ['   ·   p_draw = ', C.mute], [pctS(sm.keep[sm.pick]), C.ink2], ['   ·   ID ', C.mute], [String(sm.tok.id), C.ink2],
    )
    else segs.push(['a token outside the top 256', C.ink])
    const precision = sm.hi - sm.lo < 0.01 ? 4 : 2
    const why = greedy
      ? tr('Greedy decoding always selects the highest-scoring token.')
      : tf('The draw u = {} falls in the interval [{}, {}).', S.u.toFixed(precision), sm.lo.toFixed(precision), sm.hi.toFixed(precision))
    const tail = STRATS[S.strat] === 'top-p' && sm.tail > 0
      ? tr(' The top-p cutoff falls beyond the 256 stored logits. The diagram approximates the remaining probability as one group.')
      : !sm.tok ? tf(' Only the top 256 logits are stored. The other 50,001 tokens have a combined probability of {}.', pctS(sm.d.rest)) : ''
    mk.formula = { segs, note: why + tail }
  }

  function draw() {
    useCtx(ctx)
    stage.begin()
    mk.begin()
    const pl = prog('logits'), pt = prog('temp'), ps = prog('softmax'), pS = prog('sample')
    if (pl <= 0) sceneLnf(prog('lnf'))
    else if (pt <= 0) sceneLogits(pl)
    else if (ps <= 0) sceneTemp(pt)
    else if (pS <= 0) sceneSoftmax(ps)
    else sceneSample(pS)
    mk.drawFormula()
  }

  function caption(id: string): [string, string] {
    switch (id) {
      case 'lnf': return ['After the last of GPT-2 small’s 12 blocks, ln_f normalizes the vector at the final position. That vector is all the output layer needs for the next prediction.', '[1 × 768]']
      case 'logits': return ['GPT-2 reuses W_Eᵀ as the output matrix W_U. Each logit is a dot product over all 768 dimensions. The grid shows just 8 dimensions for the 6 highest-scoring candidates.', '[1×768]·[768×50,257] · 77M FLOPs']
      case 'temp': return ['Divide the logits by the temperature T before softmax. Lowering T widens the gaps between scores. Raising T narrows them.', 'z / T']
      case 'softmax': return ['The probabilities of all 50,257 tokens sum to 1. Raise the temperature and compare the top candidates with the probability mass in the tail on the right.', 'p = softmax(z / T)']
      default: return ['Greedy decoding always takes the top candidate. Sampling draws a token according to its probability. Top-k and top-p narrow the candidate list and rescale the probabilities before sampling.', 'sample · greedy · top-k · top-p']
    }
  }

  // what each phase offers: logit cells to hover, then the controls under the stage
  const HINTS: Record<string, string> = {
    logits: 'Hover a result cell to see how it is computed; click or tap it to pin it.',
    temp: 'Adjust T to change the gaps between scaled logits.',
    softmax: 'Raise T to give lower-ranked tokens more probability.',
    sample: 'Choose a strategy in Parameters. Resample draws again when the strategy uses randomness.',
  }
  if (reduced && player.t === 0) player.t = player.start('softmax') + 3
  player.describe = (i) => caption(PHASES[i].id)
  const stop = runLoop((dt) => {
    player.tick(dt)
    draw()
    player.updateUI()
    const cur = player.cur(), [t, s] = caption(cur.id)
    frame.setCaption(cur.name, cur.short ?? cur.name, t, s)
    frame.setHint(HINTS[cur.id] ?? '')
  }, () => !player.playing)
  return () => { stop(); player.destroy(); stage.destroy() }
}
