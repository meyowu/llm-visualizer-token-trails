import { F, chipW, drawChip, rr, tokText } from '../../core/draw'
import { raw, t, tf } from '../../core/i18n'
import { C, rgba, type RGB } from '../../core/theme'
import { clamp, eout, lerp } from '../../core/util'
import { MDLM, type Frame } from '../../lib/mdlm/data'
import { bars, distRows, pct, wrap } from '../agents/common'
import type { Nav } from '../registry'
import { mountExhibit, words, type Env } from '../kit'

/*
 * A diffusion language model next to GPT-2: MDLM, a masked diffusion model with GPT-2's tokenizer, run for real
 * (scripts/mdlm-export.ts). One sampling run from all [MASK] to text, how it is trained (hide tokens, guess them
 * back) on a real sentence, one step of the sampler with the model's real distributions, its attention with no
 * causal mask, and what fewer steps cost, scored by GPT-2 small. Only the left-to-right strip of the first scene
 * and GPT-2's mask shape are schematic.
 */

const PHASES = [
  { id: 'order', name: 'One token per pass, or many', short: 'Any order', dur: 11 },
  { id: 'train', name: 'Training: hide and guess', short: 'Train', dur: 12 },
  { id: 'step', name: 'One step of the sampler', short: 'One step', dur: 10 },
  { id: 'attn', name: 'No causal mask', short: 'Mask', dur: 8 },
  { id: 'steps', name: 'Fewer steps, at a price', short: 'Step count', dur: 9 },
]

const COMPARE: Record<string, [string, string]> = {
  order: ['GPT-2 picks one token', 'anatomy/unembed?phase=sample'],
  train: ['Next-token loss', 'training/loss'],
  step: ['Sampling from the distribution', 'anatomy/unembed?phase=sample'],
  attn: ['GPT-2’s causal mask', 'anatomy/attention'],
  steps: ['Why a KV cache', 'serving/kv-cache'],
}

const D = MDLM, L = D.length, T = D.run.steps
const mean = (xs: number[]) => xs.reduce((s, x) => s + x, 0) / xs.length
/** The middle value: a few samples score in the thousands, which a mean would follow. */
const median = (xs: number[]) => { const v = [...xs].sort((a, b) => a - b), h = v.length >> 1; return v.length % 2 ? v[h] : (v[h - 1] + v[h]) / 2 }
const SCORER = 'GPT-2 small'
/** The frame the Step and Mask scenes look at: the one whose input the attention was read on. */
const MID = D.run.frames[D.attn.frame]
/** Tokens unmasked by the end of frame f (−1: none). */
function shown(f: number): Map<number, { text: string; at: number }> {
  const out = new Map<number, { text: string; at: number }>()
  for (let i = 0; i <= f && i < D.run.frames.length; i++) for (const r of D.run.frames[i].reveal) out.set(r.pos, { text: r.text, at: i })
  return out
}

export function mountTextDiffusion(root: HTMLElement, nav: Nav): () => void {
  const lo = D.curve[0], hi = D.curve[D.curve.length - 1], best = D.curve.reduce((b, c) => (median(c.ppl) < median(b.ppl) ? c : b)), c25 = D.guess.cases[0], c85 = D.guess.cases[D.guess.cases.length - 1]
  const right = (c: typeof c25) => c.out.filter((o) => o.right).length
  const CAPS: Record<string, [string, string]> = {
    order: [tf('GPT-2 writes left to right, one token per pass: {} passes for {} tokens. A masked diffusion model starts from {} [MASK] tokens and fills them in over a few steps, a few at a time and in any order. Below is a real run of MDLM in {} steps, at {} tokens where it was trained on {}; its text is rough.', L, L, L, T, L, D.model.trainedLength.toLocaleString('en-US')), tf('{} tokens · {} steps', L, T)],
    train: [tf('Training hides a random share of a text’s tokens and asks for all of them at once, from both sides. Here the trained model guesses a real sentence: with {} hidden it gets {} of {} right, with {} hidden {} of {}.', pct(c25.rate), right(c25), c25.out.length, pct(c85.rate), right(c85), c85.out.length), 'loss: −log p per hidden token, × 1 / t'],
    step: [tf('Every pass gives a distribution at every masked position. Going from t = {} to {}, each masked token is unmasked with probability {}: it is sampled from its distribution and never changed again. Step {} of {} of the run is shown.', MID.t.toFixed(2), MID.s.toFixed(2), pct((MID.t - MID.s) / MID.t), D.attn.frame + 1, T), 'P(unmask) = (t − s) / t'],
    attn: [tf('GPT-2 masks attention so a token sees only what is to its left. This model has no such mask: every position reads both sides, masked or not. Real attention of layer {} of {}, averaged over its {} heads, on the input of that step.', D.attn.layer, D.model.layers, D.model.heads), tf('{} × {} weights, every row sums to 1', L, L)],
    steps: [tf('Fewer steps mean more tokens per step, each chosen without seeing the others chosen with it. From {} to {} steps the median perplexity under {} falls from {} to {}; at {} steps it is {}, no better. Low is not the same as good: the many-step samples here repeat words, which GPT-2 finds likely. Every pass recomputes all positions; GPT-2’s passes reuse a KV cache.', lo.steps, best.steps, SCORER, Math.round(median(lo.ppl)).toLocaleString('en-US'), Math.round(median(best.ppl)).toLocaleString('en-US'), hi.steps, Math.round(median(hi.ppl)).toLocaleString('en-US')), 'tokens per step ≈ length / steps'],
  }

  return mountExhibit(root, nav, {
    frame: {
      formulaHint: '',
      eyebrow: 'Architectures · Vision & diffusion',
      title: 'Diffusion language model',
      subtitle: 'text from masks, many tokens per pass, in any order',
      specs: [
        { label: 'model', value: 'MDLM', real: 'OpenWebText', realLabel: 'trained on' },
        { label: 'layers', value: String(D.model.layers), real: '12' },
        { label: 'd_model', value: String(D.model.hidden), real: '768' },
        { label: 'vocab', value: `${(D.model.vocab - 1).toLocaleString('en-US')} + [MASK]`, real: '50,257' },
        { label: 'drawn', value: `${L} tokens`, real: `${D.model.trainedLength.toLocaleString('en-US')}`, realLabel: 'trained at' },
      ],
    },
    size: [1040, 500],
    aria: 'A masked diffusion language model run for real next to GPT-2: a sampling run from all masks to text, guesses on a real sentence at three masking rates, one sampler step with the model’s distributions, attention without a causal mask, and sample quality against the number of steps.',
    phases: PHASES, learn: 'textdiffusion', tokens: words([]), compare: COMPARE, caps: CAPS,
    still: ['order', 10],
    hints: {
      step: 'Hover a masked token to read its distribution.',
      attn: 'Hover a cell to read it.',
      steps: 'Hover a step count to read its sample.',
    },
    scenes,
  })
}

function scenes({ stage, ctx, mk, k }: Env) {
  const { title } = k
  const pad = 36, top = 40, bot = 34

  let mouse: [number, number] | null = null
  stage.canvas.addEventListener('pointermove', (e) => { mouse = stage.local(e) as [number, number] })
  stage.canvas.addEventListener('pointerleave', () => { mouse = null })
  const inside = (x: number, y: number, w: number, h: number) => !!mouse && mouse[0] >= x && mouse[0] <= x + w && mouse[1] >= y && mouse[1] <= y + h
  const label = (s: string, x: number, y: number, a: number, col: RGB = C.mute, align: CanvasTextAlign = 'left') => { ctx.font = F.small; ctx.textAlign = align; ctx.textBaseline = 'alphabetic'; ctx.fillStyle = rgba(col, a); ctx.fillText(s, x, y) }
  const num = (s: string, x: number, y: number, a: number, col: RGB = C.ink, align: CanvasTextAlign = 'left') => { ctx.font = F.mono(12, 600); ctx.textAlign = align; ctx.textBaseline = 'alphabetic'; ctx.fillStyle = rgba(col, a); raw(() => ctx.fillText(s, x, y)) }

  /** A slot per position, as wide as the token that ends up there, wrapped into rows. */
  function slots(texts: string[], x: number, y: number, maxW: number, rowH: number) {
    const out: { x: number; y: number; w: number }[] = []
    let cx = x, cy = y
    for (const s of texts) {
      const w = Math.max(chipW(s), 44)
      if (cx + w > x + maxW && cx > x) { cx = x; cy += rowH }
      out.push({ x: cx, y: cy, w })
      cx += w + 5
    }
    return out
  }
  /** A position still masked: an outlined chip in the position's hue. */
  function maskChip(b: { x: number; y: number; w: number }, i: number, a: number, hl = false) {
    rr(b.x, b.y - 11, b.w, 22, 5)
    ctx.setLineDash([3, 3]); ctx.lineWidth = hl ? 1.5 : 1; ctx.strokeStyle = rgba(hl ? C.ink : C.tok[i % 7], (hl ? 0.9 : 0.5) * a); ctx.stroke(); ctx.setLineDash([])
  }
  const chip = (b: { x: number; y: number }, text: string, i: number, a: number, hl = false) => drawChip(b.x, b.y, { text, c: i }, a, 22, hl)
  /** Under a masked slot: a token and its probability, clipped to the slot so a long one never runs under its neighbour. */
  function under(b: { x: number; y: number; w: number }, text: string, p: number, a: number, col: RGB) {
    ctx.save(); ctx.beginPath(); ctx.rect(b.x, b.y + 12, b.w + 3, 34); ctx.clip()
    tokText(b.x + 4, b.y + 22, text, a, col, F.mono(11))
    ctx.font = F.mono(10.5); ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillStyle = rgba(C.mute, a); raw(() => ctx.fillText(pct(p), b.x + 4, b.y + 36))
    ctx.restore()
  }

  /* ---------- 1: one token per pass, or many ---------- */
  function sceneOrder(p: number) {
    const { W } = stage
    const a0 = eout(clamp(p / 0.08)), finals = D.run.final.map((x) => x.text)
    // both count passes on one clock: the left-to-right model needs L of them, this run T
    const pass = clamp(Math.floor(clamp((p - 0.06) / 0.82) * (L + 0.999)), 0, L)
    // left to right, schematic: a slot per token, no text (the text below is not GPT-2's)
    const y1 = top + 34, sw = Math.min(26, (W - 2 * pad) / L - 4)
    title('left to right', pad, top + 6, a0)
    label(tf('one token per pass · pass {} of {}', pass, L), pad + 150, top + 6, a0)
    for (let i = 0; i < L; i++) {
      const x = pad + i * (sw + 4)
      rr(x, y1, sw, 22, 5)
      if (i < pass) { ctx.fillStyle = rgba(C.tok[i % 7], (i === pass - 1 ? 0.9 : 0.5) * a0); ctx.fill() }
      else { ctx.setLineDash([3, 3]); ctx.lineWidth = 1; ctx.strokeStyle = rgba(C.tok[i % 7], 0.5 * a0); ctx.stroke(); ctx.setLineDash([]) }
    }
    label('schematic: any autoregressive model', pad, y1 + 42, a0)
    // the real run
    const f = Math.min(pass, T) - 1, done = shown(f), y2 = top + 150
    title('masked diffusion', pad, y2 - 28, a0)
    label(f + 1 < T ? tf('several tokens per step · step {} of {}', Math.max(0, f + 1), T) : tf('done after {} steps', T), pad + 150, y2 - 28, a0, f + 1 < T ? C.mute : C.ink)
    const bx = slots(finals, pad, y2, W - 2 * pad, 34)
    bx.forEach((b, i) => {
      const d = done.get(i)
      if (d) chip(b, d.text, i, a0, d.at === f && f + 1 <= T && pass <= T)
      else maskChip(b, i, a0)
    })
    const yb = bx[bx.length - 1].y + 40
    label(tf('a real run of MDLM, seed {}', D.run.seed), pad, yb, a0)
    // how many tokens each step unmasked
    const gy = yb + 34, gh = 70, gw = Math.min(26, (W - 2 * pad - 160) / T - 4), most = Math.max(...D.run.frames.map((fr) => fr.reveal.length), 1)
    title('unmasked per step', pad, gy + 12, a0)
    D.run.frames.forEach((fr, i) => {
      const x = pad + 160 + i * (gw + 4), h = (fr.reveal.length / most) * gh, on = i <= f
      ctx.fillStyle = rgba(C.ink, (on ? (i === f ? 0.9 : 0.5) : 0.1) * a0); ctx.fillRect(x, gy + gh - h, gw, Math.max(1, h))
      if (on) num(String(fr.reveal.length), x + gw / 2, gy + gh - h - 6, a0, C.ink2, 'center')
      ctx.font = F.mono(10.5); ctx.textAlign = 'center'; ctx.fillStyle = rgba(C.mute, a0); raw(() => ctx.fillText(String(i + 1), x + gw / 2, gy + gh + 14))
    })
    const cur = f >= 0 ? D.run.frames[f] : null
    mk.formula = {
      segs: [[`${t('left to right')}  ${pass} / ${L}`, C.ink2], ['     ', C.mute], [`${t('masked diffusion')}  ${done.size} / ${L}`, C.ink2], ...(cur && pass <= T ? [['     ', C.mute] as [string, RGB], [tf('this step: {} unmasked', cur.reveal.length), C.ink2] as [string, RGB]] : [])],
      note: 'The lower text is the model’s own sample, token by token as it was unmasked. The upper strip only counts passes: it stands for any left-to-right model and shows none of its text.',
    }
  }

  /* ---------- 2: training (real guesses) ---------- */
  function sceneTrain(p: number) {
    const { W } = stage
    const n = D.guess.cases.length, ci = Math.min(n - 1, Math.floor(p * n)), q = p * n - ci, c = D.guess.cases[ci]
    const a0 = eout(clamp(p / 0.06)), texts = D.guess.tokens.map((x) => x.text)
    const y0 = top + 60, bx = slots(texts, pad, y0, W - 2 * pad - 220, 62)
    const hide = eout(clamp((q - 0.05) / 0.2)), guess = eout(clamp((q - 0.35) / 0.25))
    title(tf('{} of the tokens hidden', pct(c.rate)), pad, top + 8, a0)
    label(tf('t = {}', c.rate.toFixed(2)), pad + 260, top + 8, a0)
    const by = new Map(c.out.map((o) => [o.pos, o]))
    bx.forEach((b, i) => {
      const o = by.get(i)
      if (!o) { chip(b, texts[i], i, a0); return }
      // the token fades out behind a mask, then the model's guess is written under it
      if (hide < 1) chip(b, texts[i], i, a0 * (1 - hide))
      maskChip(b, i, a0 * hide)
      if (guess > 0) {
        under(b, o.text, o.p, guess * a0, o.right ? C.ink : C.mute)
        if (o.right) { ctx.fillStyle = rgba(C.ink, 0.7 * guess * a0); ctx.fillRect(b.x, b.y + 13, b.w, 2) }
      }
    })
    // the tally of each rate so far
    const xr = W - pad - 190
    title('guessed right', xr, top + 8, a0)
    D.guess.cases.forEach((cs, j) => {
      const a = j < ci ? a0 : j === ci ? a0 * guess : 0, y = top + 40 + j * 46, ok = cs.out.filter((o) => o.right).length
      if (a <= 0) return
      label(tf('{} hidden', pct(cs.rate)), xr, y, a, j === ci ? C.ink : C.mute)
      num(`${ok} / ${cs.out.length}`, xr + 96, y, a)
      ctx.fillStyle = rgba(C.ink, 0.08 * a); ctx.fillRect(xr, y + 8, 170, 6)
      ctx.fillStyle = rgba(C.ink, 0.6 * a); ctx.fillRect(xr, y + 8, 170 * (ok / cs.out.length), 6)
    })
    const ok = c.out.filter((o) => o.right).length
    mk.formula = {
      segs: [[tf('{} hidden', pct(c.rate)), C.ink], ['     ', C.mute], [tf('{} of {} guessed right', ok, c.out.length), C.ink2], ['     ', C.mute], [tf('mean p of the true token {}', pct(mean(c.out.map((o) => o.pTrue)))), C.ink2]],
      note: 'One forward pass per rate. Under each hidden token: the model’s likeliest token and its probability, underlined when it is the hidden one. The sentence was written for this page, not taken from the training set.',
    }
  }

  /* ---------- 3: one step of the sampler ---------- */
  function sceneStep(p: number) {
    const { W } = stage, fi = D.attn.frame, fr: Frame = MID
    const a0 = eout(clamp(p / 0.08)), finals = D.run.final.map((x) => x.text), before = shown(fi - 1)
    const y0 = top + 62, bx = slots(finals, pad, y0, W - 2 * pad - 270, 60)
    const cand = eout(clamp((p - 0.1) / 0.2)), pick = eout(clamp((p - 0.5) / 0.2))
    title(tf('step {} of {}', fi + 1, T), pad, top + 8, a0)
    label(`t = ${fr.t.toFixed(2)} → ${fr.s.toFixed(2)}`, pad + 130, top + 8, a0)
    const tops = new Map(fr.top.map((x) => [x.pos, x.cands])), rev = new Map(fr.reveal.map((r) => [r.pos, r]))
    let hover = -1
    bx.forEach((b, i) => {
      const d = before.get(i)
      if (d) { chip(b, d.text, i, a0 * 0.75); return }
      const on = inside(b.x, b.y - 12, b.w, 44), r = rev.get(i)
      if (on) hover = i
      if (r && pick > 0) chip(b, r.text, i, a0 * pick, true)
      if (!r || pick < 1) maskChip(b, i, a0 * (r ? 1 - pick : 1), on)
      const c0 = tops.get(i)?.[0]
      if (c0 && cand > 0) under(b, c0[0], c0[1], cand * a0 * (r ? 1 : 0.7), C.ink2)
    })
    // the distribution at one masked position: the hovered one, else the first this step unmasks
    const at = hover >= 0 ? hover : fr.reveal[0]?.pos ?? fr.masked[0], cands = tops.get(at) ?? [], r = rev.get(at)
    const xr = W - pad - 240
    title(tf('position {}', at + 1), xr, top + 8, a0)
    label(r ? 'unmasked in this step' : 'stays masked', xr + 110, top + 8, a0, r ? C.ink : C.mute)
    distRows(bars(cands), xr, top + 44, 240, a0 * cand, { labelW: 92, grow: cand, mark: (row) => !!r && row.text === r.text, col: C.tok[at % 7] })
    if (r && !cands.some((cd) => cd[0] === r.text)) { label('sampled, outside the top 3:', xr, top + 44 + 3 * 24 + 10, a0 * pick); tokText(xr, top + 44 + 4 * 24 + 4, r.text, a0 * pick, C.tok[at % 7]); num(pct(r.p), xr + 240, top + 44 + 4 * 24 + 8, a0 * pick, C.ink, 'right') }
    const b = bx[at]
    if (b) { ctx.strokeStyle = rgba(C.ink, 0.5 * a0); ctx.lineWidth = 1; ctx.strokeRect(b.x - 2.5, b.y - 13.5, b.w + 5, 27) }
    const share = (fr.t - fr.s) / fr.t
    mk.formula = {
      segs: [[`(t − s) / t = (${fr.t.toFixed(2)} − ${fr.s.toFixed(2)}) / ${fr.t.toFixed(2)} = ${pct(share)}`, C.ink], ['     ', C.mute], [tf('{} masked · {} unmasked by this step', fr.masked.length, fr.reveal.length), C.ink2]],
      note: 'Under each masked token: the model’s likeliest token there. Whether a token is unmasked in a step is a coin flip, not a matter of confidence; what it becomes is sampled from its distribution.',
    }
  }

  /* ---------- 4: no causal mask ---------- */
  function sceneAttn(p: number) {
    const { H } = stage, fr = MID, rows = D.attn.rows
    const a0 = eout(clamp(p / 0.1)), cell = Math.min(11, (H - top - bot - 50) / L), size = cell * L
    const xa = pad + 150, ya = top + 34, masked = new Set(fr.masked)
    const peak = Math.max(...rows.flat())
    title('this model', xa, top + 6, a0)
    label(tf('layer {} · mean of {} heads', D.attn.layer, D.model.heads), xa + 100, top + 6, a0)
    let hover: [number, number] | null = null
    for (let i = 0; i < L; i++) {
      const ar = eout(clamp((p * 1.3 - (i / L) * 0.5) / 0.2)) * a0
      for (let j = 0; j < L; j++) {
        const x = xa + j * cell, y = ya + i * cell, w = rows[i][j]
        ctx.fillStyle = rgba(C.tok[j % 7], clamp(Math.sqrt(w / peak)) * 0.95 * ar); ctx.fillRect(x, y, cell - 1, cell - 1)
        if (inside(x, y, cell, cell)) hover = [i, j]
      }
      // which positions are still masked, along both edges
      ctx.fillStyle = rgba(masked.has(i) ? C.mute : C.ink, (masked.has(i) ? 0.45 : 0.8) * a0)
      ctx.fillRect(xa - 8, ya + i * cell, 4, cell - 1); ctx.fillRect(xa + i * cell, ya + size + 4, cell - 1, 4)
    }
    label('reads →', xa - 14, ya + size / 2, a0, C.mute, 'right')
        ctx.fillStyle = rgba(C.ink, 0.8 * a0); ctx.fillRect(xa, ya + size + 16, 10, 4); label('already unmasked', xa + 16, ya + size + 24, a0)
    ctx.fillStyle = rgba(C.mute, 0.45 * a0); ctx.fillRect(xa + 160, ya + size + 16, 10, 4); label('still [MASK]', xa + 176, ya + size + 24, a0)
    // GPT-2's mask, as a shape: what a row may read
    const xg = xa + size + 110, ag = eout(clamp((p - 0.35) / 0.2))
    title('GPT-2', xg, top + 6, ag)
    label('the causal mask, as a shape', xg + 70, top + 6, ag)
    for (let i = 0; i < L; i++) for (let j = 0; j < L; j++) {
      const x = xg + j * cell, y = ya + i * cell
      if (j <= i) { ctx.fillStyle = rgba(C.ink2, 0.35 * ag); ctx.fillRect(x, y, cell - 1, cell - 1) }
      else { ctx.fillStyle = rgba(C.faint, 0.35 * ag); ctx.fillRect(x + cell / 2 - 1, y + cell / 2 - 1, 1.5, 1.5) }
    }
    label('a row reads only columns to its left', xg, ya + size + 24, ag)
    const h = hover as [number, number] | null
    if (h) {
      const [i, j] = h, st = (x: number) => (masked.has(x) ? '[MASK]' : shown(D.attn.frame - 1).get(x)?.text ?? '')
      ctx.strokeStyle = rgba(C.ink, a0); ctx.lineWidth = 1.5; ctx.strokeRect(xa + j * cell - 1, ya + i * cell - 1, cell + 1, cell + 1)
      mk.formula = { segs: [[tf('position {} reads position {}', i + 1, j + 1), C.ink], ['   ', C.mute], [`${st(i).trim() || '␣'} → ${st(j).trim() || '␣'}`, C.ink2], ['   ', C.mute], [pct(rows[i][j]), C.ink], ['   ', C.mute], [j > i ? t('to its right: GPT-2 could not') : j === i ? t('reads itself') : t('to its left'), C.ink2]], note: 'Cells are coloured by the column they read; brightness is the square root of the weight.' }
    } else {
      const rightShare = mean(rows.map((r, i) => r.slice(i + 1).reduce((s, x) => s + x, 0)))
      mk.formula = { segs: [[tf('{} of the attention goes to positions on the right', pct(rightShare)), C.ink], ['     ', C.mute], [tf('{} of {} positions still masked', fr.masked.length, L), C.ink2]], note: 'Mean over rows of the weight above the diagonal. With a causal mask that share is zero.' }
    }
  }

  /* ---------- 5: fewer passes, at a price ---------- */
  function sceneSteps(p: number) {
    const { W, H } = stage, cv = D.curve
    const x0 = pad + 70, x1 = W - pad - 380, y0 = top + 24, y1 = H - bot - 34
    const a0 = eout(clamp(p / 0.1))
    const all = cv.flatMap((c) => c.ppl), lo = Math.log(Math.min(...all) / 1.3), hi = Math.log(Math.max(...all) * 1.3)
    const X = (i: number) => lerp(x0 + 20, x1 - 20, i / (cv.length - 1)), Y = (v: number) => lerp(y1, y0, (Math.log(v) - lo) / (hi - lo))
    ctx.strokeStyle = rgba(C.faint, a0); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x0, y1); ctx.lineTo(x1, y1); ctx.stroke()
    ctx.font = F.mono(10.5); ctx.fillStyle = rgba(C.mute, a0)
    for (const v of [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000]) {
      if (Math.log(v) < lo || Math.log(v) > hi) continue
      ctx.strokeStyle = rgba(C.faint, 0.4 * a0); ctx.beginPath(); ctx.moveTo(x0, Y(v)); ctx.lineTo(x1, Y(v)); ctx.stroke()
      ctx.textAlign = 'right'; raw(() => ctx.fillText(v.toLocaleString('en-US'), x0 - 8, Y(v) + 4))
    }
    ctx.save(); ctx.translate(pad + 8, (y0 + y1) / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = 'center'; ctx.fillText('perplexity of the sample (log)', 0, 0); ctx.restore()
    ctx.textAlign = 'left'; ctx.fillText('sampler steps', x0, y1 + 32)
    let hover = -1
    cv.forEach((c, i) => {
      const a = eout(clamp((p - 0.1 - i * 0.08) / 0.15)) * a0, x = X(i)
      if (inside(x - 24, y0, 48, y1 - y0 + 30)) hover = i
      ctx.font = F.mono(10.5); ctx.textAlign = 'center'; ctx.fillStyle = rgba(C.mute, a0); raw(() => ctx.fillText(String(c.steps), x, y1 + 16))
      for (const v of c.ppl) { ctx.fillStyle = rgba(C.ink, 0.35 * a); ctx.beginPath(); ctx.arc(x, Y(v), 3, 0, 7); ctx.fill() }
      ctx.fillStyle = rgba(C.tok[0], a); ctx.beginPath(); ctx.arc(x, Y(median(c.ppl)), 5, 0, 7); ctx.fill()
    })
    const ln = eout(clamp((p - 0.2) / 0.5))
    ctx.strokeStyle = rgba(C.tok[0], a0); ctx.lineWidth = 2; ctx.beginPath()
    cv.forEach((c, i) => { if (i / (cv.length - 1) > ln) return; if (i) ctx.lineTo(X(i), Y(median(c.ppl))); else ctx.moveTo(X(i), Y(median(c.ppl))) })
    ctx.stroke()
    label('dots: one seed each · line: their median', x0 + 10, y0 - 8, a0)
    // one sample: the hovered step count, else the fewest and the most steps in turn
    const si = hover >= 0 ? hover : p < 0.55 ? 0 : Math.max(0, cv.findIndex((c) => c.steps === T)), s = cv[si], xs = x1 + 40, as = eout(clamp((p - 0.25) / 0.15))
    ctx.strokeStyle = rgba(C.ink, 0.5 * a0); ctx.lineWidth = 1; ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(X(si), y0); ctx.lineTo(X(si), y1); ctx.stroke(); ctx.setLineDash([])
    title(tf('{} steps', s.steps), xs, y0, as)
    label(tf('{} tokens per step', (L / s.steps).toFixed(L / s.steps < 10 ? 1 : 0)), xs + 90, y0, as)
    const lines = wrap(s.sample.trim().replace(/\n+/g, ' ↵ '), W - pad - xs, F.mono(11.5))
    ctx.font = F.mono(11.5); ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic'; ctx.fillStyle = rgba(C.ink, as)
    raw(() => lines.slice(0, 9).forEach((l, i) => ctx.fillText(l, xs, y0 + 28 + i * 18)))
    const yl = y0 + 28 + Math.min(9, lines.length) * 18 + 12
    label(tf('this sample: perplexity {} · median {}', Math.round(s.ppl[0]).toLocaleString('en-US'), Math.round(median(s.ppl)).toLocaleString('en-US')), xs, yl, as, C.ink2)
    label(tf('forward passes: {} on average', mean(s.passes).toFixed(1)), xs, yl + 18, as)
    mk.formula = {
      segs: cv.flatMap((c, i) => [...(i ? [['   ·   ', C.mute] as [string, RGB]] : []), [`${c.steps}`, i === si ? C.ink : C.ink2] as [string, RGB], [` → ${Math.round(median(c.ppl)).toLocaleString('en-US')}`, i === si ? C.ink : C.mute] as [string, RGB]]),
      note: tf('Steps → median perplexity under {} over {} seeds, {} tokens each: lower reads more like text to that model, and repeated words score low too. A step that unmasks nothing reuses the last pass, so passes can be fewer than steps.', SCORER, cv[0].ppl.length, L),
    }
  }

  return { order: sceneOrder, train: sceneTrain, step: sceneStep, attn: sceneAttn, steps: sceneSteps }
}
