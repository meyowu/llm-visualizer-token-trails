import { F, fillRich, serifAt } from '../../core/draw'
import { raw, t, tf } from '../../core/i18n'
import { C, blend, rgba, type RGB } from '../../core/theme'
import { clamp, eout, lerp } from '../../core/util'
import { fmtBytes, fmtTokens, kindOf, kvBytes, modelById, type Model } from '../../lib/models/data'
import type { Nav } from '../registry'
import { mountExhibit, words, type Env } from '../kit'
import { KIND_NOTE, drawAttnCell, fine, kindLine, layerWord, nf, noRope, patternText } from './layers'

/*
 * Hybrid attention: why the long-context models of 2026 no longer keep every token in every layer. What a full,
 * a sliding-window, a compressed and a linear layer each keep (toy sizes), how four real models mix them, what a
 * token can still see through a stack of windows (toy), and the real KV cache of each model next to the cache the
 * same shapes would need if every layer kept every token. The real numbers are those of src/data/models.json.
 */

const PHASES = [
  { id: 'wall', name: 'Every token in every layer', short: 'Cost', dur: 9 },
  { id: 'kinds', name: 'What each kind of layer keeps', short: 'Kinds', dur: 11 },
  { id: 'mix', name: 'How four models mix them', short: 'Mix', dur: 9 },
  { id: 'reach', name: 'What a token can still see', short: 'Reach', dur: 10 },
  { id: 'cache', name: 'KV cache against context', short: 'Cache', dur: 9 },
]

const IDS = ['gemma-4-31b', 'qwen3.5-397b-a17b', 'deepseek-v4-flash', 'kimi-k3']
const MS = IDS.map(modelById)

const COMPARE: Record<string, [string, string]> = {
  wall: ['How big the cache gets', 'serving/kv-cache?phase=size'],
  kinds: ['Mamba’s fixed state', 'lineage/mamba?phase=cost'],
  mix: ['DeepSeek-V4-Flash’s layers', 'lineage/compare?a=deepseek-v4-flash&phase=layers'],
  reach: ['Attention, cell by cell', 'anatomy/attention'],
  cache: ['Kimi K3’s cache', 'lineage/compare?a=kimi-k3&phase=kv'],
}

/** Numbers one layer would cache per token if it kept every token: its own entry, or for a linear layer the model's full (or latent) entry. */
function entryOf(m: Model, code: string): number {
  const k = m.attn.kinds[code]
  if (k.perToken) return k.perToken
  const keeps = Object.values(m.attn.kinds).find((o) => o.kind === 'F' || o.kind === 'M')
  return keeps?.perToken ?? 0
}
/** The cache, in 16-bit, if every layer of this model kept every one of n tokens. No such model was built: arithmetic on its shapes. */
const allFull = (m: Model, n: number) => 2 * n * [...m.attn.codes].reduce((s, c) => s + entryOf(m, c), 0)
/** Layers that keep every token as they are (full or latent). */
const keepers = (m: Model) => [...m.attn.codes].filter((c) => kindOf(m, c) === 'F' || kindOf(m, c) === 'M').length
const join = (pieces: string[]) => pieces.filter(Boolean).map((s) => t(s)).join(' · ')

/* the toy sizes of the Kinds and Reach scenes */
const TOY_N = 48, TOY_W = 8, TOY_R = 4, TOY_STATE = 6
const REACH_N = 25, REACH_W = 4, REACH_LAYERS = ['S', 'S', 'S', 'F'] as const

export function mountHybrid(root: HTMLElement, nav: Nav): () => void {
  const k3 = modelById('kimi-k3'), g4 = modelById('gemma-4-31b')
  const gWin = g4.attn.kinds.S.window ?? 0, gRun = g4.attn.codes.indexOf('F')
  const CAPS: Record<string, [string, string]> = {
    wall: [tf('A KV cache holds keys and values for every token in every layer, so it grows with layers × tokens. At {} tokens {} would need {} for one sequence that way; as built it holds {}. Each model here keeps every token in only some of its layers, or in none.',
      fmtTokens(k3.context), k3.name, fmtBytes(allFull(k3, k3.context)), fmtBytes(kvBytes(k3, k3.context))), 'cache ∝ layers × tokens'],
    kinds: [`A full layer keeps every token. A sliding-window layer keeps only the last few. A compressed layer keeps the last few and pools the older ones, several tokens into one entry. A linear layer folds everything into a state of fixed size. Toy sizes: a window of ${TOY_W}, ${TOY_R} tokens per entry.`, 'kept: n · w · w + n / r · fixed'],
    mix: [tf('One column per layer. No model here uses one kind throughout. {}: {}. {}: {}. {}: {}. {}: {}.', ...MS.flatMap((m) => [m.name, join(patternText(m))])), tf('layers that keep every token: {}', MS.map((m) => `${keepers(m)}/${m.layers}`).join(' · '))],
    reach: [`A sliding-window layer reads only nearby tokens, but layers stack: each one widens what the last token has heard of by a window, and one full layer reaches everything at once. Toy: ${REACH_N} tokens, a window of ${REACH_W}.`, 'after k window layers: k (w − 1) + 1 tokens'],
    cache: ['Solid: the cache each model holds for one sequence, in 16-bit, up to its context length. Dashed: the same shapes if every layer kept every token. Window and linear layers go flat; compressed layers climb at a fraction of the slope.', 'Σ layers min(n, window) × per token + blocks, or a state'],
  }

  return mountExhibit(root, nav, {
    frame: {
      formulaHint: '',
      eyebrow: 'Architectures · Long context',
      title: 'Hybrid attention',
      subtitle: 'full attention in some layers, something cheaper in the rest',
      specs: [
        { label: 'models', value: 'Gemma 4 · Qwen3.5 · DeepSeek-V4 · Kimi K3' },
        { label: 'context', value: MS.map((m) => fmtTokens(m.context)).join(' · ') },
        { label: 'layers', value: MS.map((m) => m.layers).join(' · ') },
        { label: 'shown', value: 'real shapes', real: `window ${TOY_W}, ${TOY_R} per entry`, realLabel: 'Kinds and Reach: toy' },
      ],
    },
    size: [1040, 500],
    aria: 'Hybrid attention in four long-context language models: the cache if every layer kept every token next to the cache as built, what a full, sliding-window, compressed and linear layer each keep, the layer map of each model, what a token can see through stacked windows, and the KV cache against context length.',
    phases: PHASES, learn: 'hybrid', tokens: words([]), compare: COMPARE, compareLabel: 'Related', caps: CAPS,
    still: ['wall', 8],
    hints: {
      mix: 'Hover a layer to read it.',
      cache: 'Hover the chart to read the cache at that length.',
    },
    scenes: (env) => scenes(env, { gWin, gRun, g4 }),
  })
}

function scenes({ stage, ctx, mk, k }: Env, real: { gWin: number; gRun: number; g4: Model }) {
  const { title } = k
  const pad = 36, top = 40, bot = 34
  const HUE = (): RGB[] => [C.tok[0], C.tok[1], C.tok[3], C.tok[4]]

  let mouse: [number, number] | null = null
  stage.canvas.addEventListener('pointermove', (e) => { mouse = stage.local(e) as [number, number] })
  stage.canvas.addEventListener('pointerleave', () => { mouse = null })
  const inside = (x: number, y: number, w: number, h: number) => !!mouse && mouse[0] >= x && mouse[0] <= x + w && mouse[1] >= y && mouse[1] <= y + h

  /** A model's name in the serif, in its colour, with a note after or under it. */
  function name(m: Model, col: RGB, x: number, y: number, a: number, sub?: string, inline = false) {
    ctx.font = serifAt(19); ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic'; ctx.fillStyle = rgba(col, a)
    const w = raw(() => { ctx.fillText(m.name, x, y); return ctx.measureText(m.name).width })
    if (sub) { ctx.font = F.small; ctx.fillStyle = rgba(C.mute, a); raw(() => (inline ? fillRich(sub, x + w + 12, y) : fillRich(sub, x, y + 16))) }
  }
  function hatch(x: number, y: number, w: number, h: number, col: RGB, a: number, step = 5) {
    ctx.save(); ctx.beginPath(); ctx.rect(x, y, w, h); ctx.clip()
    ctx.strokeStyle = rgba(col, 0.5 * a); ctx.lineWidth = 1
    for (let d = -h; d < w; d += step) { ctx.beginPath(); ctx.moveTo(x + d, y + h); ctx.lineTo(x + d + h, y); ctx.stroke() }
    ctx.restore()
  }
  const label = (s: string, x: number, y: number, a: number, col: RGB = C.mute, align: CanvasTextAlign = 'left') => { ctx.font = F.small; ctx.textAlign = align; ctx.textBaseline = 'alphabetic'; ctx.fillStyle = rgba(col, a); ctx.fillText(s, x, y) }
  const value = (s: string, x: number, y: number, a: number, col: RGB) => { ctx.font = F.mono(12, 600); ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic'; ctx.fillStyle = rgba(col, a); raw(() => ctx.fillText(s, x, y)) }

  /* ---------- 1: every token in every layer ---------- */
  function sceneWall(p: number) {
    const { W, H } = stage, hue = HUE()
    const xs = pad + 210, xr = W - pad - 150, rowH = (H - top - bot - 30) / MS.length
    const most = Math.max(...MS.map((m) => allFull(m, m.context)))
    const a0 = eout(clamp(p / 0.1))
    MS.forEach((m, r) => {
      const y0 = top + 16 + r * rowH, full = allFull(m, m.context), built = kvBytes(m, m.context)
      name(m, hue[r], pad, y0 + 22, a0, tf('{} layers · {} tokens', m.layers, fmtTokens(m.context)))
      // outlined: every layer keeps every token; filled: as built
      const g1 = eout(clamp((p - 0.08 - r * 0.04) / 0.3)), g2 = eout(clamp((p - 0.45 - r * 0.04) / 0.25))
      const wf = (xr - xs) * (full / most) * g1, wb = Math.max(2, (xr - xs) * (built / most)) * g2
      ctx.strokeStyle = rgba(hue[r], 0.7 * a0); ctx.lineWidth = 1; ctx.strokeRect(xs + 0.5, y0 + 4.5, Math.max(0, wf - 1), 17); hatch(xs, y0 + 4, wf, 18, hue[r], a0)
      if (g1 > 0.9) value(fmtBytes(full), xs + wf + 10, y0 + 18, eout(clamp((g1 - 0.9) / 0.1)), C.ink2)
      ctx.fillStyle = rgba(hue[r], 0.9 * g2); ctx.fillRect(xs, y0 + 28, wb, 18)
      if (g2 > 0.9) {
        const av = eout(clamp((g2 - 0.9) / 0.1))
        value(fmtBytes(built), xs + wb + 10, y0 + 42, av, hue[r])
        ctx.font = F.mono(12, 600); const vw = raw(() => ctx.measureText(fmtBytes(built)).width)
        label(tf('{}× less', (full / built).toFixed(full / built < 10 ? 1 : 0)), xs + wb + 22 + vw, y0 + 42, av)
      }
    })
    const la = eout(clamp((p - 0.3) / 0.15)), ly = H - bot - 4
    ctx.strokeStyle = rgba(C.ink2, 0.7 * la); ctx.lineWidth = 1; ctx.strokeRect(xs + 0.5, ly - 10.5, 13, 11); hatch(xs, ly - 11, 14, 12, C.ink2, la, 4)
    label('if every layer kept every token', xs + 20, ly, la)
    ctx.font = F.small; const lw = ctx.measureText(t('if every layer kept every token')).width
    ctx.fillStyle = rgba(C.ink2, 0.9 * la); ctx.fillRect(xs + 44 + lw, ly - 11, 14, 12)
    label('as built', xs + 64 + lw, ly, la)
    mk.formula = {
      segs: MS.flatMap((m, r) => [...(r ? [['     ', C.mute] as [string, RGB]] : []), [m.name, hue[r]] as [string, RGB], [`  ${fmtBytes(allFull(m, m.context))} → ${fmtBytes(kvBytes(m, m.context))}`, C.ink2] as [string, RGB]]),
      note: 'One sequence, in 16-bit, at each model’s full context. The hatched bar is arithmetic on the model’s own shapes: every layer caching every token the way its window, full or latent layers do. No such model was built.',
    }
  }

  /* ---------- 2: what each kind keeps (toy) ---------- */
  function sceneKinds(p: number) {
    const { W, H } = stage
    // the grid starts past the widest row label (Chinese runs wider)
    ctx.font = F.small
    const lw = Math.max(...['every token', tf('the last {}', TOY_W), tf('the last {} + 1 per {}', TOY_W, TOY_R), 'a fixed state'].map((s) => ctx.measureText(s).width))
    const xs = pad + Math.max(150, Math.ceil(lw) + 16), xr = W - pad - 120, cw = (xr - xs) / TOY_N, g = 2, ch = 26
    const n = clamp(Math.floor(1 + clamp((p - 0.05) / 0.8) * (TOY_N - 1) + 0.001), 1, TOY_N)
    const a0 = eout(clamp(p / 0.08)), rowH = (H - top - bot - 40) / 4
    const tok = (i: number) => C.tok[i % 7]
    const old = Math.max(0, n - TOY_W), entries = Math.floor(old / TOY_R)
    // the tokens so far, along the top
    label(tf('{} tokens so far', n), xs, top + 8, a0, C.ink2)
    const rows: [string, string, number, (y: number) => void][] = [
      ['full', 'every token', n, (y) => { for (let i = 0; i < n; i++) { ctx.fillStyle = rgba(tok(i), 0.9 * a0); ctx.fillRect(xs + i * cw, y, cw - g, ch) } }],
      ['sliding window', tf('the last {}', TOY_W), Math.min(n, TOY_W), (y) => {
        for (let i = 0; i < n; i++) {
          if (i >= old) { ctx.fillStyle = rgba(tok(i), 0.9 * a0); ctx.fillRect(xs + i * cw, y, cw - g, ch) }
          else { ctx.strokeStyle = rgba(C.faint, 0.9 * a0); ctx.lineWidth = 1; ctx.strokeRect(xs + i * cw + 0.5, y + 0.5, cw - g - 1, ch - 1) }
        }
      }],
      ['compressed', tf('the last {} + 1 per {}', TOY_W, TOY_R), Math.min(n, TOY_W) + entries, (y) => {
        for (let b = 0; b < entries; b++) {
          // one entry for a block of tokens, in the blend of their hues, under a bracket over the block
          const x0 = xs + b * TOY_R * cw, bw = TOY_R * cw - g
          ctx.strokeStyle = rgba(C.faint, a0); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0 + 0.5, y + 6); ctx.lineTo(x0 + 0.5, y + 0.5); ctx.lineTo(x0 + bw - 0.5, y + 0.5); ctx.lineTo(x0 + bw - 0.5, y + 6); ctx.stroke()
          ctx.fillStyle = rgba(blend(Array.from({ length: TOY_R }, (_, j) => tok(b * TOY_R + j)), Array(TOY_R).fill(1 / TOY_R)), 0.9 * a0)
          ctx.fillRect(x0 + (bw - (cw - g)) / 2, y + 6, cw - g, ch - 6)
        }
        for (let i = entries * TOY_R; i < n; i++) {
          if (i >= old) { ctx.fillStyle = rgba(tok(i), 0.9 * a0); ctx.fillRect(xs + i * cw, y, cw - g, ch) }
          else { ctx.strokeStyle = rgba(tok(i), 0.6 * a0); ctx.lineWidth = 1; ctx.strokeRect(xs + i * cw + 0.5, y + 0.5, cw - g - 1, ch - 1) }
        }
      }],
      ['linear', 'a fixed state', TOY_STATE, (y) => {
        // the state: the same few numbers whatever n, every token folded in
        const all = blend(Array.from({ length: Math.min(n, 7) }, (_, j) => tok(j)), Array(Math.min(n, 7)).fill(1 / Math.min(n, 7)))
        for (let j = 0; j < TOY_STATE; j++) { ctx.fillStyle = rgba(all, (0.55 + 0.4 * ((j * 7) % 5) / 5) * a0); ctx.fillRect(xs + j * cw * 1.6, y, cw * 1.6 - g, ch) }
        for (let i = 0; i < n; i++) { ctx.fillStyle = rgba(tok(i), 0.5 * a0); ctx.fillRect(xs + i * cw, y + ch + 6, cw - g, 3) }
      }],
    ]
    rows.forEach(([nm, what, kept, draw], r) => {
      const y = top + 30 + r * rowH
      title(nm, pad, y + 12, a0)
      label(what, pad, y + 28, a0)
      draw(y)
      value(String(kept), xr + 16, y + 14, a0, C.ink)
      label(r === 3 ? 'numbers, fixed' : 'kept', xr + 16, y + 30, a0)
    })
    mk.formula = {
      segs: [[tf('{} tokens', n), C.ink], ['     ', C.mute], [`${t('full')} ${n}`, C.ink2], ['  ·  ', C.mute], [`${t('sliding window')} ${Math.min(n, TOY_W)}`, C.ink2], ['  ·  ', C.mute], [`${t('compressed')} ${Math.min(n, TOY_W)} + ${entries}`, C.ink2], ['  ·  ', C.mute], [`${t('linear')} ${t('a fixed state')}`, C.ink2]],
      note: 'Toy sizes. A compressed entry is drawn in the blend of its tokens’ hues: it stands for all of them. Outlined cells are tokens the layer no longer holds, or ones still waiting for their block to fill.',
    }
  }

  /* ---------- 3: how four models mix them ---------- */
  function sceneMix(p: number) {
    const { W, H } = stage, hue = HUE()
    const xs = pad + 10, maxL = Math.max(...MS.map((m) => m.layers)), cw = Math.min(11, (W - pad - xs) / maxL), gap = cw > 7 ? 2 : 1
    const rowH = (H - top - bot - 34) / MS.length, ha = 30
    let hover: { m: Model; i: number; r: number } | null = null
    MS.forEach((m, r) => {
      const y0 = top + 26 + r * rowH, a0 = eout(clamp((p - r * 0.05) / 0.1))
      name(m, hue[r], pad, y0 - 10, a0, join(patternText(m)), true)
      for (let i = 0; i < m.layers; i++) {
        const a = eout(clamp((p * 1.5 - r * 0.08 - (i / maxL) * 0.6) / 0.2)), x = xs + i * cw
        if (a <= 0) continue
        const code = m.attn.codes[i], on = inside(x, y0 - 4, cw, ha + 8)
        if (on) hover = { m, i, r }
        drawAttnCell(ctx, kindOf(m, code), x, y0, cw - gap, ha, hue[r], a * (on ? 1 : 0.9), noRope(m, code), fine(m, code))
        if (on) { ctx.strokeStyle = rgba(C.ink, a); ctx.lineWidth = 1.5; ctx.strokeRect(x - 1, y0 - 1, cw - gap + 2, ha + 2) }
      }
      label(tf('{} of {} layers keep every token', keepers(m), m.layers), W - pad, y0 - 10, eout(clamp((p - 0.5) / 0.2)), C.ink2, 'right')
    })
    const h = hover as { m: Model; i: number; r: number } | null
    if (h) {
      const code = h.m.attn.codes[h.i]
      mk.formula = { segs: [[h.m.name, hue[h.r]], [`  ${t(`layer ${h.i + 1} of ${h.m.layers}`)}`, C.ink], ['  ·  ', C.mute], [t(layerWord(h.m, code)), C.ink], ['  ', C.mute], [kindLine(h.m, code), C.ink2]], note: KIND_NOTE[kindOf(h.m, code)] }
    } else {
      mk.formula = { segs: MS.flatMap((m, r) => [...(r ? [['     ', C.mute] as [string, RGB]] : []), [m.name, hue[r]] as [string, RGB], [`  ${keepers(m)}/${m.layers}`, C.ink2] as [string, RGB]]), note: 'How much of a column is filled is what the layer keeps per token: every token (full), a compressed latent, only a window, a window plus one entry per block (compressed), or a fixed state (outlined).' }
    }
  }

  /* ---------- 4: what a token can still see (toy) ---------- */
  function sceneReach(p: number) {
    const { W, H } = stage
    const xs = pad + 190, xr = W - pad - 150, cw = (xr - xs) / REACH_N, g = 3, ch = 24
    const rows = REACH_LAYERS.length + 1, rowH = (H - top - bot - 20) / rows
    const tok = (i: number) => C.tok[i % 7], last = REACH_N - 1
    // tokens whose information the last token holds after each layer; row 0 is the input
    const reach: number[] = [1]
    for (const kd of REACH_LAYERS) reach.push(kd === 'F' ? REACH_N : Math.min(REACH_N, reach[reach.length - 1] + REACH_W - 1))
    for (let l = 0; l < rows; l++) {
      // the input at the bottom, layers stacked above it
      const y = top + 10 + (rows - 1 - l) * rowH, a = eout(clamp((p - 0.04 - l * 0.17) / 0.14))
      if (a <= 0) continue
      const kd = l ? REACH_LAYERS[l - 1] : null
      title(l ? tf('layer {}', l) : 'tokens', pad, y + 10, a)
      label(l ? (kd === 'F' ? 'full attention' : tf('sliding window of {}', REACH_W)) : 'the last is being written', pad, y + 26, a)
      for (let i = 0; i < REACH_N; i++) {
        const x = xs + i * cw, has = i > last - reach[l]
        if (has) { ctx.fillStyle = rgba(tok(i), (i === last ? 1 : 0.85) * a); ctx.fillRect(x, y, cw - g, ch) }
        else { ctx.strokeStyle = rgba(C.faint, a); ctx.lineWidth = 1; ctx.strokeRect(x + 0.5, y + 0.5, cw - g - 1, ch - 1) }
      }
      if (l) {
        // what this layer's last position reads directly: its window in the row below (or all of it)
        const from = kd === 'F' ? 0 : last - REACH_W + 1, yb = y + ch + 5, x0 = xs + from * cw, x1 = xs + REACH_N * cw - g
        ctx.strokeStyle = rgba(C.ink, 0.7 * a); ctx.lineWidth = 1.2
        ctx.beginPath(); ctx.moveTo(x0, yb + 6); ctx.lineTo(x0, yb); ctx.lineTo(x1, yb); ctx.lineTo(x1, yb + 6); ctx.stroke()
        label(kd === 'F' ? 'reads every position below' : tf('reads {} positions below', REACH_W), x0, yb + 20, a)
      }
      ctx.strokeStyle = rgba(C.ink, a); ctx.lineWidth = 1.5; ctx.strokeRect(xs + last * cw - 1, y - 1, cw - g + 2, ch + 2)
      value(String(reach[l]), xr + 16, y + 13, a, C.ink)
      label(l ? (reach[l] === REACH_N ? 'tokens: all of them' : 'tokens heard of') : 'token: itself', xr + 16, y + 29, a)
    }
    const { gWin, gRun, g4 } = real
    mk.formula = {
      segs: [[`${REACH_LAYERS.length} ${t('layers')}`, C.ink], ['     ', C.mute], [reach.slice(1).join(' → '), C.ink2], ['     ', C.mute], [g4.name, HUE()[0]], [`  ${gRun} × (${nf(gWin)} − 1) + 1 = ${nf(gRun * (gWin - 1) + 1)}`, C.ink2]],
      note: tf('Toy sizes on the canvas. In {}, {} sliding-window layers of {} tokens come before each full layer: they reach {} tokens back, and the full layer reaches all {}.', g4.name, gRun, nf(gWin), nf(gRun * (gWin - 1) + 1), nf(g4.context)),
    }
  }

  /* ---------- 5: the KV cache against context ---------- */
  function sceneCache(p: number) {
    const { W, H } = stage, hue = HUE()
    const x0 = pad + 80, x1 = W - pad - 200, y0 = top + 16, y1 = H - bot - 30
    const nMax = Math.max(...MS.map((m) => m.context)), nMin = 128
    const lo = Math.log2(nMin), hiN = Math.log2(nMax)
    const X = (n: number) => lerp(x0, x1, (Math.log2(n) - lo) / (hiN - lo))
    const ylo = Math.floor(Math.log2(Math.min(...MS.map((m) => kvBytes(m, nMin))))) - 1, yhi = Math.ceil(Math.log2(Math.max(...MS.map((m) => allFull(m, m.context))))) + 1
    const Y = (b: number) => lerp(y1, y0, (Math.log2(b) - ylo) / (yhi - ylo))
    const a0 = eout(clamp(p / 0.12))
    ctx.lineWidth = 1; ctx.font = F.mono(10.5); ctx.fillStyle = rgba(C.mute, a0)
    for (let e = Math.ceil(ylo); e <= yhi; e++) {
      if (e % 5 !== 0) continue
      ctx.strokeStyle = rgba(C.faint, 0.45 * a0); ctx.beginPath(); ctx.moveTo(x0, Y(2 ** e)); ctx.lineTo(x1, Y(2 ** e)); ctx.stroke()
      ctx.textAlign = 'right'; raw(() => ctx.fillText(fmtBytes(2 ** e), x0 - 8, Y(2 ** e) + 4))
    }
    for (let e = Math.ceil(lo); e <= hiN; e += 2) {
      ctx.strokeStyle = rgba(C.faint, 0.3 * a0); ctx.beginPath(); ctx.moveTo(X(2 ** e), y0); ctx.lineTo(X(2 ** e), y1); ctx.stroke()
      ctx.textAlign = 'center'; raw(() => ctx.fillText(fmtTokens(2 ** e), X(2 ** e), y1 + 16))
    }
    ctx.textAlign = 'left'; ctx.fillText('tokens in the sequence (log)', x0, y1 + 30)
    ctx.save(); ctx.translate(pad + 8, (y0 + y1) / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = 'center'; ctx.fillText('KV cache, 16-bit (log)', 0, 0); ctx.restore()

    const grow = eout(clamp((p - 0.1) / 0.6)), steps = 90
    MS.forEach((m, r) => {
      const nEnd = Math.max(nMin, Math.min(m.context, 2 ** lerp(lo, hiN, grow)))
      const curve = (f: (n: number) => number) => {
        ctx.beginPath()
        for (let s = 0; s <= steps; s++) { const n = 2 ** lerp(lo, Math.log2(nEnd), s / steps); if (s) ctx.lineTo(X(n), Y(f(n))); else ctx.moveTo(X(n), Y(f(n))) }
        ctx.stroke()
      }
      ctx.strokeStyle = rgba(hue[r], 0.55 * a0); ctx.lineWidth = 1; ctx.setLineDash([3, 4]); curve((n) => allFull(m, n)); ctx.setLineDash([])
      ctx.strokeStyle = rgba(hue[r], a0); ctx.lineWidth = 2; curve((n) => kvBytes(m, n))
      if (nEnd >= m.context) { ctx.fillStyle = rgba(hue[r], a0); ctx.beginPath(); ctx.arc(X(m.context), Y(kvBytes(m, m.context)), 4, 0, 7); ctx.fill() }
      const la = eout(clamp((p - 0.6) / 0.15))
      name(m, hue[r], x1 + 24, y0 + 16 + r * 58, la, `${fmtBytes(kvBytes(m, m.context))} ${tf('at {} tokens', fmtTokens(m.context))}`)
    })
    const la = eout(clamp((p - 0.6) / 0.15)), ly = y0 + 16 + MS.length * 58
    ctx.strokeStyle = rgba(C.ink2, 0.7 * la); ctx.lineWidth = 1; ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(x1 + 24, ly - 4); ctx.lineTo(x1 + 48, ly - 4); ctx.stroke(); ctx.setLineDash([])
    label('every layer, every token', x1 + 56, ly, la)
    let n = 32768
    if (mouse && mouse[0] >= x0 && mouse[0] <= x1 && mouse[1] >= y0 && mouse[1] <= y1) n = Math.round(2 ** lerp(lo, hiN, (mouse[0] - x0) / (x1 - x0)))
    const xn = X(n)
    ctx.strokeStyle = rgba(C.ink, 0.35 * a0); ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(xn, y0); ctx.lineTo(xn, y1); ctx.stroke(); ctx.setLineDash([])
    MS.forEach((m, r) => { if (n <= m.context) { ctx.fillStyle = rgba(hue[r], a0); ctx.beginPath(); ctx.arc(xn, Y(kvBytes(m, n)), 3, 0, 7); ctx.fill() } })
    mk.formula = {
      segs: [[tf('{} tokens', fmtTokens(n)), C.ink], ...MS.flatMap((m, r) => [['    ', C.mute] as [string, RGB], [m.name, hue[r]] as [string, RGB], [`  ${n <= m.context ? fmtBytes(kvBytes(m, n)) : '—'}`, C.ink] as [string, RGB]])],
      note: 'One sequence. A server holds this for every sequence in its batch, on top of the weights.',
    }
  }

  return { wall: sceneWall, kinds: sceneKinds, mix: sceneMix, reach: sceneReach, cache: sceneCache }
}
