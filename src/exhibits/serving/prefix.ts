import { F, drawChip, rr } from '../../core/draw'
import { raw, t, tf } from '../../core/i18n'
import { C, rgba, type RGB } from '../../core/theme'
import { clamp, eout } from '../../core/util'
import { lcp, prefix as X, type Req } from '../../lib/prefix/data'
import { mountExhibit, words, type Env } from '../kit'
import type { Nav } from '../registry'

/*
 * Prefix caching: a server keeps the KV cache of prompts it has seen, in blocks of 16 tokens found by a hash of
 * everything before them, and a new request that starts with the same tokens skips computing them. The requests are
 * real token ids from Qwen3-1.7B's tokenizer and chat template (scripts/prefix-export.ts); the block matching is
 * computed here, in the page. The compute and memory figures are arithmetic on Qwen3-1.7B's sizes, not measured.
 */

const PHASES = [
  { id: 'shared', name: 'Six requests, one prefix', short: 'Shared', dur: 10 },
  { id: 'blocks', name: 'Blocks found by hash', short: 'Blocks', dur: 11 },
  { id: 'order', name: 'One early token', short: 'Order', dur: 10 },
  { id: 'agent', name: 'An agent’s calls', short: 'Agent', dur: 11 },
  { id: 'save', name: 'What a hit saves', short: 'Savings', dur: 9 },
]

const B = 16
const nf = (n: number) => Math.round(n).toLocaleString('en-US')
/** Tokens a request finds in the cache: whole blocks it shares with an earlier request (only full blocks are kept). */
const hitOf = (r: Req, earlier: Req[]) => Math.max(0, ...earlier.map((e) => Math.min(Math.floor(lcp(r.ids, e.ids) / B), Math.floor(e.ids.length / B)) * B))
const hits = (set: Req[]) => set.map((r, i) => hitOf(r, set.slice(0, i)))
/** Each full block's key: a hash (FNV-1a, 32 bits) of the previous block's key and this block's token ids. */
function blockKeys(ids: number[]) {
  const out: number[] = []
  let h = 0x811c9dc5
  for (let b = 0; (b + 1) * B <= ids.length; b++) {
    for (const v of ids.slice(b * B, (b + 1) * B)) for (let k = 0; k < 4; k++) { h ^= (v >>> (8 * k)) & 255; h = Math.imul(h, 0x01000193) >>> 0 }
    out.push(h)
  }
  return out
}
const hex = (h: number) => h.toString(16).padStart(8, '0').slice(0, 6)

const SH = X.shared, SH_HIT = hits(SH)
const SH_TOTAL = SH.reduce((a, r) => a + r.ids.length, 0), SH_COMP = SH.reduce((a, r, i) => a + r.ids.length - SH_HIT[i], 0)
const PREFIX = lcp(SH[0].ids, SH[1].ids)
const TOP = X.timestamp.top, END = X.timestamp.end
const TOP_HIT = hitOf(TOP[1], [TOP[0]]), END_HIT = hitOf(END[1], [END[0]])
const AG = X.agent, AG_HIT = hits(AG)
const FLOP = 2 * X.sizes.params
const tflop = (tokens: number) => (tokens * FLOP) / 1e12
const mib = (tokens: number) => (tokens * X.sizes.kvBytes) / 2 ** 20
/** Six requests at once: KV memory if each holds its own copy, and if the shared blocks are held once. */
const KV_OWN = mib(SH_TOTAL), KV_SHARED = mib(SH_HIT[1] + SH.reduce((a, r) => a + r.ids.length - SH_HIT[1], 0))

const COMPARE: Record<string, [string, string]> = {
  shared: ['why a KV cache', 'serving/kv-cache?phase=prefill'],
  blocks: ['the KV cache in blocks', 'serving/pagedattention?phase=blocks'],
  order: ['shared blocks, copy-on-write', 'serving/pagedattention?phase=share'],
  agent: ['the same run, by context', 'agents/context?phase=cost'],
  save: ['prefill is compute-bound', 'serving/kv-cache?phase=bound'],
}

const CAPS: Record<string, [string, string]> = {
  shared: [`Prefix caching: six people ask the same agent different questions. Every prompt starts with the same ${nf(PREFIX)} tokens of system prompt, tool schemas and the user turn’s header, so a server that kept the first request’s KV cache computes only the rest of the others.`, `${nf(SH_TOTAL)} tokens · ${nf(SH_COMP)} computed`],
  blocks: [`vLLM keeps the cache in blocks of ${B} tokens, each found by a hash of its tokens and of every block before it, so equal keys mean equal prefixes. User 2 finds its first ${SH_HIT[1] / B} blocks; the block where the question starts, and a last block that is not full, are computed.`, `${SH_HIT[1] / B} blocks found · ${B} tokens each`],
  order: [`A match must be exact from the first token. A timestamp at the top of the system prompt changes token ${lcp(TOP[0].ids, TOP[1].ids) + 1}, and the next request finds ${TOP_HIT} tokens; written after the question, the same timestamp leaves ${nf(END_HIT)} to reuse.`, `${TOP_HIT} vs ${nf(END_HIT)} tokens found`],
  agent: [`An agent’s calls grow one prompt, so each call finds the whole of the one before: the follow-up computes only ${nf(AG[2].ids.length - AG_HIT[2])} of ${nf(AG[2].ids.length)} tokens. Clearing old tool results rewrites the context at token ${nf(lcp(AG[1].ids, AG[3].ids) + 1)}, and everything after it is computed again; the compacted context keeps only the system prompt and tool schemas.`, `${nf(AG.reduce((a, r) => a + r.ids.length, 0))} tokens · ${nf(AG.reduce((a, r, i) => a + r.ids.length - AG_HIT[i], 0))} computed`],
  save: [`For the six requests, prefill drops from ${nf(SH_TOTAL)} tokens to ${nf(SH_COMP)}: about ${tflop(SH_TOTAL).toFixed(1)} TFLOP down to ${tflop(SH_COMP).toFixed(1)} on Qwen3-1.7B. Run together, they can also share the cached blocks, and their KV cache takes about ${KV_SHARED.toFixed(0)} MiB instead of ${KV_OWN.toFixed(0)}.`, `${Math.round((1 - SH_COMP / SH_TOTAL) * 100)}% less prefill`],
}

export function mountPrefixCaching(root: HTMLElement, nav: Nav): () => void {
  return mountExhibit(root, nav, {
    frame: {
      formulaHint: `Real prompts, tokenized by ${X.model}’s tokenizer; the matching is computed in the page.`,
      eyebrow: 'Serving · Memory',
      title: 'Prefix Caching',
      subtitle: 'reusing the KV cache of a prompt seen before',
      specs: [
        { label: 'tokenizer', value: X.model, real: 'chat template', realLabel: '' },
        { label: 'block', value: `${B} tokens`, real: 'as in vLLM', realLabel: '' },
        { label: 'KV per token', value: `${nf(X.sizes.kvBytes / 1024)} KiB`, real: `${X.sizes.layers} layers · ${X.sizes.kvHeads} KV heads · bf16`, realLabel: '' },
      ],
    },
    size: [1040, 430],
    aria: 'Prefix caching on real Qwen3-1.7B prompts: six requests sharing a system prompt and tool schemas, the KV cache kept in hashed blocks of 16 tokens, a timestamp that breaks the match when it comes first, an agent run whose calls extend one prompt, and the prefill and memory it saves.',
    phases: PHASES, learn: 'prefix', tokens: words(['shared', 'question']), compare: COMPARE, compareLabel: 'Related', caps: CAPS,
    hints: {
      shared: 'Grey is read from the cache; colour is computed.',
      blocks: 'Each cell is a block of 16 tokens and the first characters of its key.',
      order: 'The chips are the tokens where the two requests part.',
      agent: 'The real calls of the Context engineering run.',
      save: 'Arithmetic on Qwen3-1.7B’s sizes, not a measurement.',
    },
    still: ['agent', 10],
    scenes,
  })
}

function scenes({ stage, ctx, mk, k }: Env) {
  const { caption, title } = k
  const pad = 36, top = 50
  const hue = (i: number): RGB => C.tok[i % 7]
  /** A request as a strip: the cached part grey, the computed part in its hue, faint lines at block edges. */
  function strip(r: Req, hit: number, x: number, y: number, h: number, scale: number, col: RGB, a: number, grow = 1) {
    const n = Math.round(r.ids.length * grow), wHit = Math.min(hit, n) * scale, w = n * scale
    if (a <= 0 || n <= 0) return x
    ctx.fillStyle = rgba(C.mute, 0.28 * a); ctx.fillRect(x, y, wHit, h)
    if (n > hit) { ctx.fillStyle = rgba(col, 0.42 * a); ctx.fillRect(x + wHit, y, w - wHit, h); ctx.strokeStyle = rgba(col, 0.9 * a); ctx.lineWidth = 1; ctx.strokeRect(x + wHit + 0.5, y + 0.5, w - wHit - 1, h - 1) }
    if (B * scale >= 5) {
      ctx.strokeStyle = rgba(C.bg, 0.7 * a); ctx.lineWidth = 1
      for (let b = B; b < n; b += B) { const xx = Math.round(x + b * scale) + 0.5; ctx.beginPath(); ctx.moveTo(xx, y + 1); ctx.lineTo(xx, y + h - 1); ctx.stroke() }
    }
    return x + w
  }
  function legend(x: number, y: number, a: number) {
    ctx.font = F.small; ctx.textAlign = 'left'; ctx.textBaseline = 'middle'
    ctx.fillStyle = rgba(C.mute, 0.28 * a); ctx.fillRect(x, y - 5, 18, 10)
    ctx.fillStyle = rgba(C.mute, a); ctx.fillText(t('read from the cache'), x + 24, y)
    const x2 = x + 34 + ctx.measureText(t('read from the cache')).width
    ctx.fillStyle = rgba(hue(1), 0.42 * a); ctx.fillRect(x2, y - 5, 18, 10)
    ctx.fillStyle = rgba(C.mute, a); ctx.fillText(t('computed'), x2 + 24, y)
  }
  function label(s: string, x: number, y: number, a: number, col: RGB = C.ink2) {
    ctx.font = F.mono(11.5, 500); ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; ctx.fillStyle = rgba(col, a); ctx.fillText(t(s), x, y)
  }
  /** The tokens around where request r parts from the one before it: a few shared ones dimmed, then the first that differ. */
  function parting(r: Req, at: number, x: number, y: number, a: number, col: number, before = 4, after = 5) {
    let xx = x
    for (let i = Math.max(0, at - before); i < Math.min(r.ids.length, at + after); i++) {
      const s = X.pieces[r.ids[i]] ?? ''
      xx += drawChip(xx, y, { text: s, c: i < at ? 6 : col }, i < at ? a * 0.45 : a, 22, i === at, F.mono(10.5)) + 4
      if (xx > stage.W - pad - 60) break
    }
    return xx
  }

  /* ---------- 1: six requests ---------- */
  function sceneShared(p: number) {
    const x0 = pad + 70, wMax = stage.W - x0 - pad - 120, scale = wMax / Math.max(...SH.map((r) => r.ids.length)), y0 = top + 16, rh = 22, gap = 12
    SH.forEach((r, i) => {
      const a = eout(clamp((p - i * 0.07) / 0.12)), y = y0 + i * (rh + gap)
      label(r.label, x0 - 12, y + rh / 2, a)
      const end = strip(r, SH_HIT[i], x0, y, rh, scale, hue(i), a)
      caption(tf('{} computed', nf(r.ids.length - SH_HIT[i])), end + 10, y + rh / 2 + 4, a, i ? C.ink2 : C.ink, 'left')
    })
    const yl = y0 + SH.length * (rh + gap) + 6
    legend(x0, yl, 1)
    const a2 = eout(clamp((p - 0.5) / 0.12)), y2 = yl + 40
    title(tf('where user 2 parts from user 1 · token {}', PREFIX + 1), x0, y2, a2)
    parting(SH[1], PREFIX, x0, y2 + 22, a2, 1)
    mk.formula = { segs: [['prompt', C.ink], ['  =  ', C.mute], ['system prompt + tool schemas', C.ink2], ['  +  ', C.mute], ['question', C.ink]], note: tf('The first {} tokens are the same in all six; a cache hit skips their prefill.', nf(PREFIX)) }
  }

  /* ---------- 2: blocks and keys ---------- */
  function sceneBlocks(p: number) {
    const x0 = pad + 80, nb = Math.ceil(Math.max(SH[0].ids.length, SH[1].ids.length) / B), cw = (stage.W - x0 - pad) / nb, rh = 34, y0 = top + 30
    title(tf('block 1 · tokens 1–{}', B), x0, y0 - 14, 1)
    let xx = x0
    for (let i = 0; i < B; i++) xx += drawChip(xx, y0 + 6, { text: X.pieces[SH[0].ids[i]] ?? '', c: 0 }, 1, 20, false, F.mono(10.5)) + 3
    const keys = [blockKeys(SH[0].ids), blockKeys(SH[1].ids)]
    ;[0, 1].forEach((ri) => {
      const r = SH[ri], y = y0 + 44 + ri * (rh + 26), a = ri === 0 ? 1 : eout(clamp((p - 0.15) / 0.12))
      label(r.label, x0 - 12, y + rh / 2, a)
      for (let b = 0; b < Math.ceil(r.ids.length / B); b++) {
        const full = (b + 1) * B <= r.ids.length, key = keys[ri][b], found = ri === 1 && full && keys[0].includes(key)
        const ab = a * eout(clamp((p - (ri === 0 ? 0.05 : 0.2) - b * 0.012) / 0.08)), x = x0 + b * cw
        if (ab <= 0) continue
        rr(x + 1, y, cw - 3, rh, 3)
        if (!full) { ctx.setLineDash([3, 3]); ctx.strokeStyle = rgba(C.mute, ab); ctx.lineWidth = 1; ctx.stroke(); ctx.setLineDash([]) }
        else if (ri === 0 || found) { ctx.fillStyle = rgba(ri === 0 ? hue(0) : C.mute, (ri === 0 ? 0.3 : 0.28) * ab); ctx.fill() }
        else { ctx.fillStyle = rgba(hue(1), 0.42 * ab); ctx.fill(); ctx.strokeStyle = rgba(hue(1), 0.9 * ab); ctx.lineWidth = 1; ctx.stroke() }
        if (full && cw >= 40) { ctx.font = F.mono(10.5); ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillStyle = rgba(found || ri === 0 ? C.ink2 : C.ink, ab); raw(() => ctx.fillText(hex(key), x + cw / 2 - 1, y + rh / 2)) }
      }
    })
    const a3 = eout(clamp((p - 0.5) / 0.12)), y3 = y0 + 44 + 2 * (rh + 26) + 10
    legend(x0, y3, a3)
    caption(t('dashed: a block that is not full yet is not kept'), x0, y3 + 26, a3, C.mute, 'left')
    mk.formula = { segs: [['key(block k)', C.ink], ['  =  ', C.mute], ['hash(key(block k−1), its 16 token ids)', C.ink2]], note: tf('SGLang matches token by token in a radix tree instead, and would reuse {} tokens here, not {}.', nf(PREFIX), nf(SH_HIT[1])) }
  }

  /* ---------- 3: where the timestamp goes ---------- */
  function sceneOrder(p: number) {
    const x0 = pad + 90, w = stage.W - x0 - pad - 130, scale = w / Math.max(...TOP.map((r) => r.ids.length)), rh = 20
    const group = (set: Req[], hit: number, name: string, y: number, a: number, col: number) => {
      if (a <= 0) return
      title(name, x0, y, a)
      set.forEach((r, i) => {
        const yy = y + 12 + i * (rh + 8), h = i ? hit : 0
        label(r.label, x0 - 12, yy + rh / 2, a)
        const end = strip(r, h, x0, yy, rh, scale, hue(col + i), a)
        caption(tf('{} found', nf(h)), end + 10, yy + rh / 2 + 4, a, i ? C.ink : C.mute, 'left')
      })
      parting(set[1], lcp(set[0].ids, set[1].ids), x0, y + 12 + 2 * (rh + 8) + 16, a, col + 1, 3, 9)
    }
    group(TOP, TOP_HIT, 'timestamp at the top of the system prompt', top + 14, 1, 2)
    group(END, END_HIT, 'timestamp after the question', top + 160, eout(clamp((p - 0.35) / 0.12)), 4)
    mk.formula = { segs: [['found', C.ink], ['  =  ', C.mute], ['the whole blocks before the first token that differs', C.ink2]], note: 'One changed token makes every key after it new; put what changes per request last.' }
  }

  /* ---------- 4: an agent's calls ---------- */
  function sceneAgent(p: number) {
    const x0 = pad + 150, w = stage.W - x0 - pad - 130, scale = w / Math.max(...AG.map((r) => r.ids.length)), rh = 22, gap = 14, y0 = top + 20
    AG.forEach((r, i) => {
      const a = eout(clamp((p - i * 0.1) / 0.12)), y = y0 + i * (rh + gap)
      label(r.label, x0 - 12, y + rh / 2, a)
      const end = strip(r, AG_HIT[i], x0, y, rh, scale, hue(i + 1), a, eout(clamp((p - i * 0.1) / 0.2)))
      caption(tf('{} of {} computed', nf(r.ids.length - AG_HIT[i]), nf(r.ids.length)), end + 10, y + rh / 2 + 4, a, C.ink, 'left')
    })
    legend(x0, y0 + AG.length * (rh + gap) + 8, 1)
    const a2 = eout(clamp((p - 0.6) / 0.12)), y2 = y0 + AG.length * (rh + gap) + 46
    title(tf('where the cleared context parts from call 2 · token {}', nf(lcp(AG[1].ids, AG[3].ids) + 1)), x0, y2, a2)
    parting(AG[3], lcp(AG[1].ids, AG[3].ids), x0, y2 + 22, a2, 4, 3, 8)
    mk.formula = { segs: [['computed', C.ink], ['  =  ', C.mute], ['the call’s tokens', C.ink2], ['  −  ', C.mute], ['whole blocks shared with an earlier call', C.ink2]], note: tf('The run itself kept the last prompt’s cache, cut back to the last shared message, and fed {}, {} and {} tokens for the three follow-ups; a block cache comes out close.', X.fed[0], X.fed[1], X.fed[2]) }
  }

  /* ---------- 5: what it saves ---------- */
  function sceneSave(p: number) {
    const x0 = pad + 190, w = stage.W - x0 - pad - 150, y0 = top + 22
    const rows: [string, number, number, string, string, string][] = [
      ['prefill tokens', SH_TOTAL, SH_COMP, '', 'no cache', 'prefix cache'],
      ['prefill compute', tflop(SH_TOTAL), tflop(SH_COMP), 'TFLOP', 'no cache', 'prefix cache'],
      ['KV cache, all six at once', KV_OWN, KV_SHARED, 'MiB', 'a copy each', 'shared blocks'],
    ]
    rows.forEach(([name, a0, a1, unit, l0, l1], i) => {
      const y = y0 + i * 96, a = eout(clamp((p - i * 0.15) / 0.12))
      if (a <= 0) return
      title(name, pad, y + 4, a)
      const fmt = (v: number) => (unit ? `${v.toFixed(unit === 'MiB' ? 0 : 1)} ${unit}` : nf(v))
      ;([[l0, a0, C.mute], [l1, a1, hue(1)]] as [string, number, RGB][]).forEach(([lab, v, col], j) => {
        const yy = y + 18 + j * 30, bw = (v / a0) * w * eout(clamp((p - i * 0.15 - 0.05) / 0.2))
        label(lab, x0 - 12, yy + 10, a)
        ctx.fillStyle = rgba(col, (j ? 0.5 : 0.3) * a); ctx.fillRect(x0, yy, bw, 20)
        caption(fmt(v), x0 + bw + 10, yy + 14, a, j ? C.ink : C.ink2, 'left')
      })
    })
    mk.formula = { segs: [['prefill', C.ink], ['  ≈  ', C.mute], [`2 × ${(X.sizes.params / 1e9).toFixed(2)}B weights × tokens`, C.ink2], ['   KV', C.ink], ['  =  ', C.mute], [`${nf(X.sizes.kvBytes / 1024)} KiB × tokens`, C.ink2]], note: 'Weights leave out the embedding table (prefill needs the output layer only for the last token) and attention’s own cost, which grows with length.' }
  }

  return { shared: sceneShared, blocks: sceneBlocks, order: sceneOrder, agent: sceneAgent, save: sceneSave }
}
