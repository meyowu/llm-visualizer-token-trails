import { F, ctx, rr } from '../../core/draw'
import { raw, t, tf } from '../../core/i18n'
import { C, rgba, type RGB } from '../../core/theme'
import { clamp, eout } from '../../core/util'
import { context as X, type Follow, type Part } from '../../lib/context/data'
import { mountExhibit, words, type Env } from '../kit'
import type { Nav } from '../registry'
import { runs, whoBar, wrap } from './common'

/*
 * Context engineering: what fills an agent's context, and two ways to make room in it, clearing old tool results
 * and compaction. Every call, tool result, summary and token count is a real Qwen3-1.7B run
 * (scripts/context-export.ts) over the headers of this site's own export scripts.
 */

const PHASES = [
  { id: 'fill', name: 'What fills the context', short: 'Fill', dur: 10 },
  { id: 'read', name: 'Six files in one reply', short: 'Read', dur: 10 },
  { id: 'clear', name: 'Clearing old tool results', short: 'Clear', dur: 11 },
  { id: 'compact', name: 'Compaction: a summary', short: 'Compact', dur: 11 },
  { id: 'cost', name: 'Three contexts, one question', short: 'Cost', dur: 10 },
]

const nf = (n: number) => Math.round(n).toLocaleString('en-US')
const sum = (ps: { tokens: number }[]) => ps.reduce((a, p) => a + p.tokens, 0)
const base = (p: string) => p.replace(/^scripts\//, '')
const CALL = X.calls[X.calls.length - 1]
const CTX = sum(CALL.parts), TOOLTOK = sum(CALL.parts.filter((p) => p.kind === 'tool'))
const toolShare = Math.round((TOOLTOK / CTX) * 100)
/** Files whose whole header names the model the question asks about. */
const truth = X.files.filter((f) => f.mentions).map((f) => base(f.path))
/** Each tool result's tokens as fed in the context (the header plus the template around it). */
const TOOLPARTS = CALL.parts.filter((p) => p.kind === 'tool').map((p) => p.tokens)
const named = X.files.map((f) => base(f.path)).filter((f) => X.answer.includes(f))
const wrongNamed = named.filter((f) => !truth.includes(f))
/** The summary repeats the wrong conclusion when the answer named a file wrongly and the summary claims all of them. */
const KEPT_WRONG = wrongNamed.length > 0 && /\ball (of them|six)\b/i.test(X.summary.text)
/** The follow-up's answer is right when it gives the embedding model's 6 layers and its name (the RAG header: a 6-layer BERT, all-MiniLM-L6-v2). */
const right = (f: Follow) => /\b6\b|\bsix\b/i.test(f.answer) && /MiniLM/i.test(f.answer)
/** Right, wrong, or no answer at all: a reply that only says it will look something up, with no tool call. */
const verdict = (f: Follow) => right(f) ? '✓ ' + t('right') : !f.reads.length && /^(I will|I'll|Let me)\b/.test(f.answer) ? '× ' + t('no answer: it stopped') : '× ' + t('wrong')
const FOL: [string, string, Follow][] = [['full context', 'everything kept', X.full], ['cleared', 'old tool results cleared', X.cleared], ['compacted', 'a summary only', X.compact]]
const total = (f: Follow) => sum(f.parts)
/** The full context's follow-up found its prefix in the KV cache (a --follow-only rerun starts cold). */
const CACHED = X.full.fed < total(X.full) / 2

const COMPARE: Record<string, [string, string]> = {
  fill: ['a context that grows every step', 'agents/react?phase=context'],
  read: ['tool calls and their results', 'agents/tool-calling?phase=run'],
  clear: ['tool schemas on every call', 'agents/mcp?phase=cost'],
  compact: ['sessions that start from a file', 'agents/harness?phase=file'],
  cost: ['workers with contexts of their own', 'agents/multi-agent?phase=worker'],
}

const CAPS: Record<string, [string, string]> = {
  fill: [`The context includes the system prompt, tool definitions, the question, earlier replies and tool results. After the agent reads the headers of six export scripts, those results take up ${toolShare}% of the next call’s context.`, `${nf(CTX)} tokens · ${nf(TOOLTOK)} of them tool results`],
  read: [`The model asked for all six files in its first reply and answered from them in its second. ${wrongNamed.length ? `It named ${wrongNamed.join(', ')} too, whose header never mentions Qwen3-1.7B: a wrong conclusion that now sits in the context like any other text.` : 'Its answer matched the headers.'}`, `${X.steps.length} reads · ${named.length} named`],
  clear: [`Clearing swaps every tool result but the last for a short marker, and the context drops from ${nf(total(X.full))} to ${nf(total(X.cleared))} tokens. Asked about rag-export.ts, whose header was cleared, the model ${X.cleared.reads.length ? 'read it again before answering.' : 'did not read it again, though read_file was still offered: it said the header does not give the answer, which is false.'}`, `${nf(total(X.full))} → ${nf(total(X.cleared))} tokens · ${X.cleared.reads.length} reads again`],
  compact: [`Compaction has the model summarize the run and starts a new context from the summary: ${nf(total(X.compact))} tokens instead of ${nf(total(X.full))}. ${KEPT_WRONG ? 'The summary kept the wrong claim that all six files run Qwen3-1.7B and dropped what rag-export.ts said; ' : 'The summary dropped what rag-export.ts said; '}${X.compact.reads.length ? 'asked the follow-up, the model read the file again.' : 'asked the follow-up, the model said it would check the file and stopped without calling read_file.'}`, `${nf(X.summary.output)}-token summary · ${nf(total(X.compact))} tokens in all`],
  cost: [CACHED ? `Only the full context gave the right answer, and it fed the fewest tokens: everything up to its last reply was already in the KV cache, so the call fed that reply and the follow-up, ${nf(X.full.fed)} tokens. Clearing changed text early in the context, so ${nf(X.cleared.fed)} tokens were fed again.` : `Only the full context gave the right answer. Clearing and compaction made the context shorter: ${nf(total(X.cleared))} and ${nf(total(X.compact))} tokens instead of ${nf(total(X.full))}.`, `tokens fed: ${nf(X.full.fed)} · ${nf(X.cleared.fed)} · ${nf(X.compact.fed)}`],
}

export function mountContext(root: HTMLElement, nav: Nav): () => void {
  return mountExhibit(root, nav, {
    frame: {
      legend: ['who'],
      legendPalette: false,
      formulaHint: `In this session, ${X.model} read the headers of the scripts that export data for this site.`,
      eyebrow: 'Agents · Context',
      title: 'Context Engineering',
      subtitle: 'what fills a context, and how to make room',
      specs: [
        { label: 'model', value: X.model, real: 'thinking off', realLabel: '' },
        { label: 'files read', value: String(X.steps.length) },
        { label: 'context', value: `${nf(CTX)} tokens` },
      ],
    },
    size: [1040, 420],
    aria: 'Context engineering with Qwen3-1.7B: inspecting context composition, reading six file headers in one turn, comparing full context against cleared tool results and a compacted summary, and counting the tokens each uses.',
    phases: PHASES, learn: 'context', tokens: words(['system', 'tools', 'question', 'results']), compare: COMPARE, compareLabel: 'Related', caps: CAPS,
    still: ['clear', 9],
    scenes,
  })
}

function scenes({ stage, mk, k }: Env) {
  const { title, caption } = k
  const pad = 36, top = 50, rowH = 17, f105 = F.mono(10.5)
  const KIND: Record<Part['kind'], string> = { system: 'system prompt', tools: 'tool schemas', user: 'question', assistant: 'model', tool: 'tool result' }
  /** A context as a bar of its parts, scaled so that `scale` px is one token. */
  function bar(parts: Part[], x: number, y: number, h: number, scale: number, a: number, reveal = 1, labels?: (string | null)[]) {
    if (a <= 0) return x
    let cx = x, i = 0
    const n = parts.length
    for (const pt of parts) {
      const ai = a * eout(clamp((reveal * n - i) / 1)), w = Math.max(1.5, pt.tokens * scale)
      if (ai <= 0) break
      const col: RGB = pt.kind === 'assistant' ? C.ink : pt.kind === 'tool' ? C.ink2 : C.mute
      rr(cx, y, w - 1, h, 2)
      ctx.fillStyle = rgba(col, (pt.kind === 'tool' ? 0.16 : pt.kind === 'assistant' ? 0.75 : 0.35) * ai); ctx.fill()
      if (pt.kind === 'tool') { ctx.strokeStyle = rgba(C.ink, 0.55 * ai); ctx.lineWidth = 1; ctx.stroke() }
      // a label that does not fit is shortened (react-export.ts → react), else left out: never cut mid-word
      ctx.font = F.mono(10.5)
      const fits = (s: string) => ctx.measureText(s).width + 10 <= w - 1
      const full = labels?.[i], lab = full && (fits(full) ? full : fits(full.replace(/-export\.ts$/, '')) ? full.replace(/-export\.ts$/, '') : null)
      if (lab) {
        ctx.save(); ctx.beginPath(); ctx.rect(cx, y, w - 1, h); ctx.clip()
        runs([[lab, pt.kind === 'assistant' ? C.bg : C.ink]], cx + 5, y + h / 2, ai, F.mono(10.5))
        ctx.restore()
      }
      cx += w; i++
    }
    return cx
  }
  function legend(x: number, y: number, a: number) {
    if (a <= 0) return
    ;(['system', 'tools', 'user', 'assistant', 'tool'] as Part['kind'][]).forEach((kd) => {
      const col: RGB = kd === 'assistant' ? C.ink : kd === 'tool' ? C.ink2 : C.mute
      rr(x, y - 5, 10, 10, 2); ctx.fillStyle = rgba(col, (kd === 'tool' ? 0.16 : kd === 'assistant' ? 0.75 : 0.35) * a); ctx.fill()
      if (kd === 'tool') { ctx.strokeStyle = rgba(C.ink, 0.55 * a); ctx.lineWidth = 1; ctx.stroke() }
      ctx.font = F.small; ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillStyle = rgba(C.mute, a); ctx.fillText(t(KIND[kd]), x + 15, y)
      x += 15 + ctx.measureText(t(KIND[kd])).width + 20
    })
  }
  /** Labels for a context's tool parts: the file each one holds, in order. */
  const fileLabels = (parts: Part[]) => { let j = 0; return parts.map((p) => (p.kind === 'tool' ? base(X.steps[j++]?.arg ?? '') : null)) }
  function text(s: string, x: number, y: number, w: number, a: number, col: RGB = C.ink2, max = 6, font = f105) {
    const y0 = y
    const all = raw(() => wrap(s, w - 16, font)), ls = all.slice(0, max)
    if (all.length > max) ls[max - 1] += ' …'
    for (const l of ls) { raw(() => runs([[l, col]], x + 12, y + rowH / 2, a, font)); y += rowH }
    return [y0, y] as const
  }

  /* ---------- 1: what fills the context ---------- */
  function sceneFill(p: number) {
    const x0 = pad, w = stage.W - 2 * pad, scale = w / CTX, y0 = top + 40
    title(tf('the context at call {} · {} tokens', X.calls.length, nf(CTX)), x0, y0 - 16, 1)
    bar(CALL.parts, x0, y0, 34, scale, 1, eout(clamp(p / 0.5)), fileLabels(CALL.parts))
    legend(x0, y0 + 52, eout(clamp((p - 0.3) / 0.12)))
    // the parts as a table
    const a2 = eout(clamp((p - 0.45) / 0.12)), y1 = y0 + 96, bs = 360 / TOOLTOK
    const rows: [string, number][] = [['system prompt', CALL.parts.find((q) => q.kind === 'system')?.tokens ?? 0], ['tool schemas', CALL.parts.find((q) => q.kind === 'tools')?.tokens ?? 0], ['question', sum(CALL.parts.filter((q) => q.kind === 'user'))], ['model', sum(CALL.parts.filter((q) => q.kind === 'assistant'))], ['tool results', TOOLTOK]]
    rows.forEach(([name, n], i) => {
      const y = y1 + i * 26, ai = a2 * eout(clamp((p - 0.45 - i * 0.04) / 0.1))
      runs([[t(name), name === 'tool results' ? C.ink : C.ink2]], x0, y, ai, F.mono(11, name === 'tool results' ? 600 : 400))
      runs([[nf(n), C.ink]], x0 + 150, y, ai, F.mono(11, 600))
      ctx.fillStyle = rgba(name === 'tool results' ? C.ink : C.mute, 0.5 * ai); ctx.fillRect(x0 + 210, y - 4, n * bs, 8)
    })
    const a3 = eout(clamp((p - 0.65) / 0.12)), x2 = x0 + 620
    title('tool results', x2, y1 - 14, a3)
    X.files.forEach((f, i) => {
      const y = y1 + 6 + i * 22
      runs([['read_file', C.ink], [`(${f.path})`, C.ink2]], x2, y, a3, f105)
      runs([[nf(TOOLPARTS[i] ?? f.tokens), C.ink]], x2 + 330, y, a3, F.mono(10.5, 600))
    })
    mk.formula = { segs: [['context', C.ink], ['  =  ', C.mute], ['system prompt + tool schemas + question + model turns + tool results', C.ink2]], note: 'The model attends to all of it at every call; nothing carries over between calls except this text.' }
  }

  /* ---------- 2: the read and the answer ---------- */
  function sceneRead(p: number) {
    const x0 = pad, w0 = 470, y0 = top + 36
    title(tf('reply 1 · {} tool calls', X.steps.length), x0, y0 - 14, 1)
    let y = y0
    X.steps.forEach((st, i) => {
      const a = eout(clamp((p - i * 0.05) / 0.08))
      runs([[st.name, C.ink], [`(${st.arg})`, C.ink2]], x0 + 12, y + rowH / 2, a, f105)
      runs([[tf('→ {} tokens', nf(TOOLPARTS[i] ?? st.tokens)), C.mute]], x0 + 330, y + rowH / 2, a, F.small)
      y += rowH + 8
    })
    whoBar('model', x0, y0 + 3, y - 11, 1)
    const a1 = eout(clamp((p - 0.35) / 0.12))
    title('the start of a header, as the tool returned it', x0, y + 18, a1)
    const rag = X.steps.find((s) => s.arg.includes('rag')) ?? X.steps[0]
    const [ya, yb] = text(rag.result.replace(/^\/\*\n?/, '').replace(/\n \* ?/g, ' ').replace(/^ \* ?/, ''), x0, y + 32, w0, a1, C.ink2, 5)
    whoBar('tool', x0, ya + 3, yb - 3, a1)
    const x1 = x0 + w0 + 50, w1 = stage.W - pad - x1, a2 = eout(clamp((p - 0.55) / 0.12))
    title('reply 2 · the answer', x1, y0 - 14, a2)
    const [y2a, y2b] = text(X.answer, x1, y0, w1, a2, C.ink, 6)
    whoBar('model', x1, y2a + 3, y2b - 3, a2)
    const a3 = eout(clamp((p - 0.7) / 0.12))
    title('what the headers say', x1, y2b + 30, a3)
    X.files.forEach((f, i) => {
      const b = base(f.path), has = truth.includes(b), said = named.includes(b), yy = y2b + 46 + i * 22
      runs([[b, C.ink2]], x1 + 12, yy, a3, f105)
      runs([[has ? t('names Qwen3-1.7B') : t('does not name it'), has ? C.ink : C.mute]], x1 + 190, yy, a3, F.small)
      runs([[has === said ? '✓' : '×', has === said ? C.ink : C.neg]], x1 + w1 - 20, yy, a3, F.mono(11, 600))
    })
    mk.formula = { segs: [['reply 1', C.ink], [`  ${X.steps.length} × read_file  `, C.ink2], ['→', C.mute], ['  reply 2', C.ink], ['  the answer', C.ink2]], note: 'The ✓ and × are this page’s reading of the headers, not part of the run.' }
  }

  /* ---------- 3: clearing ---------- */
  function sceneClear(p: number) {
    const x0 = pad + 120, w = stage.W - pad - x0 - 120, max = Math.max(total(X.full), total(X.cleared)), scale = w / max, y0 = top + 54
    title('the follow-up', pad, y0 - 34, 1)
    raw(() => runs([[X.follow, C.ink2]], pad, y0 - 16, 1, f105))
    const row = (f: Follow, name: string, y: number, a: number, rv: number) => {
      if (a <= 0) return
      ctx.font = F.mono(11.5, 600); ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; ctx.fillStyle = rgba(C.ink, a); ctx.fillText(t(name), x0 - 14, y + 15)
      const end = bar(f.parts, x0, y, 30, scale, a, rv, fileLabels(f.parts))
      caption(tf('{} tokens', nf(total(f))), end + 10, y + 15, a, C.ink, 'left')
    }
    row(X.full, 'full context', y0, 1, 1)
    row(X.cleared, 'cleared', y0 + 50, eout(clamp((p - 0.1) / 0.12)), eout(clamp((p - 0.1) / 0.3)))
    legend(x0, y0 + 104, 1)
    const y1 = y0 + 140, cw = (stage.W - 2 * pad - 40) / 2
    ;([[X.full, 'answer from the full context', 0.4], [X.cleared, 'answer after clearing', 0.55]] as [Follow, string, number][]).forEach(([f, name, at], i) => {
      const x = pad + i * (cw + 40), a = eout(clamp((p - at) / 0.12))
      title(name, x, y1, a)
      let yy = y1 + 14
      if (f.reads.length) { runs([[tf('read again: {}', f.reads.map(base).join(', ')), C.mute]], x + 12, yy + rowH / 2, a, F.small); yy += rowH + 4 }
      const [ya, yb] = text(f.answer, x, yy, cw, a, right(f) ? C.ink : C.neg, 5)
      whoBar('model', x, ya + 3, yb - 3, a)
      runs([[verdict(f), right(f) ? C.ink : C.neg]], x + 12, yb + 12, a, F.mono(11, 600))
    })
    mk.formula = { segs: [['cleared', C.ink], ['  =  ', C.mute], ['every tool result but the last replaced by', C.ink2], ['  [cleared: an old tool result]', C.ink]], note: 'The model’s own turns stay, so it still sees that it read each file, not what the file said.' }
  }

  /* ---------- 4: compaction ---------- */
  function sceneCompact(p: number) {
    const x0 = pad, w0 = 500, y0 = top + 36
    title('the model’s summary of the run', x0, y0 - 14, 1)
    const [ya, yb] = text(X.summary.text, x0, y0, w0, 1, C.ink, 8)
    whoBar('model', x0, ya + 3, yb - 3, 1)
    caption(tf('{} tokens, written when asked to compact', nf(X.summary.output)), x0 + 12, yb + 12, 1, C.mute, 'left')
    const x1 = x0 + w0 + 50, w1 = stage.W - pad - x1, a1 = eout(clamp((p - 0.25) / 0.12))
    title('the new context', x1, y0 - 14, a1)
    const scale = w1 / total(X.full)
    bar(X.full.parts, x1, y0, 22, scale, a1 * 0.5)
    caption(tf('before · {} tokens', nf(total(X.full))), x1, y0 + 34, a1, C.mute, 'left')
    bar(X.compact.parts, x1, y0 + 50, 22, scale, a1)
    caption(tf('after · {} tokens', nf(total(X.compact))), x1, y0 + 84, a1, C.ink, 'left')
    const a2 = eout(clamp((p - 0.5) / 0.12)), y2 = y0 + 130
    title('the follow-up, from the summary', x1, y2 - 14, a2)
    let yy = y2
    if (X.compact.reads.length) { runs([[tf('read again: {}', X.compact.reads.map(base).join(', ')), C.mute]], x1 + 12, yy + rowH / 2, a2, F.small); yy += rowH + 4 }
    const [y3a, y3b] = text(X.compact.answer, x1, yy, w1, a2, right(X.compact) ? C.ink : C.neg, 6)
    whoBar('model', x1, y3a + 3, y3b - 3, a2)
    runs([[verdict(X.compact), right(X.compact) ? C.ink : C.neg]], x1 + 12, y3b + 12, a2, F.mono(11, 600))
    mk.formula = { segs: [['compacted', C.ink], ['  =  ', C.mute], ['system prompt + tool schemas + summary + an acknowledgement + the follow-up', C.ink2]], note: 'What the summary leaves out is gone unless the agent reads it again.' }
  }

  /* ---------- 5: three contexts ---------- */
  function sceneCost(p: number) {
    const y0 = top + 50, cols = [pad, pad + 190, pad + 360, pad + 530, pad + 720]
    const heads = ['context', 'tokens at the follow-up', 'files read again', 'tokens fed', 'answer']
    heads.forEach((h, i) => runs([[t(h), C.mute]], cols[i], y0, 1, F.small))
    ctx.strokeStyle = rgba(C.faint, 1); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(pad, y0 + 14.5); ctx.lineTo(stage.W - pad, y0 + 14.5); ctx.stroke()
    FOL.forEach(([name, sub, f], i) => {
      const y = y0 + 44 + i * 64, a = eout(clamp((p - i * 0.15) / 0.12))
      runs([[t(name), C.ink]], cols[0], y, a, F.mono(12, 600))
      runs([[t(sub), C.mute]], cols[0], y + 18, a, F.small)
      runs([[nf(total(f)), C.ink]], cols[1], y, a, F.mono(12, 600))
      runs([[String(f.reads.length), C.ink]], cols[2], y, a, F.mono(12, 600))
      runs([[nf(f.fed), C.ink]], cols[3], y, a, F.mono(12, 600))
      runs([[verdict(f), right(f) ? C.ink : C.neg]], cols[4], y, a, F.mono(12, 600))
    })
    mk.formula = { segs: [['tokens fed', C.ink], ['  =  ', C.mute], ['every token fed to the model while answering the follow-up, re-reads included', C.ink2]], note: 'A cache keeps a prefix that did not change; clearing and compaction change the prefix, so the next call reads it anew.' }
  }

  return { fill: sceneFill, read: sceneRead, clear: sceneClear, compact: sceneCompact, cost: sceneCost }
}
