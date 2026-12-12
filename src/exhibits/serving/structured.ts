import { F, drawChip, rr } from '../../core/draw'
import { raw, t, tf } from '../../core/i18n'
import { C, rgba, type RGB } from '../../core/theme'
import { clamp, eout } from '../../core/util'
import { ENUM, SEGS, START, done, feed, type St } from '../../lib/json/schema'
import { json as X, type Run, type Step } from '../../lib/json/data'
import { mountExhibit, words, type Env } from '../kit'
import type { Nav } from '../registry'
import { runs, wrap } from '../agents/common'

/*
 * Structured output by constrained decoding: a JSON schema becomes a character-level automaton, and at every step each
 * token of the vocabulary is checked against it; tokens that would break the format are masked out before the pick.
 * Real runs of GPT-2 small and Qwen3-1.7B, each without and with the mask (scripts/json-export.ts); which of a step's
 * top tokens the mask allows is recomputed here with the same automaton (src/lib/json/schema.ts).
 */

const PHASES = [
  { id: 'ask', name: 'Asking for JSON', short: 'Ask', dur: 10 },
  { id: 'grammar', name: 'The schema as an automaton', short: 'Grammar', dur: 11 },
  { id: 'mask', name: 'The mask at one step', short: 'Mask', dur: 10 },
  { id: 'steps', name: 'Every step of a run', short: 'Steps', dur: 10 },
  { id: 'truth', name: 'Valid is not true', short: 'Truth', dur: 9 },
]

const nf = (n: number) => Math.round(n).toLocaleString('en-US')
const pct = (p: number) => (p < 0.001 ? '<0.1%' : `${(p * 100).toFixed(p < 0.1 ? 1 : 0)}%`)
const G = X.gpt2, Q = X.qwen
/** The automaton's state before each step of a masked run. */
const states = (r: Run) => { const out: (St | null)[] = []; let st: St | null = START; for (const s of r.steps) { out.push(st); if (s.text !== '<end>') st = feed(st, s.text) } return out }
const G_ST = states(G.masked), Q_ST = states(Q.masked)
const allowedAt = (st: St | null, tok: string) => (tok === '<end>' ? done(st) : !!tok && !tok.startsWith('<') && feed(st, tok) !== null)
/** The GPT-2 step where the mask took the most (the lowest share of probability left on allowed tokens), among steps whose top token is visible text. */
const G_LOW = G.masked.steps.reduce((b, s, i, a) => (s.top[0].text.trim() && (b < 0 || s.mass < a[b].mass) ? i : b), -1)
/** Steps where the mask changed the pick: the model's top token was not allowed. */
const forced = (r: Run) => r.steps.filter((s) => s.text !== s.top[0].text).length
const changed = (s: Step) => s.text !== s.top[0].text
const parsedField = (r: Run, k: 'name' | 'layers' | 'attention') => (r.parsed && typeof r.parsed === 'object' ? (r.parsed as Record<string, unknown>)[k] : undefined)
const fenced = /^```/.test(Q.free.text)
const score = (r: Run) => (['name', 'layers', 'attention'] as const).filter((f) => parsedField(r, f) === X.truth[f]).length
const Q_FIRST = Q.masked.steps.findIndex(changed)

const COMPARE: Record<string, [string, string]> = {
  ask: ['a model trained to follow instructions', 'training/sft?phase=before'],
  grammar: ['a tool call’s format', 'agents/tool-calling?phase=schema'],
  mask: ['the mask at a function name', 'agents/tool-calling?phase=constrain'],
  steps: ['GPT-2’s sampling', 'anatomy/unembed?phase=sample'],
  truth: ['the draft model, checked', 'serving/speculative-decoding?phase=round'],
}

const CAPS: Record<string, [string, string]> = {
  ask: [`Asked in words, ${Q.model} writes the right object but wraps it in a code fence and adds an explanation, so a program that parses the reply fails. GPT-2 small, a base model given a start, goes on with JSON-like text using keys of its own and was still writing when stopped at ${G.free.steps.length} tokens.`, `JSON.parse: GPT-2 ${G.free.valid ? 'ok' : 'fails'} · ${Q.model} ${Q.free.valid ? 'ok' : 'fails'}`],
  grammar: [`Constrained decoding turns the schema into an automaton over characters: keys in order, a string, an integer, one of ${ENUM.length} values, a little whitespace between. At every point it knows which characters may come next, so it can say whether a token keeps the text a valid start.`, `${SEGS.filter((s) => s.k !== 'ws').length} parts · checked character by character`],
  mask: [`Here, at each step, every token in the vocabulary is checked, and the ones that would break the format get probability 0; the pick is the most likely token left. GPT-2 wanted “${G.masked.steps[G_LOW].top[0].text.trim()}”, but only ${G.masked.steps[G_LOW].allowed} of ${nf(X.vocab.gpt2)} tokens fit the schema.`, `${pct(G.masked.steps[G_LOW].mass)} of the probability was allowed`],
  steps: [`The bars show how much of each step’s probability the mask let through. It changed GPT-2’s pick at ${forced(G.masked)} of ${G.masked.steps.length} steps, and ${Q.model}’s only ${forced(Q.masked) === 1 && Q_FIRST === 0 && /^```/.test(Q.masked.steps[0].top[0].text) ? 'once, at the first step, where it wanted to open a code fence' : `${forced(Q.masked)} times`}.`, `picks changed: GPT-2 ${forced(G.masked)}/${G.masked.steps.length} · ${Q.model} ${forced(Q.masked)}/${Q.masked.steps.length}`],
  truth: [`Both masked runs parse and match the schema, but only ${Q.model}’s is right: GPT-2 filled the slots with whatever fit. The mask guarantees the shape of the answer, not its content.`, `right: GPT-2 ${score(G.masked)}/3 · ${Q.model} ${score(Q.masked)}/3`],
}

export function mountStructuredOutput(root: HTMLElement, nav: Nav): () => void {
  return mountExhibit(root, nav, {
    frame: {
      legend: ['mask-tok'],
      formulaHint: 'GPT-2 small and Qwen3-1.7B used greedy decoding in both runs. Only the mask changed.',
      eyebrow: 'Serving · Decoding',
      title: 'Structured Output',
      subtitle: 'constrained decoding with a JSON schema',
      specs: [
        { label: 'models', value: `GPT-2 small · ${Q.model}`, real: 'greedy', realLabel: '' },
        { label: 'tokens checked', value: `${nf(X.vocab.gpt2)} · ${nf(X.vocab.qwen)}` },
        { label: 'schema', value: 'name · layers · attention' },
      ],
    },
    size: [1040, 430],
    aria: 'Structured output on GPT-2 small and Qwen3-1.7B: prompting for JSON without constraints, compiling a schema into an automaton, masking the vocabulary at each step and seeing how valid JSON can still hold a wrong answer.',
    phases: PHASES, learn: 'structured', tokens: words(['schema', 'token']), compare: COMPARE, compareLabel: 'Related', caps: CAPS,
    hints: {
      ask: 'The replies are the models’ own text, unedited.',
      grammar: 'The cursor walks through Qwen3-1.7B’s masked reply.',
      mask: 'Struck tokens are the ones the schema does not allow here.',
      steps: 'One bar per generated token; an outlined bar is a step where the mask changed the pick.',
    },
    still: ['mask', 9],
    scenes,
  })
}

function scenes({ stage, ctx, mk, k }: Env) {
  const { caption, title } = k
  const pad = 36, top = 50, rowH = 17, f105 = F.mono(10.5)
  const hue = (i: number): RGB => C.tok[i % 7]
  /** Model text, line by line, wrapped; at most `max` lines, the last ending in … when cut. */
  function text(s: string, x: number, y: number, w: number, a: number, col: RGB, max: number) {
    ctx.font = f105
    const lines = s.split('\n').flatMap((l) => {
      if (!l) return ['']
      const ind = /^ */.exec(l)![0]
      return wrap(l.slice(ind.length), w - ctx.measureText(ind).width, f105).map((x, j) => (j ? x : ind + x))
    })
    const ls = lines.slice(0, max)
    if (lines.length > max) {
      while (ls.length > 1 && ls[ls.length - 1].trim().length < 3) ls.pop() // don't end on a bare dash or blank line
      ls[ls.length - 1] += ' …'
    }
    ls.forEach((l, i) => runs([[l, col]], x, y + i * rowH, a, f105))
    return y + ls.length * rowH
  }
  const verdict = (ok: boolean, label: string, x: number, y: number, a: number) => runs([[`${ok ? '✓' : '×'} ${t(label)}`, ok ? C.ink : C.neg]], x, y, a, F.mono(11, 600))

  /* ---------- 1: asking ---------- */
  function sceneAsk(p: number) {
    const cw = (stage.W - 2 * pad - 50) / 2
    ;([[Q.model, Q.prompt, Q.free, 0, 'a chat model, asked in words'], ['GPT-2 small', G.prompt, G.free, 0.2, 'a base model, given a start']] as [string, string, Run, number, string][]).forEach(([name, prompt, r, at, sub], i) => {
      const x = pad + i * (cw + 50), a = eout(clamp((p - at) / 0.12))
      if (a <= 0) return
      title(`${name} · ${t(sub)}`, x, top + 4, a)
      let y = text(prompt, x, top + 22, cw, a * 0.8, C.mute, 3) + 10
      const a2 = eout(clamp((p - at - 0.15) / 0.12))
      y = text(r.text, x, y, cw, a2, C.ink, 11) + 14
      if (r === G.free) { caption(tf('… stopped at {} tokens', r.steps.length), x, y - 4, a2, C.mute, 'left'); y += 22 }
      verdict(r.valid, r.valid ? 'JSON.parse succeeds' : 'JSON.parse fails', x, y, a2)
      if (r.valid) verdict(r.schema, r.schema ? 'matches the schema' : 'does not match the schema', x, y + 20, a2)
      else caption(t(r === Q.free && fenced ? 'the object is wrapped in a code fence and prose' : 'schema not checked: nothing parsed'), x + 2, y + 20, a2, C.mute, 'left')
    })
    mk.formula = { segs: [['reply', C.ink], ['  →  ', C.mute], ['JSON.parse', C.ink2], ['  →  ', C.mute], ['check the schema', C.ink2]], note: fenced ? 'The object inside the code fence is right; the fence and the prose around it are what break the parse.' : 'A program reading the reply needs the whole of it to parse.' }
  }

  /* ---------- 2: the automaton ---------- */
  function sceneGrammar(p: number) {
    const parts = SEGS.map((s, i) => ({ s, i })).filter(({ s }) => s.k !== 'ws')
    const label = (s: (typeof SEGS)[number]) => (s.k === 'lit' ? s.s : s.k === 'str' ? t('string') : s.k === 'int' ? t('integer') : ENUM.join('|'))
    ctx.font = F.mono(11.5, 500)
    const widths = parts.map(({ s }) => ctx.measureText(label(s)).width + 16), gap = 10
    const total = widths.reduce((a, b) => a + b, 0) + gap * (parts.length - 1), scale = Math.min(1, (stage.W - 2 * pad) / total)
    const out = Q.masked.text, n = Math.round(out.length * eout(clamp((p - 0.15) / 0.65))), st = feed(START, out.slice(0, n))
    const at = st ? st.i : SEGS.length
    let cur = at
    while (cur < SEGS.length && SEGS[cur].k === 'ws') cur++
    const inWs = at < SEGS.length && SEGS[at].k === 'ws' && !!st && st.n > 0
    title('the schema, as the automaton reads it', pad, top + 4, 1)
    let x = pad
    const y = top + 22
    parts.forEach(({ s, i }, j) => {
      const w = widths[j] * scale, on = i === cur, doneP = i < cur
      rr(x, y, w, 30, 5)
      ctx.fillStyle = rgba(on ? hue(1) : C.mute, on ? 0.45 : doneP ? 0.22 : 0.1); ctx.fill()
      ctx.strokeStyle = rgba(on ? hue(1) : C.mute, on ? 1 : 0.5); ctx.lineWidth = 1; ctx.stroke()
      ctx.font = F.mono(11.5 * Math.max(scale, 0.92), 500); ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillStyle = rgba(s.k === 'lit' ? C.ink : C.ink2, 1)
      if (s.k === 'lit' || s.k === 'enum') raw(() => ctx.fillText(label(s), x + w / 2, y + 15)); else ctx.fillText(label(s), x + w / 2, y + 15)
      x += w + gap * scale
    })
    caption(t('between parts: up to 4 spaces or newlines'), pad, y + 48, 1, C.mute, 'left')
    const y2 = y + 84
    title(tf('{}, with the mask', Q.model), pad, y2, 1)
    const shown = out.slice(0, n)
    const end = text(shown.length ? shown : ' ', pad, y2 + 20, 600, 1, C.ink, 8)
    if (n < out.length && Math.floor(p * 8) % 2 === 0) { ctx.fillStyle = rgba(hue(1), 1); ctx.fillRect(pad + Math.min(560, ctx.measureText(shown.split('\n').pop() ?? '').width) + 2, end - rowH - 7, 2, 14) }
    const xr = pad + 640
    title('next, allowed', xr, y2, 1)
    const nextSeg = SEGS[cur]
    const nextText = nextSeg ? (nextSeg.k === 'lit' ? nextSeg.s.slice(st?.i === cur ? st.n : 0) : label(nextSeg)) : t('the end')
    runs(inWs ? [[t('space, newline or') + ' ', C.mute], [nextText, C.ink]] : [[nextText, C.ink]], xr, y2 + 20, 1, F.mono(12, 600))
    mk.formula = { segs: [['allowed(token)', C.ink], ['  =  ', C.mute], ['the text so far + the token is still the start of a valid document', C.ink2]], note: 'This automaton is written by hand for one flat schema; Outlines and XGrammar compile one from a JSON schema or grammar (XGrammar’s is a pushdown automaton, since JSON nests) and precompute which tokens each state allows.' }
  }

  /* ---------- 3: the mask at one step ---------- */
  function sceneMask(p: number) {
    const s: Step = G.masked.steps[G_LOW], st = G_ST[G_LOW]
    const before = G.masked.steps.slice(0, G_LOW).map((x) => x.text).join('')
    title('GPT-2 small, with the mask · the text so far', pad, top + 4, 1)
    runs([[before, C.ink], ['▍', hue(1)]], pad, top + 24, 1, F.mono(12))
    const y0 = top + 66, bw = 300, colW = (stage.W - 2 * pad) / 2
    const bars = (rows: { text: string; p: number }[], x: number, name: string, a: number, mark: boolean) => {
      if (a <= 0) return
      title(name, x, y0, a)
      const pmax = Math.max(...rows.map((r) => r.p), 1e-9)
      rows.slice(0, 6).forEach((r, i) => {
        const y = y0 + 18 + i * 30, ok = !mark || allowedAt(st, r.text), al = a * eout(clamp((p - 0.1 - i * 0.04) / 0.1))
        drawChip(x, y + 10, { text: r.text, c: ok ? 1 : 6 }, ok ? al : al * 0.45, 22, false, F.mono(10.5))
        const bx = x + 110, w = (r.p / pmax) * bw
        ctx.fillStyle = rgba(ok ? hue(1) : C.mute, (ok ? 0.5 : 0.3) * al); ctx.fillRect(bx, y + 3, w, 14)
        runs([[pct(r.p), ok ? C.ink : C.mute]], bx + w + 8, y + 10, al, F.small)
        if (!ok) { ctx.strokeStyle = rgba(C.neg, 0.9 * al); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x - 2, y + 10); ctx.lineTo(bx + w + 2, y + 10); ctx.stroke() }
      })
    }
    bars(s.top, pad, 'the model’s top tokens', 1, true)
    bars(s.ctop ?? [], pad + colW, 'after the mask, renormalized', eout(clamp((p - 0.4) / 0.12)), false)
    const a3 = eout(clamp((p - 0.6) / 0.12))
    caption(tf('{} of {} tokens allowed · they held {} of the probability', nf(s.allowed), nf(X.vocab.gpt2), pct(s.mass)), pad + colW, y0 + 18 + 6 * 30 + 8, a3, C.ink, 'left')
    mk.formula = { segs: [['p′(token)', C.ink], ['  =  ', C.mute], ['p(token) / p(allowed)', C.ink2], ['   if allowed, else 0', C.mute]], note: 'Greedy decoding picks the top token left; sampling draws from the renormalized bars.' }
  }

  /* ---------- 4: every step ---------- */
  function sceneSteps(p: number) {
    const rowsH = 130
    ;([['GPT-2 small', G.masked, G_ST, 0], [Q.model, Q.masked, Q_ST, 0.2]] as [string, Run, (St | null)[], number][]).forEach(([name, r, , at], ri) => {
      const y0 = top + 10 + ri * (rowsH + 40), a = eout(clamp((p - at) / 0.12))
      if (a <= 0) return
      title(tf('{} · probability the mask let through, per token', name), pad, y0, a)
      const n = r.steps.length, cw = Math.min(30, (stage.W - 2 * pad) / n), base = y0 + 16 + 80
      ctx.strokeStyle = rgba(C.faint, a); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(pad, base + 0.5); ctx.lineTo(pad + n * cw, base + 0.5); ctx.moveTo(pad, base - 80 + 0.5); ctx.lineTo(pad + n * cw, base - 80 + 0.5); ctx.stroke()
      r.steps.forEach((s, i) => {
        const ai = a * eout(clamp((p - at - 0.05 - (i / n) * 0.4) / 0.06)), h = Math.max(1, s.mass * 80)
        if (ai <= 0) return
        const ch = changed(s)
        ctx.fillStyle = rgba(ch ? hue(1) : C.mute, (ch ? 0.7 : 0.35) * ai); ctx.fillRect(pad + i * cw + 2, base - h, cw - 4, h)
        if (ch) { ctx.strokeStyle = rgba(hue(1), 0.9 * ai); ctx.lineWidth = 1.25; ctx.strokeRect(pad + i * cw + 2.5, base - 79.5, cw - 5, 79) }
        if (ch && cw >= 20) {
          ctx.save(); ctx.translate(pad + i * cw + cw / 2 + 4, base + 6); ctx.rotate(Math.PI / 3)
          runs([[s.text.replace(/\n/g, '↵'), C.ink2]], 0, 0, ai, F.mono(10.5)); ctx.restore()
        }
      })
      caption(tf('{} of {} picks changed', forced(r), r.steps.length), stage.W - pad, y0, a, C.ink, 'right')
    })
    mk.formula = { segs: [['bar', C.ink], ['  =  ', C.mute], ['p(allowed tokens) at that step', C.ink2]], note: 'An outlined bar is a step where the model’s top token was not allowed, so the mask changed the pick; a grey bar lost some probability, or none, but kept the model’s choice.' }
  }

  /* ---------- 5: valid is not true ---------- */
  function sceneTruth(p: number) {
    const cols = [pad, pad + 170, pad + 380, pad + 610]
    const heads = ['field', 'GPT-2 small', Q.model, 'actual GPT-2 small']
    heads.forEach((h, i) => runs([[i === 1 || i === 2 ? h : t(h), C.mute]], cols[i], top + 10, 1, F.small))
    ctx.strokeStyle = rgba(C.faint, 1); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(pad, top + 24.5); ctx.lineTo(stage.W - pad, top + 24.5); ctx.stroke()
    ;(['name', 'layers', 'attention'] as const).forEach((f, i) => {
      const y = top + 54 + i * 40, a = eout(clamp((p - i * 0.12) / 0.12)), truth = X.truth[f]
      runs([[f, C.ink2]], cols[0], y, a, F.mono(12))
      ;[G.masked, Q.masked].forEach((r, j) => {
        const v = parsedField(r, f), ok = v === truth
        runs([[JSON.stringify(v), C.ink], [`  ${ok ? '✓' : '×'}`, ok ? C.ink : C.neg]], cols[1 + j], y, a, F.mono(12, 600))
      })
      runs([[JSON.stringify(truth), C.ink2]], cols[3], y, a, F.mono(12))
    })
    const a2 = eout(clamp((p - 0.5) / 0.12)), y2 = top + 54 + 3 * 40 + 20
    verdict(G.masked.valid && G.masked.schema && Q.masked.valid && Q.masked.schema, 'both parse and match the schema', pad, y2, a2)
    caption(t('the mask fixes the form; what goes in the slots is still the model’s guess'), pad, y2 + 26, a2, C.mute, 'left')
    mk.formula = { segs: [['valid', C.ink], ['  ≠  ', C.mute], ['correct', C.ink]], note: 'Checking the values needs something else: a better model, a tool, or a check of the result.' }
  }

  return { ask: sceneAsk, grammar: sceneGrammar, mask: sceneMask, steps: sceneSteps, truth: sceneTruth }
}
