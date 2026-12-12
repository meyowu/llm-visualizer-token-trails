import { F, ctx, rr } from '../../core/draw'
import { raw, t, tf } from '../../core/i18n'
import { C, rgba, type RGB } from '../../core/theme'
import { clamp, eout } from '../../core/util'
import { harness as H, type Session, type Step } from '../../lib/harness/data'
import { mountExhibit, words, type Env } from '../kit'
import type { Nav } from '../registry'
import { runs, whoBar, wrap, type Who } from './common'

/*
 * A long-running agent harness: the task lives in a progress file, each session starts from an empty context with
 * that file, and a checker program recomputes whatever a session records. Every session, tool call, value and
 * context length is a real Qwen3-1.7B run (scripts/harness-export.ts); the fact sheets and the task are written
 * for it, and the checker is ordinary code.
 */

const PHASES = [
  { id: 'file', name: 'Memory in a file', short: 'File', dur: 10 },
  { id: 'first', name: 'Session 1 did everything', short: 'Session 1', dur: 11 },
  { id: 'check', name: 'The checker catches it', short: 'Check', dur: 11 },
  { id: 'stuck', name: 'Same file, same mistake', short: 'Stuck', dur: 10 },
  { id: 'retry', name: 'A note that says what was off', short: 'Retry', dur: 11 },
  { id: 'cost', name: 'Sessions against one context', short: 'Cost', dur: 11 },
]

const SES = H.sessions, RE = H.retry.sessions, ONE = H.single
const nf = (n: number) => Math.round(n).toLocaleString('en-US')
const modelOf = (name: string) => H.models.find((m) => m.name === name)!
const calcs = (s: Session) => s.steps.filter((st) => st.name === 'calculate')
const sum = (a: number[]) => a.reduce((x, y) => x + y, 0)
/** Factors of a calculate expression, in the order written. */
const factors = (expr: string) => expr.split(/[*×]/).map((f) => Number(f.trim()))
/** Written factors that the formula's factors do not account for, and formula factors left unused (multisets). */
function diff(written: number[], expected: number[]) {
  const left = [...expected], extra = written.map(() => false)
  written.forEach((v, i) => { const j = left.indexOf(v); if (j < 0) extra[i] = true; else left.splice(j, 1) })
  const used = [...written], missing = expected.map(() => false)
  expected.forEach((v, i) => { const j = used.indexOf(v); if (j < 0) missing[i] = true; else used.splice(j, 1) })
  return { extra, missing }
}
const failed = SES.filter((s) => s.recorded && !s.recorded.ok)
/** Sessions after the first failure on the same item that read the same file as the one before them. */
const repeats = SES.filter((s, i) => i > 0 && s.file === SES[i - 1].file)
const stuckItem = repeats[0]?.recorded?.item ?? ''
const stuckFrom = SES.findIndex((s) => s.recorded?.item === stuckItem && !s.recorded.ok)
const checked = (file: string) => file.split('\n').filter((l) => l.startsWith('- [x]')).length
const stillWrong = H.models.map((m) => m.name).filter((n) => RE.some((s) => s.recorded?.item === n && !s.recorded.ok) && !RE.some((s) => s.recorded?.item === n && s.recorded.ok))
const wrongAgain = RE.filter((s) => s.recorded?.item === stillWrong[0] && !s.recorded.ok).length
const fixedOnRetry = RE.filter((s) => s.recorded?.ok).map((s) => s.recorded!.item)
const oneRight = ONE.results.filter((r) => r.ok).length
const tokSessions = sum([...SES, ...RE].flatMap((s) => s.calls)), tokOne = sum(ONE.calls)
const maxSession = Math.max(...[...SES, ...RE].flatMap((s) => s.calls)), maxOne = Math.max(...ONE.calls)
const S1 = SES[0], S1calcs = calcs(S1)
/** Session 1's calculations other than the one it recorded that came out wrong. */
const S1wrong = S1calcs.filter((c, i) => modelOf(S1.steps.filter((st) => st.name === 'lookup')[i]?.arg ?? '')?.name !== S1.recorded?.item && Number(c.result) !== modelOf(S1.steps.filter((st) => st.name === 'lookup')[i]?.arg ?? '')?.bytes).length

const COMPARE: Record<string, [string, string]> = {
  file: ['workers that start from an empty context', 'agents/multi-agent?phase=worker'],
  first: ['the agent loop that runs the tools', 'agents/react?phase=step'],
  check: ['checks before a tool runs', 'agents/tool-calling?phase=run'],
  stuck: ['greedy decoding and sampling', 'anatomy/unembed?phase=sample'],
  retry: ['in-context learning', 'agents/in-context?phase=shots'],
  cost: ['a context that grows every step', 'agents/react?phase=context'],
}

const CAPS: Record<string, [string, string]> = {
  file: ['A long task can be split into sessions. Each session starts empty, reads a progress file, does one item with its tools and records the result; a checker program recomputes the value and ticks the item or writes a note. The file is the only memory between sessions.', `${SES.length} sessions · ${H.models.length} items · 1 file`],
  first: [`Told to do one item, session 1 looked up all ${H.models.length} models in one reply and calculated all ${H.models.length} in the next, then recorded the first. The harness ended the session there, so only that value was checked; ${S1wrong} of the other ${S1calcs.length - 1} calculations were wrong and never reached the file.`, `${S1.steps.length} tool calls in ${S1.calls.length} replies · 1 recorded`],
  check: ['The model recorded LLaMA 3 8B and Qwen3-1.7B wrong: for LLaMA it took the 32 query heads instead of the 8 key-value heads and multiplied by d_model too; for Qwen3 it multiplied by both head counts. The checker recomputes the value from the sheet, refuses it and writes the failure into the file.', `${failed.length} failed checks`],
  stuck: [`Sessions ${stuckFrom + 1}–${SES.length} all wrote the same wrong calculation. A note saying the check failed changed nothing; sessions ${stuckFrom + 2}–${SES.length} read the very same file, and with greedy decoding the same input gives the same output.`, `${SES.length - stuckFrom} sessions · 1 calculation`],
  retry: [`A second run continued where the first stopped, with failure notes that say which input was off: the key-value heads, not the query heads. ${fixedOnRetry.join(' and ')} came out right at once; ${stillWrong.join(' and ')} multiplied by both head counts again in all ${wrongAgain} of its sessions. A better note helps only as far as the model can act on it.`, `${checked(H.retry.final)} / ${H.models.length} checked`],
  cost: [`Each session re-reads the system prompt, the tool schemas and the file: both runs' sessions read ${nf(tokSessions)} tokens against ${nf(tokOne)} for the whole task in one context (${oneRight} of ${H.models.length} right, no retries). Sessions pay off when a task outgrows the window; here the checker is what kept wrong values out of the file.`, `${nf(tokSessions)} vs ${nf(tokOne)} tokens read`],
}

export function mountHarness(root: HTMLElement, nav: Nav): () => void {
  return mountExhibit(root, nav, {
    frame: {
      legend: ['who'],
      legendPalette: false,
      formulaHint: `${H.model} worked through the task using fact sheets and a checker written for this example.`,
      eyebrow: 'Agents · Long tasks',
      title: 'Long-running Harness',
      subtitle: 'sessions, a progress file and a checker',
      specs: [
        { label: 'model', value: H.model, real: 'thinking off', realLabel: '' },
        { label: 'sessions', value: `${SES.length} + ${RE.length}` },
        { label: 'checked', value: `${checked(H.retry.final)} / ${H.models.length}` },
      ],
    },
    size: [1040, 480],
    aria: 'A long-running agent harness: a progress file, sessions that each start from an empty context, and a checker that recomputes recorded values; the first session doing every item at once, two wrong values refused, the same mistake repeated four times, three of them from an identical file, a retry with notes that name the wrong input, and the tokens read by sessions against one context.',
    phases: PHASES, learn: 'harness', tokens: words(['file', 'session', 'tool', 'check']), compare: COMPARE, compareLabel: 'Related', caps: CAPS,
    still: ['check', 9],
    scenes,
  })
}

function scenes({ stage, mk, k }: Env) {
  const { title, caption, arrow } = k
  const pad = 36, top = 50, rowH = 17, f105 = F.mono(10.5)
  function box(x: number, y: number, w: number, h: number, name: string, sub: string, a: number, on = false) {
    if (a <= 0) return
    rr(x, y, w, h, 8); ctx.fillStyle = rgba(C.ink, (on ? 0.07 : 0.03) * a); ctx.fill()
    ctx.strokeStyle = rgba(C.ink, (on ? 0.7 : 0.3) * a); ctx.lineWidth = 1; ctx.stroke()
    ctx.font = F.mono(11, 600); ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic'; ctx.fillStyle = rgba(C.ink, a); ctx.fillText(name, x + 10, y + 17)
    if (sub) { ctx.font = F.small; ctx.textAlign = 'right'; ctx.fillStyle = rgba(C.mute, a); ctx.fillText(sub, x + w - 10, y + 17) }
  }
  /** The progress file, line by line: ticked items in ink, notes muted. */
  function fileBlock(file: string, x: number, y: number, w: number, a: number, hl = '') {
    const y0 = y
    for (const line of file.split('\n')) {
      const done = line.startsWith('- [x]'), on = !!hl && line.includes(hl)
      const col: RGB = on ? C.ink : done ? C.ink : line.startsWith('- [ ]') ? C.ink2 : C.mute
      for (const l of raw(() => wrap(line, w - 16, f105))) { runs([[l, col]], x + 12, y + rowH / 2, a, on ? F.mono(10.5, 600) : f105); y += rowH }
    }
    whoBar('prompt', x, y0 + 3, y - 3, a)
    return y
  }
  function stepLine(st: Step, x: number, y: number, w: number, a: number, mark?: boolean) {
    const res = st.name === 'lookup' ? t('fact sheet') : st.result
    runs([[st.name, C.ink], [`(${st.arg})`, C.ink2]], x + 12, y + rowH / 2, a, f105)
    runs([[`→ ${res}`, mark === false ? C.neg : st.name === 'lookup' ? C.mute : C.ink2], ...(mark === undefined ? [] : [[mark ? '  ✓' : '  ×', mark ? C.ink : C.neg] as [string, RGB]])], x + w * 0.5, y + rowH / 2, a, f105)
  }
  function steps(list: Step[], who: Who, x: number, y: number, w: number, a: (i: number) => number, mark: (st: Step, i: number) => boolean | undefined = () => undefined) {
    const y0 = y
    list.forEach((st, i) => { const ai = a(i); if (ai > 0) stepLine(st, x, y, w, ai, mark(st, i)); y += rowH + 12 })
    whoBar(who, x, y0 + 3, y - 13, a(0))
    return y
  }
  /** Factors as chips; marked ones outlined in the negative colour. */
  function chips(vals: number[], on: boolean[], x: number, y: number, a: number, col: RGB = C.ink) {
    ctx.font = F.mono(11, 600)
    vals.forEach((v, i) => {
      const s = nf(v), w = ctx.measureText(s).width + 14
      rr(x, y - 10, w, 20, 4)
      ctx.fillStyle = rgba(on[i] ? C.neg : C.ink, (on[i] ? 0.14 : 0.06) * a); ctx.fill()
      if (on[i]) { ctx.strokeStyle = rgba(C.neg, 0.8 * a); ctx.lineWidth = 1; ctx.stroke() }
      runs([[s, on[i] ? C.neg : col]], x + 7, y, a, F.mono(11, 600))
      x += w
      if (i < vals.length - 1) { runs([['×', C.mute]], x + 4, y, a, F.mono(11)); x += 18 }
    })
  }

  /* ---------- 1: the loop around the file ---------- */
  function sceneFile(p: number) {
    const fx = pad, fy = top + 30, fw = 360
    box(fx - 8, fy - 26, fw + 16, 196, 'PROGRESS.md', 'on disk', 1, true)
    fileBlock(S1.file, fx, fy, fw, 1)
    const sx = 470, sw = 250, a1 = eout(clamp((p - 0.12) / 0.12))
    box(sx, fy - 26, sw, 196, 'session', 'empty context', a1)
    ;([['system prompt', 'one item only'], ['PROGRESS.md', 'read in full'], ['lookup · calculate', 'its own calls'], ['record_result', 'ends the session']] as const).forEach(([a, b], i) => {
      runs([[i === 0 ? t(a) : a, i === 3 ? C.ink : C.ink2]], sx + 12, fy + 6 + i * 24, a1, F.mono(10.5, i === 3 ? 600 : 400))
      runs([[t(b), C.mute]], sx + 142, fy + 6 + i * 24, a1, F.small)
    })
    arrow([[fx + fw + 14, fy + 30], [sx - 6, fy + 30]], a1)
    caption('read', (fx + fw + sx) / 2, fy + 18, a1, C.mute, 'center')
    const cx = 780, cw = stage.W - pad - cx, a2 = eout(clamp((p - 0.3) / 0.12))
    box(cx, fy - 26, cw, 196, 'checker', 'a program', a2)
    runs([[t('recomputes the value'), C.ink2]], cx + 12, fy + 6, a2, F.small)
    runs([['✓ ', C.ink], [t('tick the item'), C.ink2]], cx + 12, fy + 36, a2, f105)
    runs([['× ', C.neg], [t('write a note'), C.ink2]], cx + 12, fy + 60, a2, f105)
    arrow([[sx + sw + 6, fy + 78], [cx - 6, fy + 78]], a2)
    const a3 = eout(clamp((p - 0.45) / 0.12)), yb = fy + 196
    arrow([[cx + cw / 2, fy + 170], [cx + cw / 2, yb], [fx + fw / 2, yb], [fx + fw / 2, fy + 174]], a3, true)
    caption('write', (cx + fx + fw) / 2, yb - 10, a3, C.mute, 'center')
    // the run, session by session
    const ys = yb + 52, a4 = eout(clamp((p - 0.6) / 0.12)), n = SES.length, gw = (stage.W - 2 * pad) / n
    title('this run', pad, ys - 14, a4)
    SES.forEach((s, i) => {
      const a = a4 * eout(clamp((p - 0.6 - i * 0.03) / 0.1)), x = pad + i * gw, r = s.recorded
      if (a <= 0) return
      rr(x, ys, gw - 8, 46, 6); ctx.fillStyle = rgba(C.ink, 0.04 * a); ctx.fill()
      runs([[tf('session {}', i + 1), C.mute]], x + 8, ys + 13, a, F.small)
      runs([[(r?.ok ? '✓ ' : '× ') + (r?.item ?? '—'), r?.ok ? C.ink : C.neg]], x + 8, ys + 32, a, F.mono(10.5, 600))
    })
    mk.formula = { segs: [['session context', C.ink], ['  =  ', C.mute], ['system prompt + tool schemas + PROGRESS.md + its own tool calls', C.ink2]], note: 'Nothing else carries over: what a session learns but does not write into the file is gone when it ends.' }
  }

  /* ---------- 2: session 1 ---------- */
  function sceneFirst(p: number) {
    const x0 = pad, w0 = 600, y0 = top + 36
    title(tf('session 1 · {} tool calls in {} replies', S1.steps.length, S1.calls.length), x0, y0 - 14, 1)
    const looked = S1.steps.filter((st) => st.name === 'lookup').map((st) => st.arg)
    let ci = 0
    const marks = S1.steps.map((st) => (st.name === 'calculate' ? Number(st.result) === modelOf(looked[ci++])?.bytes : undefined))
    const yEnd = steps(S1.steps, 'model', x0, y0, w0, (i) => eout(clamp((p - i * 0.045) / 0.08)), (_, i) => marks[i])
    const a1 = eout(clamp((p - 0.5) / 0.1))
    caption('the harness ends the session here', x0 + 12, yEnd + 4, a1, C.ink, 'left')
    const x1 = x0 + w0 + 30, w1 = stage.W - pad - x1, a2 = eout(clamp((p - 0.62) / 0.12))
    title('PROGRESS.md after', x1, y0 - 14, a2)
    fileBlock(SES[1].file, x1, y0, w1, a2, S1.recorded?.item)
    mk.formula = { segs: [['told', C.mute], [' one item ', C.ink], ['· did', C.mute], [` ${H.models.length} `, C.ink], ['· recorded', C.mute], [' 1', C.ink]], note: 'The ✓ and × are this page’s check of each calculation; the harness only checks what is recorded.' }
  }

  /* ---------- 3: the checker refuses ---------- */
  function sceneCheck(p: number) {
    const cards = failed.filter((s, i, a) => a.findIndex((x) => x.recorded!.item === s.recorded!.item) === i).slice(0, 2)
    const cw = (stage.W - 2 * pad - 40) / 2, y0 = top + 30
    cards.forEach((s, i) => {
      const x = pad + i * (cw + 40), a = eout(clamp((p - i * 0.22) / 0.12)), r = s.recorded!, m = modelOf(r.item)
      if (a <= 0) return
      title(tf('session {} · {}', SES.indexOf(s) + 1, r.item), x, y0 - 14, a)
      let y = y0
      for (const l of raw(() => wrap(m.sheet, cw - 16, f105)).slice(0, 4)) { runs([[l, C.ink2]], x + 12, y + rowH / 2, a, f105); y += rowH }
      whoBar('tool', x, y0 + 3, y - 3, a)
      const calc = calcs(s)[0], wr = factors(calc.arg), d = diff(wr, m.factors), b = eout(clamp((p - 0.1 - i * 0.22) / 0.12))
      y += 22
      runs([[t('model wrote'), C.mute]], x, y, b, F.small); chips(wr, d.extra, x + 96, y, b)
      runs([['= ' + nf(r.bytes), C.neg]], x + 96, y + 26, b, F.mono(11, 600))
      const c = eout(clamp((p - 0.2 - i * 0.22) / 0.12))
      y += 64
      runs([[t('formula'), C.mute]], x, y, c, F.small); chips(m.factors, d.missing, x + 96, y, c)
      runs([['= ' + nf(r.expected), C.ink]], x + 96, y + 26, c, F.mono(11, 600))
      const e = eout(clamp((p - 0.3 - i * 0.22) / 0.12))
      y += 62
      runs([['× ', C.neg], [t('check failed · note written to the file'), C.ink2]], x, y, e, f105)
    })
    mk.formula = { segs: [['2', C.ink], [' × ', C.mute], ['layers', C.ink], [' × ', C.mute], ['key-value heads', C.ink], [' × ', C.mute], ['head dim', C.ink], [' × ', C.mute], ['2 bytes', C.ink]], note: 'Outlined: a factor the model wrote that the formula does not have, and the formula’s factor it left out.' }
  }

  /* ---------- 4: stuck ---------- */
  function sceneStuck(p: number) {
    const list = SES.slice(stuckFrom), y0 = top + 40, rh = 74
    title('sessions on the same item', pad, y0 - 18, 1)
    list.forEach((s, i) => {
      const y = y0 + i * rh, a = eout(clamp((p - i * 0.1) / 0.1)), n = SES.indexOf(s) + 1
      if (a <= 0) return
      const note = s.file.split('\n').find((l) => l.includes(stuckItem)) ?? ''
      runs([[tf('session {}', n), C.ink]], pad, y + 8, a, F.mono(11, 600))
      runs([[raw(() => note), C.ink2]], pad + 110, y + 8, a, f105)
      const calc = calcs(s)[0]
      runs([['calculate', C.ink], [`(${calc?.arg ?? ''})`, C.ink2], ['  → ', C.mute], [calc?.result ?? '', C.neg], ['  ×', C.neg]], pad + 110, y + 30, a, f105)
      runs([[tf('{} tokens at each call', s.calls.map(nf).join(' · ')), C.mute]], pad + 110, y + 50, a, F.small)
      if (i > 0 && s.file === list[i - 1].file) { runs([['= ' + t('same file as the session before'), C.mute]], stage.W - pad - 250, y + 8, a, F.small) }
    })
    mk.formula = { segs: [['same file', C.ink], ['  →  ', C.mute], ['same tokens in', C.ink2], ['  →  ', C.mute], ['same tokens out', C.ink], ['   (greedy decoding)', C.mute]], note: 'Sampling would vary the wording, not necessarily the mistake; the file has to say what to do differently.' }
  }

  /* ---------- 5: retry with a better note ---------- */
  function sceneRetry(p: number) {
    const y0 = top + 36, x0 = pad, w0 = 560
    title('the failure note in the retry run', x0, y0 - 14, 1)
    let y = y0
    for (const l of raw(() => wrap(H.retry.note, w0 - 16, f105))) { runs([[l, C.ink]], x0 + 12, y + rowH / 2, 1, F.mono(10.5, 600)); y += rowH }
    whoBar('tool', x0, y0 + 3, y - 3, 1)
    y += 26
    RE.forEach((s, i) => {
      const a = eout(clamp((p - 0.15 - i * 0.16) / 0.12)), r = s.recorded
      if (a <= 0) return
      runs([[tf('retry session {}', i + 1), C.ink]], x0, y + 8, a, F.mono(11, 600))
      const calc = calcs(s)[0]
      runs([['calculate', C.ink], [`(${calc?.arg ?? ''})`, C.ink2], ['  → ', C.mute], [calc?.result ?? '', r?.ok ? C.ink : C.neg]], x0 + 140, y + 8, a, f105)
      runs([[(r?.ok ? '✓ ' : '× ') + (r?.item ?? ''), r?.ok ? C.ink : C.neg]], x0 + 140, y + 28, a, F.mono(10.5, 600))
      y += 50
    })
    const x1 = x0 + w0 + 40, w1 = stage.W - pad - x1, a2 = eout(clamp((p - 0.6) / 0.12))
    title('PROGRESS.md at the end', x1, y0 - 14, a2)
    fileBlock(H.retry.final, x1, y0, w1, a2)
    mk.formula = { segs: [['the check failed', C.mute], ['  →  ', C.mute], ['the key-value heads, not the query heads', C.ink]], note: 'This note is fixed text written for these failures; a checker that knows the formula could produce it by comparing factors, without giving the number away.' }
  }

  /* ---------- 6: tokens ---------- */
  function sceneCost(p: number) {
    const x0 = pad + 120, y0 = top + 40, w = stage.W - pad - x0 - 220, h = 120, all = [...SES, ...RE]
    const n = all.reduce((q, s) => q + s.calls.length, 0) + all.length - 1, bw = w / n, max = Math.max(maxSession, maxOne)
    const row = (y: number, list: number[][], name: string, sub: string, a: number) => {
      if (a <= 0) return
      ctx.font = F.mono(11.5, 600); ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; ctx.fillStyle = rgba(C.ink, a); ctx.fillText(t(name), x0 - 14, y + h - 24)
      ctx.font = F.small; ctx.fillStyle = rgba(C.mute, a); ctx.fillText(t(sub), x0 - 14, y + h - 8)
      ctx.strokeStyle = rgba(C.faint, a); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0, y + h + 0.5); ctx.lineTo(x0 + w, y + h + 0.5); ctx.stroke()
      let i = 0
      list.forEach((calls, si) => {
        calls.forEach((v) => {
          const ca = a * eout(clamp((p - 0.04 - (i / n) * 0.4) / 0.06)), bh = (v / max) * h
          ctx.fillStyle = rgba(C.ink, (si >= SES.length && list.length > 1 ? 0.45 : 0.75) * ca); ctx.fillRect(x0 + i * bw + 1, y + h - bh, bw - 2, bh)
          i++
        })
        i++
      })
    }
    title('tokens in the context at each call', x0, y0 - 18, 1)
    row(y0, all.map((s) => s.calls), 'sessions', 'one bar per call', 1)
    caption(tf('{} in all · at most {}', nf(tokSessions), nf(maxSession)), x0 + w + 12, y0 + h - 20, 1, C.ink, 'left')
    const a2 = eout(clamp((p - 0.45) / 0.12)), y1 = y0 + h + 60
    row(y1, [ONE.calls], 'one context', 'the whole task', a2)
    caption(tf('{} in all · at most {}', nf(tokOne), nf(maxOne)), x0 + ONE.calls.length * bw + 12, y1 + h - 38, a2, C.ink, 'left')
    caption(tf('{} of {} right', oneRight, H.models.length), x0 + ONE.calls.length * bw + 12, y1 + h - 20, a2, C.mute, 'left')
    caption(tf('{} of {} checked', checked(H.retry.final), H.models.length), x0 + w + 12, y0 + h - 2, 1, C.mute, 'left')
    mk.formula = { segs: [['per session', C.ink], ['  ≈  ', C.mute], ['system prompt + tool schemas + file + its calls', C.ink2], ['   ·   lighter bars: the retry run', C.mute]], note: 'The single context did all four lookups and calculations in parallel calls, so it stayed short; it was stopped once all four were recorded, two of them refused by the same checker.' }
  }

  return { file: sceneFile, first: sceneFirst, check: sceneCheck, stuck: sceneStuck, retry: sceneRetry, cost: sceneCost }
}
