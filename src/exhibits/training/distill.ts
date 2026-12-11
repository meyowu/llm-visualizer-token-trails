import { F, ctx, drawChip, chipW, tokText } from '../../core/draw'
import { C, rgba, type RGB } from '../../core/theme'
import { clamp, eout } from '../../core/util'
import { dist as D, type DistillTemp } from '../../lib/distill/data'
import { distRows, pct } from '../agents/common'
import { mountExhibit, words, type Env } from '../kit'
import type { Nav } from '../registry'

/*
 * Knowledge distillation: a small student learns from a big teacher's whole next-token distribution instead of the one
 * right word. Real numbers throughout (scripts/distill-export.ts): GPT-2 small teaching distilgpt2, which was itself
 * distilled from it, on the Training pages' sentence at three temperatures and on a text neither model saw. The last
 * step, how current models are distilled, is a schematic with sources.
 */

const PHASES = [
  { id: 'hard', name: 'One word or a distribution', short: 'Targets', dur: 10 },
  { id: 'temp', name: 'Raise the temperature', short: '÷ T', dur: 10 },
  { id: 'match', name: 'The student’s loss', short: 'KL', dur: 11 },
  { id: 'text', name: 'On a text neither saw', short: 'Text', dur: 11 },
  { id: 'today', name: 'Logits or text', short: 'Today', dur: 10 },
]

const ONE = D.one, T1 = ONE.temps[0], TEXT = D.text, TS = D.teacher, ST = D.student
const M = (n: number) => `${Math.round(n / 1e6)}M`
const OTHERS = (50257 - T1.tokens.length).toLocaleString('en-US')
/** Positions where the student is closer to the right token than its teacher. */
const BETTER = TEXT.per.filter((r) => r.s < r.t).length
const KL_MAX = Math.max(...TEXT.per.map((r) => r.kl))
const TEACH = C.tok[6], STUD = C.ink

const COMPARE: Record<string, [string, string]> = {
  hard: ['the loss on the one right word', 'training/loss?phase=loss'],
  temp: ['temperature when sampling', 'anatomy/unembed?phase=temp'],
  match: ['the gradient p − y', 'training/loss?phase=grad'],
  text: ['bigger models on the same text', 'training/scaling?phase=tokens'],
  today: ['training on written answers', 'training/sft'],
}

const CAPS: Record<string, [string, string]> = {
  hard: [`Pretraining scores a model on one word, here “${ONE.label.replace('Ġ', '')}”. A trained teacher knows more: GPT-2 small gives floor ${pct(T1.label)} and spreads the rest over bed, couch, ground and thousands of others, and distillation trains a small student on that whole distribution.`, 'one-hot vs softmax · top 10 of 50,257'],
  temp: [`Dividing the teacher’s logits by a temperature T above 1 flattens its distribution, so the student sees more of the ranking below the top word. With 50,257 tokens it flattens fast: at T = 2 the top 10 hold ${pct(1 - ONE.temps[2].teacherRest)} and no token gets 1%.`, 'p = softmax(z / T) · T = 1, 1.5, 2'],
  match: [`The student’s loss is the KL divergence from the teacher’s distribution to its own, both at the same T, usually mixed with the ordinary loss on the label. distilgpt2 was trained much this way from GPT-2 small, and at this position the two already agree closely.`, 'L = α · CE(label) + (1 − α) · T² · KL'],
  text: [`On a text neither model saw, the student with half the blocks loses ${(TEXT.studentLoss - TEXT.teacherLoss).toFixed(2)} nats per token to its teacher and picks the same top token ${TEXT.agree} times out of ${TEXT.scored}. Hover or tap a bar to see one position.`, `${TEXT.scored} glossary tokens · KL per position`],
  today: ['Matching logits needs the student to share the teacher’s tokenizer; Gemma 2’s small models and Qwen3’s were trained this way. Without logits, a student can be fine-tuned on text the teacher wrote, as DeepSeek did for its R1-Distill models.', 'logits: same vocabulary · text: any model'],
}

export function mountDistill(root: HTMLElement, nav: Nav): () => void {
  return mountExhibit(root, nav, {
    frame: {
      formulaHint: 'The measurements come from offline runs of GPT-2 small and distilgpt2. The final diagram summarizes published training methods.',
      eyebrow: 'Training · After pretraining',
      title: 'Knowledge distillation',
      subtitle: 'a small model trained on a big model’s predictions',
      specs: [
        { label: 'teacher', value: TS.name, real: `${TS.layers} blocks · ${M(TS.params)}`, realLabel: '' },
        { label: 'student', value: ST.name, real: `${ST.layers} blocks · ${M(ST.params)}`, realLabel: '' },
      ],
    },
    size: [1040, 480],
    aria: 'Knowledge distillation: the one-hot label against GPT-2 small’s real next-token distribution, the distribution at three temperatures, distilgpt2’s distribution against its teacher’s with the KL loss, the KL per position on an unseen text, and the two ways current models are distilled.',
    phases: PHASES, learn: 'distill', tokens: words(['The', 'cat', 'sat', 'on', 'the']), compare: COMPARE, compareLabel: 'Related', caps: CAPS,
    hints: { text: 'Hover or tap a bar for that position’s token and both losses.' },
    still: ['match', 9],
    scenes,
  })
}

function scenes({ stage, mk, k }: Env) {
  const { title, caption } = k
  const pad = 36, top = 50

  /** The prompt as chips with “→ ?” after it. */
  function prompt(x: number, y: number, a: number, label?: string) {
    let cx = x
    ONE.prompt.forEach((t, i) => { drawChip(cx, y, { text: t, c: i }, a, 24); cx += chipW(t) + 6 })
    ctx.font = F.mono(13); ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillStyle = rgba(C.mute, a); ctx.fillText('→', cx + 4, y)
    if (label) drawChip(cx + 26, y, { text: label, c: 5 }, a, 24)
    return cx + 26
  }

  /** A row for the tokens not drawn, with the probability they share. */
  function restRow(x: number, y: number, w: number, p: number, a: number, labelW = 100) {
    caption(`${OTHERS} others`, x, y, a * 0.9, C.mute, 'left')
    const bx0 = x + labelW, bx1 = x + w - 52
    ctx.fillStyle = rgba(C.ink, 0.07 * a); ctx.fillRect(bx0, y - 3, bx1 - bx0, 6)
    ctx.fillStyle = rgba(C.ink2, 0.35 * a); ctx.fillRect(bx0, y - 3, p * (bx1 - bx0), 6)
    ctx.font = F.small; ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; ctx.fillStyle = rgba(C.mute, a); ctx.fillText(pct(p), x + w, y)
  }

  const rows = (t: DistillTemp, which: 'teacher' | 'student') => t.tokens.map((text, i) => ({ text, p: t[which][i] }))
  const isLabel = (r: { text: string }) => r.text === ONE.label

  /* ---------- 1: one word vs the whole distribution ---------- */
  function sceneHard(p: number) {
    const { W } = stage, a0 = eout(clamp(p / 0.08)), a1 = eout(clamp((p - 0.12) / 0.12)), a2 = eout(clamp((p - 0.4) / 0.15))
    prompt(pad, top, a0, ONE.label)
    const w = (W - 2 * pad - 60) / 2, xr = pad + w + 60, y0 = top + 70
    title('the label: one-hot', pad, y0 - 22, a1)
    distRows(T1.tokens.map((text) => ({ text, p: text === ONE.label ? 1 : 0 })), pad, y0, w, a1, { rowH: 24, mark: isLabel, col: C.tok[5] })
    restRow(pad, y0 + 10 * 24 + 6, w, 0, a1)
    title(`the teacher: ${TS.name}`, xr, y0 - 22, a2)
    distRows(rows(T1, 'teacher'), xr, y0, w, a2, { rowH: 24, mark: isLabel, col: TEACH, grow: 1 / T1.teacher[0] * 0.9 })
    restRow(xr, y0 + 10 * 24 + 6, w, T1.teacherRest, a2)
    caption('top 10 scaled to the top word; the others’ bar runs to 100%', xr, y0 + 11 * 24 + 18, a2, C.mute, 'left')
    mk.formula = { segs: [['label loss', C.ink2], ['  −log q(floor)', C.ink], ['  only the right word counts', C.mute]], note: `The teacher’s top choices are all plausible: things a cat sits on. That ranking is what the one-hot label throws away. ${T1.over1pct} tokens get more than 1% from the teacher here.` }
  }

  /* ---------- 2: temperature ---------- */
  function sceneTemp(p: number) {
    const { W } = stage, gap = 30, w = (W - 2 * pad - 2 * gap) / 3, y0 = top + 60
    prompt(pad, top, 1)
    ONE.temps.forEach((t, i) => {
      const a = eout(clamp((p - 0.05 - i * 0.22) / 0.14)), x = pad + i * (w + gap)
      title(`T = ${t.T}`, x, y0 - 22, a)
      distRows(rows(t, 'teacher'), x, y0, w, a, { rowH: 22, labelW: 100, mark: isLabel, col: TEACH, grow: 1 / ONE.temps[0].teacher[0] * 0.9 })
      const yb = y0 + 10 * 22 + 14
      restRow(x, yb, w, t.teacherRest, a)
      caption(`entropy ${t.entropy.toFixed(2)} nats`, x, yb + 30, a, C.ink2, 'left')
      caption(`${t.over1pct} tokens over 1%`, x, yb + 50, a, C.ink2, 'left')
    })
    mk.formula = { segs: [['p_i = softmax(z_i / T)', C.ink], ['   ', C.mute], [`p(floor): ${ONE.temps.map((t) => pct(t.label)).join(' → ')}`, C.ink2]], note: 'The top 10 in all three columns share one scale, the top word at T = 1; the others’ bar runs to 100%. The order never changes, only how far the probability spreads.' }
  }

  /* ---------- 3: the student's loss ---------- */
  function sceneMatch(p: number) {
    const y0 = top + 60, rowH = 27, lw = 100, bw = 330, x0 = pad
    prompt(pad, top, 1)
    const a1 = eout(clamp(p / 0.1)), a2 = eout(clamp((p - 0.25) / 0.15)), a3 = eout(clamp((p - 0.55) / 0.15))
    title('at T = 1, teacher and student', x0, y0 - 22, a1)
    const g = bw / T1.teacher[0] * 0.9
    T1.tokens.forEach((text, i) => {
      const y = y0 + i * rowH
      tokText(x0, y, text, a1 * (text === ONE.label ? 1 : 0.85))
      const bar = (v: number, dy: number, col: RGB, a: number) => {
        ctx.fillStyle = rgba(C.ink, 0.06 * a); ctx.fillRect(x0 + lw, y + dy - 2.5, bw, 5)
        ctx.fillStyle = rgba(col, 0.85 * a); ctx.fillRect(x0 + lw, y + dy - 2.5, Math.max(1, v * g), 5)
      }
      bar(T1.teacher[i], -4, TEACH, a1); bar(T1.student[i], 4, STUD, a2)
      ctx.font = F.small; ctx.textAlign = 'left'; ctx.textBaseline = 'middle'
      ctx.fillStyle = rgba(TEACH, a1); ctx.fillText(pct(T1.teacher[i]), x0 + lw + bw + 10, y - 4)
      ctx.fillStyle = rgba(STUD, a2); ctx.fillText(pct(T1.student[i]), x0 + lw + bw + 58, y + 4)
    })
    const ly = y0 + 10 * rowH + 6
    caption(`teacher · ${TS.name}`, x0 + lw, ly, a1, TEACH, 'left')
    caption(`student · ${ST.name}`, x0 + lw + 180, ly, a2, STUD, 'left')
    // the loss at each temperature
    const xt = x0 + lw + bw + 150, cw = [70, 110, 110]
    title('the loss at this position', xt, y0 - 22, a3)
    const head = ['T', 'KL(p ‖ q)', 'T² · KL']
    head.forEach((h, j) => caption(h, xt + cw.slice(0, j).reduce((s, v) => s + v, 0), y0 + 4, a3, C.mute, 'left'))
    ONE.temps.forEach((t, i) => {
      const y = y0 + 34 + i * 28, vals = [String(t.T), t.kl.toFixed(3), (t.T * t.T * t.kl).toFixed(3)]
      vals.forEach((v, j) => { ctx.font = F.mono(12); ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillStyle = rgba(j === 2 ? C.ink : C.ink2, a3); ctx.fillText(v, xt + cw.slice(0, j).reduce((s, q) => s + q, 0), y) })
    })
    caption(`label loss −log q(floor) = ${ONE.hardCE.toFixed(2)}`, xt, y0 + 34 + 3 * 28 + 14, a3, C.ink2, 'left')
    caption('T² keeps the gradient about the same size', xt, y0 + 34 + 3 * 28 + 40, a3, C.mute, 'left')
    caption('as T changes (Hinton et al. 2015)', xt, y0 + 34 + 3 * 28 + 58, a3, C.mute, 'left')
    mk.formula = { segs: [['KL(p ‖ q) = Σ p_i log (p_i / q_i)', C.ink], ['   ', C.mute], ['p teacher, q student', C.ink2]], note: 'The KL is zero only when the student’s distribution equals the teacher’s. At T = 1 its gradient on the student’s logits is q − p: the label loss’s gradient, with the teacher’s p in place of the one-hot y.' }
  }

  /* ---------- 4: a text neither saw ---------- */
  function sceneText(p: number) {
    const { W, H } = stage, x0 = pad, x1 = W - pad - 270, y1 = H - 110, h = 230, y0 = y1 - h, n = TEXT.per.length
    const c = (x1 - x0) / n, rowsN = Math.ceil(h / c), shown = Math.floor(clamp((p - 0.04) / 0.5) * n)
    title(`KL(teacher ‖ student) at each of ${n} positions`, x0, y0 - 22, 1)
    ctx.strokeStyle = rgba(C.faint, 1); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0, y1 + 0.5); ctx.lineTo(x1, y1 + 0.5); ctx.stroke()
    mk.hit('kl', { x: x0, y: y1 - rowsN * c, c }, rowsN, n)
    const f = mk.hovered('kl'), fj = f ? f.j : -1
    for (let j = 0; j < shown; j++) {
      const r = TEXT.per[j], bh = Math.max(1, (r.kl / KL_MAX) * h)
      ctx.fillStyle = rgba(r.same ? C.ink2 : C.tok[1], j === fj ? 1 : fj >= 0 ? 0.35 : 0.75)
      ctx.fillRect(x0 + j * c, y1 - bh, Math.max(1, c - 0.6), bh)
    }
    ctx.font = F.mono(10.5); ctx.fillStyle = rgba(C.mute, 1); ctx.textAlign = 'right'; ctx.textBaseline = 'middle'
    ctx.fillText(KL_MAX.toFixed(1), x0 - 6, y0); ctx.fillText('0', x0 - 6, y1)
    const la = eout(clamp((p - 0.1) / 0.1))
    ctx.fillStyle = rgba(C.ink2, la); ctx.fillRect(x0, y1 + 18, 10, 10); caption('same top token', x0 + 16, y1 + 23, la, C.ink2, 'left')
    ctx.fillStyle = rgba(C.tok[1], la); ctx.fillRect(x0 + 150, y1 + 18, 10, 10); caption('different top token', x0 + 166, y1 + 23, la, C.ink2, 'left')
    // the summary
    const xs = x1 + 40, sa = eout(clamp((p - 0.55) / 0.15))
    title('mean loss per token', xs, y0 - 22, sa)
    const lw = 200, LMAX = 5
    ;([[TS.name, TEXT.teacherLoss, TEACH], [ST.name, TEXT.studentLoss, STUD]] as [string, number, RGB][]).forEach(([name, v, col], i) => {
      const y = y0 + 10 + i * 40
      caption(name, xs, y, sa, col, 'left')
      ctx.fillStyle = rgba(col, 0.85 * sa); ctx.fillRect(xs, y + 10, (v / LMAX) * lw, 7)
      ctx.font = F.mono(11); ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillStyle = rgba(C.ink, sa); ctx.fillText(v.toFixed(3), xs + (v / LMAX) * lw + 8, y + 14)
    })
    const facts = [`same top token: ${TEXT.agree} of ${TEXT.scored}`, `student gives the real token more: ${BETTER} of ${TEXT.scored}`, `blocks: ${TS.layers} → ${ST.layers}`, `weights: ${M(TS.params)} → ${M(ST.params)}`]
    facts.forEach((t, i) => caption(t, xs, y0 + 110 + i * 22, sa, C.ink2, 'left'))
    if (f && fj < n) {
      const r = TEXT.per[fj], ctxToks = TEXT.per.slice(Math.max(0, fj - 3), fj + 1).map((q) => q.tok)
      const cw = ctxToks.reduce((s, t) => s + chipW(t) + 4, 0), cy = y0 + 10
      let cx = Math.max(x0, Math.min(x0 + fj * c - cw + chipW(r.tok) / 2, x1 - cw))
      ctxToks.forEach((t, i) => { const last = i === ctxToks.length - 1; drawChip(cx, cy, { text: t, c: last ? 1 : 0 }, last ? 1 : 0.55, 22, last); cx += chipW(t) + 4 })
      mk.formula = { segs: [[`−log p  teacher ${r.t.toFixed(2)}`, TEACH], ['  ·  ', C.mute], [`student ${r.s.toFixed(2)}`, STUD], ['  ·  ', C.mute], [`KL ${r.kl.toFixed(2)}`, C.ink]], note: r.same ? 'Both models put the same token first here.' : 'The two models put different tokens first here.' }
    } else mk.formula = { segs: [[`loss: teacher ${TEXT.teacherLoss.toFixed(3)}`, TEACH], ['  ·  ', C.mute], [`student ${TEXT.studentLoss.toFixed(3)}`, STUD], ['  ·  ', C.mute], [`mean KL ${TEXT.kl.toFixed(3)}`, C.ink]], note: 'The text is this site’s glossary, the same one the Scaling page scores; neither model saw it in training. Per-token compute falls with the weights, to about two thirds: the vocabulary matrices are the same size in both.' }
  }

  /* ---------- 5: how models are distilled today ---------- */
  function sceneToday(p: number) {
    const a1 = eout(clamp(p / 0.15)), a2 = eout(clamp((p - 0.4) / 0.15))
    const box = (x: number, y: number, t: string, col: RGB, a: number, w = 120) => {
      ctx.strokeStyle = rgba(col, a); ctx.lineWidth = 1.4; ctx.strokeRect(x, y - 18, w, 36)
      ctx.font = F.mono(12, 600); ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillStyle = rgba(col, a); ctx.fillText(t, x + w / 2, y)
    }
    const lane = (y: number, a: number, head: string, mid: (x: number) => void, midLabel: string, examples: string[]) => {
      if (a <= 0) return
      title(head, pad, y - 44, a)
      box(pad, y, 'teacher', TEACH, a)
      k.arrow([[pad + 130, y], [pad + 190, y]], a)
      mid(pad + 200)
      caption(midLabel, pad + 200, y + 34, a, C.mute, 'left')
      k.arrow([[pad + 350, y], [pad + 410, y]], a)
      box(pad + 420, y, 'student', STUD, a)
      examples.forEach((t, i) => caption(t, pad + 600, y - 18 + i * 22, a, C.ink2, 'left'))
    }
    const y1 = top + 80, y2 = top + 280
    lane(y1, a1, 'match its distribution (logits)', (x) => {
      ;[0.9, 0.62, 0.48, 0.4, 0.28, 0.2, 0.14].forEach((v, i) => { ctx.fillStyle = rgba(TEACH, 0.8 * a1); ctx.fillRect(x + i * 20, y1 + 14 - v * 34, 14, v * 34) })
    }, 'every next-token probability', ['Gemma 2 2B and 9B: trained on a larger', 'model’s distributions, not one-hot labels', 'Qwen3 small models: “strong-to-weak”', 'distillation from the flagship Qwen3 models,', 'matching logits in its on-policy stage'])
    lane(y2, a2, 'train on what it writes (text)', (x) => {
      ;[130, 100, 120, 70].forEach((w, i) => { ctx.fillStyle = rgba(TEACH, 0.7 * a2); ctx.fillRect(x, y2 - 14 + i * 8, w, 3) })
    }, 'answers, then ordinary SFT', ['DeepSeek-R1-Distill (Qwen and Llama, 1.5B–70B):', 'fine-tuned on about 800k samples', 'curated with DeepSeek-R1', 'works across tokenizers; the teacher’s odds are lost'])
    mk.formula = { segs: [['logits', C.ink2], [': teacher and student share a vocabulary  ·  ', C.mute], ['text', C.ink2], [': any teacher, even one behind an API', C.mute]], note: 'A schematic of published recipes (Gemma 2 report, Qwen3 technical report, DeepSeek-R1 paper); no numbers on this step are measured here.' }
  }

  return { hard: sceneHard, temp: sceneTemp, match: sceneMatch, text: sceneText, today: sceneToday }
}
