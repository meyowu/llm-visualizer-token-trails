import { F, ctx, rr } from '../../core/draw'
import { raw, t } from '../../core/i18n'
import { C, rgba, type RGB } from '../../core/theme'
import { clamp, eout, lerp } from '../../core/util'
import { think as D, type Top } from '../../lib/think/data'
import { tools as TC } from '../../lib/tools/data'
import { mountExhibit, words, type Env } from '../kit'
import type { Nav } from '../registry'
import { authorKey, bars, distRows, noLigatures, pct, runs, whoBar, wrap, type Bar, type Who } from './common'

/*
 * Reasoning models: the same Qwen3-1.7B with thinking off (an empty think block prefilled, greedy) and on (it opens
 * <think> itself and writes a thought before answering, sampled with the checkpoint's own settings), every token of
 * that thought with its probability, budget forcing (the thought cut after n tokens and closed with Qwen3's
 * stop-thinking instruction), what the extra tokens cost, and how Qwen3 learned to think. Real runs
 * (scripts/think-export.ts); every number in the captions is read from the data, which may hold any number of cuts,
 * samples and top-5 lists.
 */

const PHASES = [
  { id: 'direct', name: 'Answer at once', short: 'Thinking off', dur: 10 },
  { id: 'think', name: 'Think first', short: 'Thinking on', dur: 14 },
  { id: 'trace', name: 'Inside the thought', short: 'The thought', dur: 11 },
  { id: 'budget', name: 'Cut it short', short: 'Budget forcing', dur: 12 },
  { id: 'cost', name: 'What thinking costs', short: 'Cost', dur: 11 },
  { id: 'origin', name: 'Where thinking comes from', short: 'Training', dur: 11 },
]

const OFF = D.off, ON = D.on, SM = D.sampling, R = D.right, MODEL = D.model
const P = ON.pieces, N = P.length
/** Newlines drawn as ↵, so the thought keeps its shape on a few lines. */
const show = (s: string) => s.replace(/\n/g, '↵')
/** A probability, with tiny ones kept readable (0.002% rather than <0.1%) and written without exponents. */
const pp = (p: number) => (p >= 0.001 ? pct(p) : p >= 1e-6 ? `${+(p * 100).toPrecision(2)}%` : p > 0 ? '<0.0001%' : '0')

/* ---------- thinking off ---------- */
const ASSIST = '<|im_start|>assistant\n'
/** A prompt split where the assistant's turn starts: the part before (lines) and what the template adds after it. */
function splitPrompt(s: string): [string[], string] {
  const i = s.lastIndexOf(ASSIST), head = i < 0 ? s : s.slice(0, i + ASSIST.length)
  return [head.split('\n').filter((l) => l.length), i < 0 ? '' : s.slice(i + ASSIST.length)]
}
const [OFF_LINES, OFF_TAIL] = splitPrompt(OFF.prompt)
const [ON_LINES] = splitPrompt(ON.prompt)
const OFF_TOP: [string, number] = OFF.first[0] ?? [OFF.answer, 0]
/** The first answer token's top 5, plus the right answer's row when it is not among them. */
const OFF_ROWS: Bar[] = OFF.first.some(([s]) => s === R) ? bars(OFF.first) : [...bars(OFF.first), { text: R, p: OFF.rightP }]
/** Tool Calling's run without tools: the question had no instruction to reply with the number alone. */
const PLAIN_ANSWER = TC.plain.answer.match(/(\d+)\D*$/)?.[1] ?? '?'
const EXTRA = (D.question.startsWith(TC.question) ? D.question.slice(TC.question.length).trim() : D.question).replace(/\.$/, '')
const PLAIN_LINES = TC.plain.answer.replace(/\*\*/g, '').replace(/^#+ */gm, '').split('\n').map((l) => l.replace(/[^\x20-\x7e’“”→…]/g, '').trim()).filter(Boolean)
const PLAIN_SHOW = [PLAIN_LINES.find((l) => /\b(?:[a-z] ){4,}[a-z]\b/i.test(l)), PLAIN_LINES[PLAIN_LINES.length - 1]].filter((l, i, a): l is string => !!l && a.indexOf(l) === i)

/* ---------- thinking on: the thought ---------- */
/** Tokens between <think> and </think>. */
const THOUGHT = Math.max(0, ON.close - ON.open - 1)
const inThought = (i: number) => i > ON.open && i < ON.close
/** The answer's first token, the one answerP is the probability of. */
const ANS_TOK = (P.slice(ON.close + 1).find((x) => x.trim()) ?? ON.answer).trim()
const pAt = (i: number) => ON.p[i] ?? 1
/** Every "Wait" (any case) in the thought: where it goes back over what it has. */
const WAITS = P.map((s, i) => (inThought(i) && /^\s*wait$/i.test(s) ? i : -1)).filter((i) => i >= 0)
const IS_WAIT = new Set(WAITS)
const FORKS = new Set(ON.forks)
/** The tokens the trace marks: re-checks and forks. */
const MARKED = [...new Set([...WAITS, ...ON.forks])]
const TOPS = new Map(ON.tops.map((x) => [x.i, x.top]))
const LOW = P.filter((_, i) => inThought(i) && pAt(i) < 0.5).length
/** The top 5 shown unless the reader hovers another token: the first "Wait" that has one. */
const FOCUS = WAITS.find((i) => TOPS.has(i)) ?? -1
const SPELL = P.slice(ON.open + 1, Math.max(ON.open + 1, ON.close)).join('').match(/\b[A-Z](?:-[A-Z]){3,}\b/)?.[0] ?? 'strawberry'
const NUMW = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten']
const NUMS = `\\d+|${NUMW.join('|')}`
/** Every count the thought states (“three R's”, “3 times”, “the answer is 3”), as digits. */
const COUNTS = [...P.slice(ON.open + 1, Math.max(ON.open + 1, ON.close)).join('').matchAll(new RegExp(`\\b(${NUMS})\\s+(?:r|R)(?:['’]?s)?\\b|\\b(${NUMS})\\s+times\\b|\\banswer (?:is|should be|would be) (${NUMS})\\b`, 'gi'))]
  .map((m) => (m[1] ?? m[2] ?? m[3]).toLowerCase()).map((w) => (NUMW.includes(w) ? String(NUMW.indexOf(w)) : w))
/** The thought states the count, and only ever the right one: the Waits re-check rather than change it. */
const ALWAYS_RIGHT = COUNTS.length > 0 && COUNTS.every((c) => c === R)
/** The thought's last words before position n of the thought (for “after …”). */
function before(n: number, len = 34) {
  const s = P.slice(ON.open + 1, ON.open + 1 + n).join('').replace(/\s+/g, ' ').trim()
  if (s.length <= len) return s
  const tail = s.slice(-len), sp = tail.indexOf(' ')
  return '…' + (sp >= 0 && sp < len - 8 ? tail.slice(sp + 1) : tail)
}
/** The top 5 token i was drawn from, with the drawn token added when it is not among them. */
function withPicked(top: Top, i: number): Bar[] {
  const rows = bars(top)
  return rows.some((r) => r.text === P[i]) ? rows : [...rows, { text: P[i], p: pAt(i) }]
}

/* ---------- budget forcing ---------- */
type Cut = (typeof D.budget.cuts)[number]
const CUTS: Cut[] = [...D.budget.cuts].sort((a, b) => a.n - b.n)
const NMAX = Math.max(THOUGHT, 1, ...CUTS.map((c) => c.n))
const FIRST_CUT: Cut | undefined = CUTS[0], LAST_CUT: Cut | undefined = CUTS[CUTS.length - 1]
const isRight = (c: Cut) => c.argmax.trim() === R
/** Among the cuts tried: the first whose first answer token is the right answer, and the first where that token has over 99%. */
const C_ARG = CUTS.find(isRight), C99 = CUTS.find((c) => c.rightP > 0.99)
/** Cut early, the model may start a sentence instead of a number: its greedy text, when the first token is not a number. */
const sentence = (c: Cut) => (!/^\s*\d+\s*$/.test(c.argmax) && c.text ? c.text.replace(/\s+/g, ' ').trim() : '')
const EARLY = CUTS.filter((c) => (!C_ARG || c.n < C_ARG.n) && sentence(c))
/** The last such sentence, and the cut where its run of identical sentences starts. */
const LATE_SAY = EARLY[EARLY.length - 1]
const LATE_FROM = LATE_SAY && (() => { let i = CUTS.indexOf(LATE_SAY); while (i > 0 && sentence(CUTS[i - 1]) === sentence(LATE_SAY)) i--; return CUTS[i] })()
const COUNT_RX = /\b(?:once|twice|thrice|\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b/i
/** A cut's label on the chart: its answer token, or the sentence's last two words up to the count it states (“…appears once”); null when it states none. */
function says(c: Cut): string | null {
  const t = sentence(c)
  if (!t) return show(c.argmax).trim()
  const m = COUNT_RX.exec(t)
  return m ? '…' + t.slice(0, m.index + m[0].length).split(' ').slice(-2).join(' ') : null
}
/** The first cut where P(right) falls 5 points or more below the cut before: the curve does not only rise. */
const DROP = CUTS.findIndex((c, i) => i > 0 && CUTS[i - 1].rightP - c.rightP >= 0.05)
const BEST = CUTS.reduce<Cut | undefined>((b, c) => (b && b.rightP >= c.rightP ? b : c), undefined)
const AT0 = CUTS.find((c) => c.n === 0)
/** The same cuts with the report’s “</think>.”: where the first token differs, and how far P(right) moves. */
const ALT = D.budget.alt
const ALT_PAIRS = ALT.cuts.flatMap((a) => { const c = CUTS.find((x) => x.n === a.n); return c ? [{ a, c }] : [] })
const ALT_ARG = ALT_PAIRS.filter(({ a, c }) => a.argmax !== c.argmax).length
const ALT_GAP = ALT_PAIRS.reduce((m, { a, c }) => Math.max(m, Math.abs(a.rightP - c.rightP)), 0)
/** How the stop string used differs from the report's: a blank line before it, the “.” the report writes after </think> left out. */
const STOP = D.budget.stop
const STOP_NOTE = (() => {
  const lead = /^\n\n/.test(STOP), dot = /<\/think>\./.test(STOP)
  if (lead && !dot) return 'from the Qwen3 technical report, after a blank line and without the “.” the report writes after </think>'
  if (lead) return 'from the Qwen3 technical report, after a blank line'
  if (!dot) return 'from the Qwen3 technical report, without the “.” the report writes after </think>'
  return 'from the Qwen3 technical report'
})()
/** Where P(right) differs most between the two stop strings, and which way. */
const ALT_AT = ALT_PAIRS.reduce<(typeof ALT_PAIRS)[number] | undefined>((m, x) => (m && Math.abs(m.a.rightP - m.c.rightP) >= Math.abs(x.a.rightP - x.c.rightP) ? m : x), undefined)

/* ---------- cost ---------- */
const CF = D.config, KV = CF.layers * 2 * CF.kvHeads * CF.headDim * CF.bytes
const CTX_OFF = OFF.promptTokens + OFF.tokens, CTX_ON = ON.promptTokens + N
const kib = (b: number) => `${+(b / 1024).toFixed(1)} KiB`
const bytes = (b: number) => (b < 1024 ** 2 ? kib(b) : `${(b / 1024 ** 2).toFixed(1)} MiB`)
/** The seeded runs; with none in the file yet, the run above is the one. */
const SAMPLES = D.samples.length ? D.samples : [{ seed: ON.seed, tokens: N, thought: THOUGHT, answer: ON.answer, capped: false }]
const LENS = SAMPLES.flatMap((s) => (s.thought === null ? [] : [s.thought]))
/** A run's bar: its thought, or the cap when it was cut off, or all it wrote. */
const barOf = (s: (typeof SAMPLES)[number]) => s.thought ?? (s.capped ? D.cap : s.tokens)
const LEN_MIN = LENS.length ? Math.min(...LENS) : 0, LEN_MAX = LENS.length ? Math.max(...LENS) : 0
const RIGHTS = SAMPLES.filter((s) => s.answer?.trim() === R).length
const ALL_TOKENS = SAMPLES.reduce((a, s) => a + s.tokens, 0)
/** The vote over the runs' answers (self-consistency): the most common answer, a tie, or none when no run answered. */
const VOTE = (() => {
  const n = new Map<string, number>()
  for (const s of SAMPLES) if (s.answer !== null) n.set(s.answer.trim(), (n.get(s.answer.trim()) ?? 0) + 1)
  let answer = '', k = 0
  for (const [a, c] of n) if (c > k) { answer = a; k = c }
  return { answer, k, tie: [...n.values()].filter((c) => c === k).length > 1, majority: k * 2 > SAMPLES.length }
})()

/* ---------- captions ---------- */
const COMPARE: Record<string, [string, string]> = {
  direct: ['the same question without “Reply with just the number”', 'agents/tool-calling?phase=why'],
  think: ['the chat template with thinking off', 'agents/in-context?phase=instruct'],
  trace: ['sampling with temperature, top-k and top-p', 'anatomy/unembed?phase=sample'],
  budget: ['a program editing the model’s text: stop, run, append', 'agents/react?phase=observe'],
  cost: ['how big the KV cache gets', 'serving/kv-cache?phase=size'],
  origin: ['fine-tuning on answers, as off-policy distillation does', 'training/sft?phase=grade'],
}

const BF = 'Budget forcing keeps the first n tokens of the thought, appends a stop-thinking instruction adapted from Qwen3’s technical report and reads the first answer token.'
const budgetCap = (): [string, string] => {
  if (!FIRST_CUT || !LAST_CUT || !BEST) return [`${BF} There are no cuts in this data file yet.`, 'no cuts yet']
  const s0 = sentence(FIRST_CUT)
  const early = !s0
    ? ` At n = ${FIRST_CUT.n} the answer is “${show(FIRST_CUT.argmax)}”, with P(${R}) = ${pp(FIRST_CUT.rightP)}.`
    : LATE_SAY && LATE_FROM && sentence(LATE_SAY) !== s0
      ? ` Cut at n = ${FIRST_CUT.n}, it does not give the number but starts a sentence: “${s0}…”; from the cut at n = ${LATE_FROM.n} on, it starts “${sentence(LATE_SAY)}…”.`
      : ` Cut at n = ${FIRST_CUT.n}, it does not give the number but starts a sentence: “${s0}…”.`
  const drop = DROP > 0 ? ` P(${R}) does not only rise: ${pp(CUTS[DROP - 1].rightP)} at n = ${CUTS[DROP - 1].n}, ${pp(CUTS[DROP].rightP)} at n = ${CUTS[DROP].n}.` : ''
  if (!C_ARG) return [`${BF}${early}${drop} At none of the cuts tried does it answer “${R}” first; P(${R}) is highest at n = ${BEST.n}, with ${pp(BEST.rightP)}.`, `“${R}” never first · max P(${R}) = ${pp(BEST.rightP)} at n = ${BEST.n}`]
  const late = C99
    ? ` Among the cuts tried, it first answers “${R}” at n = ${C_ARG.n}, after “${before(C_ARG.n)}”, and P(${R}) first goes above 99% at n = ${C99.n}, after “${before(C99.n)}”.`
    : ` Among the cuts tried, it first answers “${R}” at n = ${C_ARG.n}, after “${before(C_ARG.n)}”; with the whole thought P(${R}) is ${pp(LAST_CUT.rightP)}.`
  return [`${BF}${early}${drop}${late}`, C99 ? `first “${R}” at n = ${C_ARG.n} · P(${R}) > 99% at n = ${C99.n}` : `first “${R}” at n = ${C_ARG.n} · P(${R}) = ${pp(LAST_CUT.rightP)} at n = ${LAST_CUT.n}`]
}

const WIDER = 'test-time compute spent wider instead of longer.'
function seedLens() {
  const n = SAMPLES.length
  if (!LENS.length) return ` Over ${n} seeds no thought finished within ${D.cap} tokens`
  if (LENS.length === 1) return ` Over ${n} seeds one thought finished, in ${LENS[0]} tokens`
  return LEN_MIN < LEN_MAX ? ` Over ${n} seeds the finished thoughts took ${LEN_MIN} to ${LEN_MAX} tokens` : ` Over ${n} seeds the finished thoughts took ${LEN_MIN} tokens each`
}
function voteSay() {
  const all = ALL_TOKENS.toLocaleString('en-US')
  if (!VOTE.k) return ` No run gave an answer to vote on, for ${all} tokens in all.`
  if (VOTE.tie) return VOTE.k === 1 ? ` A vote over all of them (self-consistency) is a tie, one run each, for ${all} tokens in all: ${WIDER}` : ` A vote over all of them (self-consistency) is a tie, ${VOTE.k} runs each, for ${all} tokens in all: ${WIDER}`
  if (VOTE.majority) return ` A majority vote over all of them (self-consistency) says “${VOTE.answer}” for ${all} tokens in all: ${WIDER}`
  return ` A vote over all of them (self-consistency) picks the most common answer, “${VOTE.answer}”, from ${VOTE.k} of ${SAMPLES.length} runs, for ${all} tokens in all: ${WIDER}`
}
/** The vote, as one line under the seeds' chart. */
function voteLine() {
  const all = ALL_TOKENS.toLocaleString('en-US'), n = SAMPLES.length
  if (!VOTE.k) return `no answers to vote on · ${all} tokens in all`
  if (VOTE.tie) return VOTE.k === 1 ? `vote tied, one run each · ${all} tokens in all` : `vote tied, ${VOTE.k} runs each · ${all} tokens in all`
  return VOTE.majority ? `majority vote: “${VOTE.answer}”, ${VOTE.k} of ${n} runs · ${all} tokens in all` : `most common: “${VOTE.answer}”, ${VOTE.k} of ${n} runs · ${all} tokens in all`
}

const COST = `Tokens written: ${OFF.tokens} with thinking off, ${N} with thinking on. Thinking tokens are generated and billed like any output tokens, one decode step each, and each keeps ${kib(KV)} of keys and values in the KV cache: ${bytes(CTX_OFF * KV)} against ${bytes(CTX_ON * KV)} by the end.`

const CAPS: Record<string, [string, string]> = {
  direct: [
    `With thinking off, the chat template ends with an empty think block, so the first token ${MODEL} writes is its answer: “${OFF.answer}”, at ${pct(OFF_TOP[1])}. The right answer, “${R}”, is at rank ${OFF.rightRank} with ${pp(OFF.rightP)}. ` +
      (OFF.rightSampled === 0
        ? `With the checkpoint’s own sampling settings its probability is ${OFF.rightSampled}: it is filtered out, so sampling more often would not help.`
        : `With the checkpoint’s own sampling settings its probability is ${pp(OFF.rightSampled)}, about 1 sample in ${Math.round(1 / OFF.rightSampled).toLocaleString('en-US')}.`) +
      ` On the Tool Calling page, without “${EXTRA}”, the same model spelled the word out and still answered ${PLAIN_ANSWER}; here it has to commit in one token.`,
    `greedy: ${OFF.answer} (${pct(OFF_TOP[1])}) · P(${R}) = ${pp(OFF.rightP)}`,
  ],
  think: [`With thinking on, the template stops at <|im_start|>assistant: the empty block is not prefilled, and nothing else changes. So the model opens <think> itself and writes a chain of thought, ${THOUGHT} tokens, each sampled at temperature ${SM.temperature}, top-k ${SM.topK} and top-p ${SM.topP} (seed ${ON.seed}). Then it writes </think> and answers “${ON.answer}”, at ${pct(ON.answerP)}.`, `${THOUGHT} thought tokens, then “${ON.answer}” at ${pct(ON.answerP)}`],
  trace: [`The whole thought, each token shaded by the probability the model gave it: the stronger the shading, the less likely. It spells the word out (“${SPELL}”), numbers the letters and re-checks ${WAITS.length} times with “Wait”${ALWAYS_RIGHT ? ', though it never wrote a wrong count' : ''}. ${FORKS.size ? `At ${FORKS.size} tokens (outlined) the sampler did not take the top choice.` : 'The sampler took the top choice at every token.'} Every token is still one next-token sample: a reasoning model’s thinking is text it reads back.`, `${THOUGHT} tokens · ${WAITS.length} re-checks · ${FORKS.size} forks`],
  budget: budgetCap(),
  cost: [
    COST + (SAMPLES.length > 1 ? `${seedLens()}, and ${RIGHTS} of ${SAMPLES.length} runs answered “${R}”.${voteSay()}` : ' Another seed would think for longer or shorter, and sampling several runs to take a majority vote (self-consistency) multiplies the cost again: test-time compute spent wider instead of longer.'),
    `${OFF.tokens} vs ${N} tokens · ${kib(KV)} of KV cache each`,
  ],
  origin: ['Qwen3’s flagship models learned to think in four post-training stages: Long-CoT Cold Start, Reasoning RL (GRPO on 3,995 query–verifier pairs), Thinking Mode Fusion and General RL. Fusion trains one model for both modes, switched by a flag in the prompt; its non-thinking samples “retain an empty thinking block”, which is why the prefilled empty block turns thinking off. Qwen3-1.7B was not trained this way: it was distilled from the larger models, off-policy and then on-policy, for 1/10 of the GPU hours.', 'flagships: 4 stages · 1.7B: distilled'],
}

const HINT = `Real runs of ${MODEL}: every token, probability and cut shown comes from them.`

export function mountReasoning(root: HTMLElement, nav: Nav): () => void {
  return mountExhibit(root, nav, {
    frame: {
      formulaHint: HINT,
      eyebrow: 'Agents · Reasoning',
      title: 'Reasoning Models',
      subtitle: 'think → answer',
      specs: [
        { label: 'model', value: MODEL },
        { label: 'thinking off', value: 'greedy', real: `answer ${OFF.answer}`, realLabel: '' },
        { label: 'thinking on', value: `T ${SM.temperature} · top-k ${SM.topK} · top-p ${SM.topP}`, real: `seed ${ON.seed}`, realLabel: '' },
        { label: 'thought', value: `${THOUGHT} tokens`, real: `answer ${ON.answer}`, realLabel: '' },
      ],
    },
    size: [1040, 480],
    aria: `Reasoning models: Qwen3-1.7B with thinking off answers how many r’s are in strawberry at once and gets it wrong; with thinking on it writes a few hundred tokens of thought, spelling and numbering the letters and re-checking, then answers “${ON.answer}”; the thought shaded by each token’s probability; the answer when the thought is cut short; the extra tokens and KV cache it costs; and how Qwen3 was trained to think.`,
    phases: PHASES, learn: 'reasoning', tokens: words(['<think>', '</think>', R]), compare: COMPARE, compareLabel: 'Related', caps: CAPS,
    still: ['trace', 9],
    hints: {
      direct: HINT, think: HINT, cost: HINT,
      trace: !MARKED.length ? HINT : MARKED.every((i) => TOPS.has(i)) ? 'Hover a “Wait” or an outlined token to see the five tokens it was drawn from.' : 'Hover a “Wait” or an outlined token to see its probability, and the five tokens it was drawn from where the run recorded them.',
      budget: CUTS.length ? 'Hover the chart to see the answer at each cut.' : HINT,
      origin: 'Facts and quotes from the Qwen3 Technical Report (arXiv 2505.09388).',
    },
    scenes,
  })
}

function scenes({ stage, mk, k }: Env) {
  const { title, caption, arrow } = k
  const pad = 36, top = 56, f11 = F.mono(11), rowH = 19, colW = 300
  let mouse: [number, number] | null = null
  stage.canvas.addEventListener('pointermove', (e) => { mouse = stage.local(e) as [number, number] })
  stage.canvas.addEventListener('pointerleave', () => { mouse = null })

  /** Lines of a context with who wrote them, as on the other Agents pages. Returns the y after. */
  function block(items: { text: string; who: Who; strong?: boolean }[], x: number, y: number, w: number, a: number) {
    for (const it of items) {
      const y0 = y
      for (const l of wrap(it.text, w - 18, f11)) { runs([[l, it.who === 'model' ? C.ink : C.ink2]], x + 14, y + rowH / 2, a, it.strong ? F.mono(11, 600) : f11); y += rowH }
      whoBar(it.who, x, y0 + 3, y - 3, a)
    }
    return y
  }
  /** Our own text, translated, then wrapped to w: at spaces, or between any two characters in Chinese. Returns the y after. */
  function para(s: string, x: number, y: number, w: number, a: number, col: RGB = C.mute, font = F.small, lh = 15) {
    if (a <= 0) return y
    ctx.font = font
    const out: string[] = []
    raw(() => {
      let line = ''
      for (const part of t(s).match(/[\u2e80-\u9fff\u3000-\u303f\uff00-\uffef]|[^\s\u2e80-\u9fff\u3000-\u303f\uff00-\uffef]+|\s+/g) ?? []) {
        const next = line + part
        if (line.trim() && ctx.measureText(next.trimEnd()).width > w) { out.push(line.trimEnd()); line = part.trimStart() } else line = next
      }
      if (line.trim()) out.push(line.trimEnd())
    })
    for (const l of out) { runs([[l, col]], x, y, a, font); y += lh }
    return y
  }
  /** Width of model text in a font, untranslated. */
  const textW = (s: string, font: string) => { ctx.font = font; return raw(() => ctx.measureText(s).width) }

  /* ---------- the thought, laid out once per width: words kept whole, newlines as ↵ ---------- */
  type Slot = { i: number; x: number; row: number; w: number; lead: number; s: string }
  let lay: { w: number; fonts: boolean; slots: Slot[]; rows: number } = { w: -1, fonts: false, slots: [], rows: 0 }
  /** Measured with the fallback font until the page's mono font has loaded; then laid out again. */
  let fontsIn = false
  const fontsReady = () => fontsIn || (fontsIn = document.fonts.check(f11))
  const special = (s: string | undefined) => s !== undefined && /^<\/?think>$/.test(s)
  function layout(w: number) {
    const fonts = fontsReady()
    if (lay.w === w && lay.fonts === fonts) return lay
    const slots: Slot[] = []
    ctx.font = f11
    raw(() => {
      const width = (s: string) => ctx.measureText(s).width
      // a word starts at a space or a newline, after a newline, and at a special token
      const groups: number[][] = []
      P.forEach((s, i) => {
        const prev = i > 0 ? P[i - 1] : undefined
        if (!groups.length || /^\s/.test(s) || (prev !== undefined && /\n$/.test(prev)) || special(s) || special(prev)) groups.push([i])
        else groups[groups.length - 1].push(i)
      })
      let x = 0, row = 0
      for (const g of groups) {
        const gw = g.reduce((a, i, j) => a + width(j === 0 && x === 0 ? show(P[i]).replace(/^ +/, '') : show(P[i])), 0)
        if (x > 0 && x + gw > w) { row++; x = 0 }
        for (const i of g) {
          let s = show(P[i])
          if (x > 0 && x + width(s) > w) { row++; x = 0 }
          if (x === 0) s = s.replace(/^ +/, '')
          const sw = width(s)
          slots.push({ i, x, row, w: sw, lead: sw - width(s.replace(/^ +/, '')), s })
          x += sw
        }
      }
    })
    lay = { w, fonts, slots, rows: slots.length ? slots[slots.length - 1].row + 1 : 0 }
    return lay
  }
  /** Row height that fits the laid-out thought into h. */
  const lineH = (w: number, h: number) => Math.min(rowH, h / Math.max(1, layout(w).rows))
  /** The marked token (a re-check or a fork) or the token with a top 5 under the pointer, or −1. */
  function hitTrace(x0: number, y0: number, w: number, h: number) {
    if (!mouse) return -1
    const L = layout(w), lh = lineH(w, h)
    const sl = L.slots.find((s) => (TOPS.has(s.i) || IS_WAIT.has(s.i) || FORKS.has(s.i)) && mouse![0] >= x0 + s.x + s.lead - 2 && mouse![0] <= x0 + s.x + s.w + 2 && Math.abs(mouse![1] - (y0 + s.row * lh + lh / 2)) <= lh / 2)
    return sl ? sl.i : -1
  }
  /**
   * The model's output from <think> to the answer, the first `upto` tokens of it. `shade` (0–1) fills each thought
   * token by how unlikely it was; `focus` outlines one token.
   */
  function drawTrace(x0: number, y0: number, w: number, h: number, upto: number, shade: number, focus = -1) {
    const L = layout(w), lh = lineH(w, h)
    noLigatures(true)
    ctx.textAlign = 'left'; ctx.textBaseline = 'middle'
    let font = ''
    raw(() => {
      for (const sl of L.slots) {
        if (sl.i >= upto) break
        const x = x0 + sl.x, y = y0 + sl.row * lh + lh / 2, i = sl.i, p = pAt(i), th = inThought(i), bx = x + sl.lead, bw = sl.w - sl.lead
        if (shade > 0 && th) { ctx.fillStyle = rgba(C.ink, (0.03 + 0.4 * (1 - p)) * shade); ctx.fillRect(bx, y - lh / 2 + 2, bw, lh - 4) }
        if (shade > 0 && FORKS.has(i)) { ctx.strokeStyle = rgba(C.ink, 0.85 * shade); ctx.lineWidth = 1; ctx.strokeRect(bx - 0.5, y - lh / 2 + 1.5, bw + 1, lh - 3) }
        if (shade > 0 && IS_WAIT.has(i)) { ctx.fillStyle = rgba(C.ink, shade); ctx.fillRect(bx, y + lh / 2 - 2, bw, 2) }
        if (i === focus) { ctx.strokeStyle = rgba(C.ink, 1); ctx.lineWidth = 1.5; ctx.strokeRect(bx - 2, y - lh / 2 + 0.5, bw + 4, lh - 1) }
        const strong = !th || (shade > 0 && (IS_WAIT.has(i) || p < 0.5))
        const f = strong ? F.mono(11, 600) : f11
        if (f !== font) { ctx.font = f; font = f }
        ctx.fillStyle = rgba(!th ? C.ink : shade > 0 ? (p < 0.5 ? C.ink : C.ink2) : i === upto - 1 ? C.ink : C.ink2, 1)
        ctx.fillText(sl.s, x, y + 0.5)
      }
    })
    noLigatures(false)
    // the cursor after the last token written
    const last = L.slots.filter((s) => s.i < upto).pop()
    if (last && upto < N && shade === 0) { ctx.fillStyle = rgba(C.ink, 0.7); ctx.fillRect(x0 + last.x + last.w + 1, y0 + last.row * lh + lh / 2 + 5, 7, 2) }
  }
  /** The prompt's lines, the assistant's turn bold. */
  const promptItems = (lines: string[]) => lines.map((l) => ({ text: l, who: 'prompt' as Who, strong: l === '<|im_start|>assistant' }))

  /* ---------- 1: thinking off ---------- */
  function sceneDirect(p: number) {
    const { W } = stage, x = pad, w = 560, y0 = top + 26
    title(`prompt, thinking off · ${OFF.promptTokens} tokens`, x, y0 - 14, 1)
    let y = block(promptItems(OFF_LINES), x, y0, w, 1)
    // the empty think block the template adds, then the model's one token
    const ba = eout(clamp((p - 0.03) / 0.1)), yb = y, tail = show(OFF_TAIL)
    y = block([{ text: tail, who: 'tool', strong: true }], x, y, w, ba)
    caption('prefilled by the template: an empty thought', x + 14 + textW(tail, F.mono(11, 600)) + 16, yb + rowH / 2 + 4, ba, C.ink2, 'left')
    const aa = eout(clamp((p - 0.14) / 0.1))
    y = block([{ text: OFF.answer, who: 'model', strong: true }], x, y, w, aa)
    caption('the model answers at once', x + 14 + textW(OFF.answer, F.mono(11, 600)) + 16, y - rowH / 2 + 4, aa, C.ink2, 'left')
    // Tool Calling's run of the same question, without the instruction to reply with the number alone
    const ta = eout(clamp((p - 0.6) / 0.12)), yt = y + 46
    title(`on the Tool Calling page · no tools · ${TC.plain.tokens} tokens`, x, yt - 14, ta)
    const items: { text: string; who: Who; strong?: boolean }[] = [{ text: TC.question, who: 'prompt' }]
    PLAIN_SHOW.forEach((l, i) => { if (i) items.push({ text: '…', who: 'model' }); items.push({ text: l, who: 'model', strong: i === PLAIN_SHOW.length - 1 }) })
    y = block(items, x, yt, w, ta)
    authorKey(x + w, y + 30, Math.min(aa, 1), ['prompt', 'tool', 'model'])
    // the first answer token's distribution
    const xD = pad + 620, wD = W - pad - xD, da = eout(clamp((p - 0.2) / 0.12))
    title('first answer token', xD, y0 - 14, da)
    distRows(OFF_ROWS, xD, y0 + 12, wD, da, { mark: (r, i) => i === 0 || r.text === R, labelW: 70, tag: (r) => (r.text === R ? `right answer · rank ${OFF.rightRank} · ${pp(r.p)}` : undefined) })
    const ys = y0 + 12 + OFF_ROWS.length * 24 + 26, sa = eout(clamp((p - 0.38) / 0.12))
    title('with the checkpoint’s sampling settings', xD, ys, sa)
    caption(`temperature ${SM.temperature} · top-k ${SM.topK} · top-p ${SM.topP}`, xD, ys + 22, sa, C.ink2, 'left')
    ctx.font = F.mono(13, 600); ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic'; ctx.fillStyle = rgba(C.ink, sa)
    ctx.fillText(`P(${R}) = ${pp(OFF.rightSampled)}`, xD, ys + 50)
    if (OFF.rightSampled === 0) caption('filtered out: no number of samples finds it', xD, ys + 72, sa, C.mute, 'left')
    mk.formula = { segs: [[`P( “${OFF_TOP[0]}” )`, C.ink2], [' = ', C.mute], [pct(OFF_TOP[1]), C.ink], ['   ·   ', C.mute], [`P( “${R}” )`, C.ink2], [' = ', C.mute], [pp(OFF.rightP), C.ink], [`   ranked ${OFF.rightRank}`, C.mute]], note: 'The empty think block is part of the prompt, so the very next token is the answer: one forward pass decides it, and greedy decoding takes the top token.' }
  }

  /* ---------- 2: thinking on, token by token ---------- */
  function sceneThink(p: number) {
    const { W, H } = stage, xR = W - pad - colW, wL = xR - 40 - pad, y0 = top + 26
    const upto = p < 0.03 ? 0 : Math.min(N, Math.ceil(clamp((p - 0.03) / 0.77) * N))
    const kt = clamp(upto - ON.open - 1, 0, THOUGHT)
    title(`${MODEL} writes, thinking on`, pad, y0 - 14, 1)
    drawTrace(pad, y0, wL, H - y0 - 30, upto, 0)
    // the prompt, which simply stops earlier
    title(`prompt · ${ON.promptTokens} tokens`, xR, y0 - 14, 1)
    let y = block(promptItems(ON_LINES), xR, y0, colW, 1)
    y = para('The template stops here: no empty think block, so the model writes <think> itself.', xR + 14, y + 12, colW - 14, 1, C.ink2)
    // the running count
    title('thought tokens', xR, y + 34, 1)
    ctx.font = F.mono(28, 600); ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic'; ctx.fillStyle = rgba(C.ink, 1)
    ctx.fillText(String(kt), xR, y + 70)
    ctx.fillStyle = rgba(C.ink, 0.07); ctx.fillRect(xR, y + 82, colW, 4)
    ctx.fillStyle = rgba(C.ink, 0.6); ctx.fillRect(xR, y + 82, colW * (THOUGHT ? kt / THOUGHT : 0), 4)
    // the answer
    const aa = upto > ON.close + 1 ? eout(clamp((p - 0.8) / 0.08)) : 0, ya = y + 124
    title('answer', xR, ya, aa)
    ctx.font = F.mono(22, 600); ctx.fillStyle = rgba(C.ink, aa); raw(() => ctx.fillText(ON.answer, xR, ya + 30))
    caption(`P(“${ANS_TOK}”) = ${pct(ON.answerP)}`, xR + 14 + textW(ON.answer, F.mono(22, 600)), ya + 26, aa, C.ink2, 'left')
    caption(`thinking off answered “${OFF.answer}” at once`, xR, ya + 56, aa, C.mute, 'left')
    mk.formula = upto > ON.close
      ? { segs: [['P( “' + ANS_TOK + '” | thought )', C.ink2], [' = ', C.mute], [pct(ON.answerP), C.ink], ['   ·   ', C.mute], [`${THOUGHT} thought tokens`, C.ink2]], note: 'The same weights and the same question as before. The thought is now part of the context the answer is predicted from.' }
      : { segs: [['thought tokens so far', C.ink2], [' = ', C.mute], [String(kt), C.ink]], note: `Each token is drawn from the next-token distribution at temperature ${SM.temperature}, kept to the top ${SM.topK} and to the top ${pct(SM.topP)} of the probability, then appended and read back.` }
  }

  /* ---------- 3: the whole thought, shaded by probability ---------- */
  function sceneTrace(p: number) {
    const { W, H } = stage, xR = W - pad - colW, wL = xR - 40 - pad, y0 = top + 26
    const sa = eout(clamp((p - 0.03) / 0.2))
    title(`the thought · ${THOUGHT} tokens, shaded by probability`, pad, y0 - 14, 1)
    const hov = hitTrace(pad, y0, wL, H - y0 - 30), fi = hov >= 0 ? hov : p > 0.3 ? FOCUS : -1
    drawTrace(pad, y0, wL, H - y0 - 30, N, sa, fi)
    if (hov >= 0) stage.canvas.style.cursor = 'pointer'
    // legend
    const la = sa
    title('shading: the probability of each token', xR, y0 - 14, la)
    const sw = 40
    ;[1, 0.75, 0.5, 0.25, 0].forEach((v, i) => {
      const x = xR + i * (sw + 6)
      ctx.fillStyle = rgba(C.ink, (0.03 + 0.4 * (1 - v)) * la); ctx.fillRect(x, y0, sw, 14)
      ctx.font = F.mono(10.5); ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ctx.fillStyle = rgba(C.mute, la); ctx.fillText(v === 1 ? '1' : v === 0 ? '0' : String(v).replace(/^0/, ''), x + sw / 2, y0 + 18)
    })
    let y = y0 + 50
    ctx.strokeStyle = rgba(C.ink, 0.85 * la); ctx.lineWidth = 1; ctx.strokeRect(xR + 0.5, y - 6.5, 22, 13)
    caption('outlined: a fork, not the top choice', xR + 32, y + 4, la, C.ink2, 'left')
    y += 20
    ctx.fillStyle = rgba(C.ink, la); ctx.fillRect(xR, y + 4, 22, 2)
    caption('underlined: “Wait”, a re-check', xR + 32, y + 4, la, C.ink2, 'left')
    // counts
    const ca = eout(clamp((p - 0.15) / 0.12))
    y += 32
    caption(`${LOW} of ${THOUGHT} tokens under 50%`, xR, y, ca, C.ink, 'left')
    caption(`${FORKS.size} forks · ${WAITS.length} re-checks`, xR, y + 18, ca, C.ink, 'left')
    // the five tokens one position was drawn from
    const top5 = fi >= 0 ? TOPS.get(fi) : undefined, yt = y + 56
    if (top5) {
      const ta = hov >= 0 ? 1 : eout(clamp((p - 0.3) / 0.1)), rows = withPicked(top5, fi)
      title(`top 5 at token ${fi}`, xR, yt, ta)
      runs([[before(fi - ON.open - 1, 30) + ' ', C.mute], [show(P[fi]), C.ink]], xR, yt + 14, ta, F.small)
      distRows(rows, xR, yt + 38, colW, ta, { mark: (r) => r.text === P[fi], labelW: 90, rowH: 22 })
      caption(FORKS.has(fi) ? 'drawn: not the top choice' : 'drawn: the top choice', xR, yt + 38 + rows.length * 22 + 6, ta, C.mute, 'left')
    }
    else if (hov >= 0) {
      title(`top 5 at token ${fi}`, xR, yt, 1)
      runs([[before(fi - ON.open - 1, 30) + ' ', C.mute], [show(P[fi]), C.ink]], xR, yt + 14, 1, F.small)
      caption('no top 5 recorded for this token', xR, yt + 44, 1, C.mute, 'left')
    }
    if (top5) {
      const pk = pAt(fi), t0 = top5[0]
      mk.formula = { segs: [[`p( “${show(P[fi])}” )`, C.ink2], [' = ', C.mute], [pct(pk), C.ink], ['   ·   top: ', C.mute], [`“${show(t0?.[0] ?? '')}”`, C.ink2], [' ', C.mute], [pct(t0?.[1] ?? 0), C.ink]], note: FORKS.has(fi) ? `At token ${fi} the sampler drew “${show(P[fi])}”, though “${show(t0?.[0] ?? '')}” was likelier. One draw from five or so options decided what the model went on to read.` : `At token ${fi}, “${show(P[fi])}” was the top choice. Each token is one draw from such a list; the thought is text the model then reads back.` }
    } else if (hov >= 0) mk.formula = { segs: [[`p( “${show(P[fi])}” )`, C.ink2], [' = ', C.mute], [pct(pAt(fi)), C.ink]], note: 'No top 5 was recorded for this token; the shading still shows its probability.' }
    else mk.formula = { segs: [['thought', C.ink2], [' = ', C.mute], [`${THOUGHT} next-token samples`, C.ink]], note: 'Each token is still one sample from the next-token distribution; the thought is text the model reads back as context, like any prompt.' }
  }

  /* ---------- 4: budget forcing ---------- */
  function sceneBudget(p: number) {
    const { W, H } = stage, xR = W - pad - colW, x0 = pad + 50, x1 = xR - 56, y0 = top + 44, y1 = H - 128
    const X = (n: number) => lerp(x0, x1, n / NMAX), Y = (v: number) => lerp(y1, y0, v)
    title(`P(${R}) when the thought is cut after n tokens`, pad, top + 12, 1)
    // axes, the 50% line, ticks
    ctx.strokeStyle = rgba(C.faint, 1); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x0, y1); ctx.lineTo(x1, y1); ctx.stroke()
    ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(x0, Y(0.5)); ctx.lineTo(x1, Y(0.5)); ctx.stroke(); ctx.setLineDash([])
    ctx.font = F.mono(10.5); ctx.fillStyle = rgba(C.mute, 1); ctx.textAlign = 'right'; ctx.textBaseline = 'middle'
    for (const v of [0, 0.5, 1]) ctx.fillText(`${v * 100}%`, x0 - 8, Y(v))
    const step = NMAX > 250 ? 100 : NMAX > 100 ? 50 : 20
    ctx.textAlign = 'center'; ctx.textBaseline = 'top'
    for (let n = 0; n <= NMAX; n += step) ctx.fillText(String(n), X(n), y1 + 6)
    ctx.textAlign = 'right'; ctx.textBaseline = 'alphabetic'; ctx.fillText('thought tokens kept, n', x1, y1 + 34)
    // where the thought says "Wait"
    ctx.setLineDash([2, 4]); ctx.strokeStyle = rgba(C.faint, 1)
    for (const i of WAITS) { const x = X(i - ON.open); ctx.beginPath(); ctx.moveTo(x, y0 - 4); ctx.lineTo(x, y1); ctx.stroke() }
    ctx.setLineDash([])
    ctx.font = F.mono(10.5); ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic'; ctx.fillStyle = rgba(C.mute, 1)
    raw(() => { for (const i of WAITS) ctx.fillText(P[i].trim(), X(i - ON.open), y0 - 8) })
    // thinking off, for comparison: a hollow diamond at n = 0
    const dx = x0, dy = Y(OFF.rightP)
    ctx.strokeStyle = rgba(C.ink, 0.9); ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(dx, dy - 7); ctx.lineTo(dx + 7, dy); ctx.lineTo(dx, dy + 7); ctx.lineTo(dx - 7, dy); ctx.closePath(); ctx.stroke()
    if (!CUTS.length) {
      caption('no cuts in this data file yet', (x0 + x1) / 2, Y(0.75), 1, C.mute)
      caption(`◇ thinking off: “${OFF.answer}”, P(${R}) = ${pp(OFF.rightP)}`, x0, y1 + 58, 1, C.ink2, 'left')
      title('Qwen3’s stop-thinking instruction', xR, top + 12, 1)
      para(STOP_NOTE, xR, block([{ text: show(STOP), who: 'tool' }], xR, top + 26, colW, 1) + 14, colW, 1)
      mk.formula = { segs: [['thought[:n]', C.ink2], [' + ', C.mute], ['stop string', C.ink], [' → ', C.mute], ['answer', C.ink2]], note: 'The stop string is adapted from Qwen3’s technical report.' }
      return
    }
    // the cuts, revealed left to right
    const shown = p < 0.05 ? 0 : Math.min(CUTS.length, Math.ceil(clamp((p - 0.05) / 0.6) * CUTS.length))
    const vis = CUTS.slice(0, shown)
    ctx.strokeStyle = rgba(C.ink2, 0.6); ctx.lineWidth = 1.2; ctx.beginPath()
    vis.forEach((c, i) => (i ? ctx.lineTo(X(c.n), Y(c.rightP)) : ctx.moveTo(X(c.n), Y(c.rightP))))
    ctx.stroke()
    // hover: the nearest cut
    let hov: Cut | undefined
    if (mouse && mouse[0] > x0 - 16 && mouse[0] < x1 + 16 && mouse[1] > y0 - 20 && mouse[1] < y1 + 20) {
      let best = 24
      for (const c of vis) { const d = Math.abs(X(c.n) - mouse[0]); if (d < best) { best = d; hov = c } }
    }
    if (hov) stage.canvas.style.cursor = 'pointer'
    const focus = hov ?? (p > 0.7 ? C_ARG ?? LAST_CUT : vis[vis.length - 1])
    if (focus) { ctx.strokeStyle = rgba(C.ink, 0.3); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X(focus.n), y0); ctx.lineTo(X(focus.n), y1); ctx.stroke() }
    noLigatures(true)
    // what it says, where that changes: the answer token, or the count its sentence states; labels never overlap
    let said: string | null = null, lastR = -Infinity
    vis.forEach((c) => {
      const x = X(c.n), y = Y(c.rightP), right = isRight(c)
      ctx.beginPath(); ctx.arc(x, y, c === focus ? 5 : 3.5, 0, 7)
      if (right) { ctx.fillStyle = rgba(C.ink, 1); ctx.fill() } else { ctx.fillStyle = rgba(C.bg, 1); ctx.fill(); ctx.strokeStyle = rgba(C.ink, 1); ctx.lineWidth = 1.2; ctx.stroke() }
      const say = says(c)
      if (say === null || say === said) return
      said = say
      const label = `“${say}”`
      ctx.font = F.mono(11, 600)
      // centred on the point, else starting at it; skipped when neither clears the previous label
      const w = raw(() => ctx.measureText(label).width), left = [Math.max(x0 - 6, x - w / 2), x - 6].find((l) => l >= lastR + 10)
      if (left === undefined) return
      lastR = left + w
      ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic'; ctx.fillStyle = rgba(right ? C.ink : C.ink2, 1)
      raw(() => ctx.fillText(label, left, y < y0 + 30 ? y + 20 : y - 10))
    })
    noLigatures(false)
    // the same cuts with the report's “</think>.”
    for (const { a } of ALT_PAIRS.filter(({ a }) => vis.some((c) => c.n === a.n))) {
      const x = X(a.n), y = Y(a.rightP)
      ctx.strokeStyle = rgba(C.ink2, 0.9); ctx.lineWidth = 1; ctx.strokeRect(x - 3.5, y - 3.5, 7, 7)
    }
    // n = 0 against thinking off, under the chart
    const ka = eout(clamp((p - 0.1) / 0.1))
    let ky = y1 + 58
    if (AT0) { caption(`● n = 0, stop string only: “${sentence(AT0) ? sentence(AT0) + '…' : show(AT0.argmax)}”, P(${R}) = ${pp(AT0.rightP)}`, x0 - 40, ky, ka, C.ink2, 'left'); ky += 18 }
    caption(`◇ thinking off, empty block: “${OFF.answer}”, P(${R}) = ${pp(OFF.rightP)}`, x0 - 40, ky, ka, C.ink2, 'left')
    if (ALT_PAIRS.length) {
      const gap = ALT_GAP >= 0.1 && ALT_AT ? Math.round(ALT_GAP * 100) : 0
      caption(ALT_ARG
        ? `□ with the report’s “</think>.”: another first token at ${ALT_ARG} of ${ALT_PAIRS.length} cuts` + (gap ? `, P(${R}) up to ${gap} points apart` : '')
        : `□ with the report’s “</think>.”: the same first token at all ${ALT_PAIRS.length} cuts` + (gap && ALT_AT ? `, P(${R}) ${gap} points ${ALT_AT.a.rightP < ALT_AT.c.rightP ? 'lower' : 'higher'} at n = ${ALT_AT.a.n}` : ''), x0 - 40, ky + 18, ka, C.ink2, 'left')
    }
    // right: the stop string, then the focused cut's answer
    title('Qwen3’s stop-thinking instruction', xR, top + 12, 1)
    let y = para(STOP_NOTE, xR, block([{ text: show(STOP), who: 'tool' }], xR, top + 26, colW, 1) + 14, colW, 1)
    if (focus) {
      const yf = y + 30, rows = focus.top.some(([s]) => s === R) ? bars(focus.top) : [...bars(focus.top), { text: R, p: focus.rightP }]
      title(`answer after n = ${focus.n} thought tokens`, xR, yf, 1)
      distRows(rows, xR, yf + 22, colW, 1, { mark: (r) => r.text === R, labelW: 70, rowH: 22 })
      y = yf + 22 + rows.length * 22
      if (focus.text) {
        caption('greedy, it goes on:', xR, y + 4, 1, C.mute, 'left')
        const ls = wrap(focus.text.replace(/\s+/g, ' ').trim(), colW - 14, F.small).slice(0, 2)
        ls.forEach((l, i) => runs([[l + (i === 1 ? ' …' : ''), C.ink2]], xR + 14, y + 22 + i * 15, 1, F.small))
      }
      mk.formula = { segs: [[`n = ${focus.n}`, C.ink2], ['   answer ', C.mute], [`“${sentence(focus) ? sentence(focus) + '…' : show(focus.argmax)}”`, C.ink], ['   ·   ', C.mute], [`P( “${R}” )`, C.ink2], [' = ', C.mute], [pp(focus.rightP), C.ink]], note: focus.n === 0 ? 'Nothing of the thought kept: <think>, then the stop string at once.' : `The thought kept up to “${before(focus.n, 60)}”, then the stop string.` }
    } else mk.formula = { segs: [['thought[:n]', C.ink2], [' + ', C.mute], ['stop string', C.ink], [' → ', C.mute], ['answer', C.ink2]], note: 'The program cuts the thought, writes the stop string as if the model had, and lets the model answer.' }
  }

  /* ---------- 5: the cost ---------- */
  function sceneCost(p: number) {
    const { W, H } = stage, lx = pad + 104, bw = 220
    const bar = (label: string, v: number, max: number, val: string, y: number, a: number, strong: boolean) => {
      if (a <= 0) return
      ctx.font = F.small; ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; ctx.fillStyle = rgba(C.ink2, a); ctx.fillText(label, lx - 10, y)
      ctx.fillStyle = rgba(C.ink, 0.07 * a); ctx.fillRect(lx, y - 7, bw, 14)
      const w = Math.max(1.5, (bw * v) / Math.max(1, max))
      ctx.fillStyle = rgba(C.ink, (strong ? 0.8 : 0.45) * a); ctx.fillRect(lx, y - 7, w, 14)
      ctx.textAlign = 'left'; ctx.fillStyle = rgba(C.ink, a); ctx.fillText(val, lx + bw + 10, y)
    }
    const a1 = eout(clamp((p - 0.02) / 0.1)), a2 = eout(clamp((p - 0.18) / 0.1)), a3 = eout(clamp((p - 0.34) / 0.1))
    let y = top + 12
    title('tokens written', pad, y, a1)
    bar('thinking off', OFF.tokens, N, String(OFF.tokens), y + 24, a1, false)
    bar('thinking on', N, N, String(N), y + 48, a1, true)
    caption(`${THOUGHT} of them between <think> and </think>`, lx, y + 74, a1, C.mute, 'left')
    y += 104
    title('KV cache at the end', pad, y, a2)
    bar('thinking off', CTX_OFF, CTX_ON, `${bytes(CTX_OFF * KV)} · ${CTX_OFF} tokens`, y + 24, a2, false)
    bar('thinking on', CTX_ON, CTX_ON, `${bytes(CTX_ON * KV)} · ${CTX_ON} tokens`, y + 48, a2, true)
    caption(`${kib(KV)} per token of context`, lx, y + 74, a2, C.mute, 'left')
    y += 108
    title('every thought token is', pad, y, a3)
    y = para('one decode step: a full pass through the weights', pad + 14, y + 20, 440, a3, C.ink2)
    y = para('its keys and values, kept until the answer is done', pad + 14, y + 4, 440, a3, C.ink2)
    para('an output token on the bill', pad + 14, y + 4, 440, a3, C.ink2)
    // the same question, other seeds
    const xs = pad + 520, ws = W - pad - xs, sa = eout(clamp((p - 0.5) / 0.12)), n = SAMPLES.length
    const gy0 = top + 60, gy1 = H - 116, capped = SAMPLES.some((s) => s.capped)
    const ymax = Math.max(1, capped ? D.cap * 1.15 : Math.max(...SAMPLES.map(barOf), 1) * 1.15)
    const GY = (v: number) => lerp(gy1, gy0, Math.min(1, v / ymax))
    title(n > 1 ? `the same question, ${n} seeds · thought tokens` : 'the same question, one seed · thought tokens', xs, top + 12, sa)
    ctx.strokeStyle = rgba(C.faint, sa); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(xs, gy1); ctx.lineTo(xs + ws, gy1); ctx.stroke()
    const pitch = Math.min(56, ws / Math.max(1, n)), cw = Math.max(4, Math.min(32, pitch * 0.6))
    if (capped) {
      ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(xs, GY(D.cap)); ctx.lineTo(xs + ws, GY(D.cap)); ctx.stroke(); ctx.setLineDash([])
      // clear of the capped columns' labels: past the last column, else over the first when it is not capped, else under the line
      const lx = xs + pitch * n + 8
      if (lx + 120 <= xs + ws) caption(`cap: ${D.cap} tokens`, lx, GY(D.cap) - 6, sa, C.mute, 'left')
      else if (!SAMPLES[0]?.capped) caption(`cap: ${D.cap} tokens`, xs, GY(D.cap) - 6, sa, C.mute, 'left')
      else caption(`cap: ${D.cap} tokens`, xs + ws, GY(D.cap) + 16, sa, C.mute, 'right')
    }
    SAMPLES.forEach((s, i) => {
      const a = sa * eout(clamp((p - 0.52 - (i / Math.max(1, n)) * 0.25) / 0.06)), cx = xs + pitch * (i + 0.5)
      if (a <= 0) return
      const v = barOf(s), yTop = GY(v)
      ctx.fillStyle = rgba(C.ink, (s.seed === ON.seed ? 0.8 : 0.45) * a); ctx.fillRect(cx - cw / 2, yTop, cw, gy1 - yTop)
      if (s.capped) {
        ctx.save(); ctx.beginPath(); ctx.rect(cx - cw / 2, yTop, cw, gy1 - yTop); ctx.clip()
        ctx.strokeStyle = rgba(C.bg, 0.8 * a); ctx.lineWidth = 1; ctx.beginPath()
        for (let d = yTop - cw; d < gy1; d += 6) { ctx.moveTo(cx - cw / 2, d + cw); ctx.lineTo(cx + cw / 2, d) }
        ctx.stroke(); ctx.restore()
      }
      ctx.font = F.mono(10.5); ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic'
      if (s.capped) { ctx.fillStyle = rgba(C.mute, a); ctx.fillText('capped', cx, yTop - 6) }
      else if (pitch >= 26) { ctx.fillStyle = rgba(C.mute, a); ctx.fillText(String(v), cx, yTop - 6) }
      if (s.answer !== null) {
        noLigatures(true); ctx.font = F.mono(11, 600); ctx.fillStyle = rgba(s.answer.trim() === R ? C.ink : C.ink2, a)
        raw(() => ctx.fillText(`“${s.answer!.trim()}”`, cx, pitch >= 26 || s.capped ? yTop - 20 : yTop - 6))
        noLigatures(false)
      }
      ctx.font = F.mono(10.5); ctx.textBaseline = 'top'; ctx.fillStyle = rgba(C.mute, a)
      if (pitch >= 18 || i % 5 === 0) ctx.fillText(String(s.seed), cx, gy1 + 6)
    })
    caption('seed', xs + ws, gy1 + 34, sa, C.mute, 'right')
    const va = eout(clamp((p - 0.8) / 0.1))
    if (n > 1) caption(voteLine(), xs, gy1 + 58, va, C.ink, 'left')
    else caption(`${ALL_TOKENS} tokens for one run; a vote over k runs costs about k times that`, xs, gy1 + 58, va, C.ink2, 'left')
    mk.formula = { segs: [[`${CF.layers} layers × 2 × ${CF.kvHeads} KV heads × ${CF.headDim} × ${CF.bytes} bytes`, C.ink2], [' = ', C.mute], [`${KV.toLocaleString('en-US')} B per token`, C.ink]], note: `From ${MODEL}’s config: keys and values for every layer, ${CF.kvHeads} key/value heads of ${CF.headDim} numbers each, ${CF.bytes} bytes per number. ${CTX_ON} tokens of context make ${bytes(CTX_ON * KV)}.` }
  }

  /* ---------- 6: where thinking comes from ---------- */
  function sceneOrigin(p: number) {
    const { W, H } = stage, n = 6, gap = 22, bw = (W - 2 * pad - (n - 1) * gap) / n, bh = 44, y1 = top + 26
    const colX = (i: number) => pad + i * (bw + gap)
    const box = (x: number, y: number, w: number, small: string, name: string, a: number, hl = false) => {
      if (a <= 0) return
      rr(x, y, w, bh, 7); ctx.fillStyle = rgba(C.ink, (hl ? 0.12 : 0.04) * a); ctx.fill()
      ctx.strokeStyle = rgba(C.ink, (hl ? 1 : 0.45) * a); ctx.lineWidth = hl ? 1.5 : 1; ctx.stroke()
      ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic'
      ctx.font = F.small; ctx.fillStyle = rgba(C.mute, a); ctx.fillText(small, x + w / 2, y + 17)
      ctx.font = F.mono(11, 600); ctx.fillStyle = rgba(C.ink, a); ctx.fillText(name, x + w / 2, y + 34)
    }
    const STAGES: [string, string, string][] = [
      ['pretrained', 'base model', ''],
      ['stage 1', 'Long-CoT Cold Start', 'fine-tuned on long chains of thought'],
      ['stage 2', 'Reasoning RL', 'GRPO on 3,995 query–verifier pairs'],
      ['stage 3', 'Thinking Mode Fusion', 'one model for both modes; its non-thinking samples keep an empty think block'],
      ['stage 4', 'General RL', 'RL on a broad range of tasks'],
      ['largest Qwen3', 'flagship models', ''],
    ]
    title('Qwen3 post-training, flagship models', pad, y1 - 12, 1)
    STAGES.forEach(([small, name, note], i) => {
      const a = eout(clamp((p - 0.03 - i * 0.07) / 0.08)), x = colX(i)
      box(x, y1, bw, small, name, a)
      if (i) arrow([[x - gap + 3, y1 + bh / 2], [x - 3, y1 + bh / 2]], a)
      const ny = para(note, x + 2, y1 + bh + 16, bw - 4, a)
      if (i === 3) runs([['/think · /no_think', C.ink2]], x + 2, ny + 4, a, F.small)
    })
    // the smaller models: distilled from the flagships
    const y2 = H - 150, a2 = eout(clamp((p - 0.5) / 0.1)), a3 = eout(clamp((p - 0.62) / 0.1)), a4 = eout(clamp((p - 0.74) / 0.1))
    title('smaller models, Qwen3-1.7B among them', pad, y2 - 34, a2)
    box(colX(2), y2, bw, 'pretrained', 'smaller base models', a2)
    const dx = colX(3), dw = 2 * bw + gap
    box(dx, y2, dw, 'off-policy, then on-policy', 'strong-to-weak distillation', a3)
    arrow([[colX(3) - gap + 3, y2 + bh / 2], [dx - 3, y2 + bh / 2]], a3)
    // the flagships are the teachers
    const fx = colX(5) + bw / 2, ty = y2 - 16
    arrow([[fx, y1 + bh + 4], [fx, ty], [dx + dw / 2, ty], [dx + dw / 2, y2 - 3]], a3, true)
    caption('teachers', fx - 8, ty - 6, a3, C.mute, 'right')
    para('1/10 of the GPU hours of the four stages', dx + 2, y2 + bh + 16, dw - 4, a3)
    box(colX(5), y2, bw, 'this page', MODEL, a4, true)
    arrow([[dx + dw + 3, y2 + bh / 2], [colX(5) - 3, y2 + bh / 2]], a4)
    mk.formula = { segs: [['flagships', C.ink2], [': ', C.mute], ['4 stages', C.ink], ['   ·   ', C.mute], [MODEL, C.ink2], [': ', C.mute], ['distilled', C.ink]], note: 'Budget control, used in the Budget forcing step, “is not explicitly trained but emerges naturally as a result of applying Thinking Mode Fusion” (Qwen3 Technical Report).' }
  }

  return { direct: sceneDirect, think: sceneThink, trace: sceneTrace, budget: sceneBudget, cost: sceneCost, origin: sceneOrigin }
}
