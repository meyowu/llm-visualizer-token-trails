/*
 * A reasoning model thinking, run for real, offline: Qwen3-1.7B answers a letter-counting question with thinking off
 * (the chat template's empty think block, greedy) and with thinking on (sampled from a seed with the checkpoint's
 * own settings). Records every token of the thought with its probability, where the sampler left the model's top
 * choice, the top tokens at each "Wait", budget forcing (the thought cut after n tokens and closed with Qwen3's
 * stop-thinking instruction, then the first answer token read), and more seeded runs of the same question.
 * The browser never runs a model.
 *
 *   nice -n 19 node scripts/think-export.ts            (Node 23+, which runs TypeScript directly; about 2 h on 2 cores)
 *
 * Needs ~/.cache/token-trails/qwen3/ (see scripts/qwen-model.ts; generation_config.json too). Writes
 * src/data/think.json once the main run and budget forcing are done, then again after each extra seed.
 */
import { createHash } from 'node:crypto'
import { readFileSync, writeFileSync } from 'node:fs'
import { Qwen, chatPrompt, warp } from './qwen-model.ts'

const DIR = `${process.env.HOME}/.cache/token-trails/qwen3`
const QUESTION = 'How many times does the letter "r" appear in "strawberry"? Reply with just the number.', RIGHT = '3'
const SEED = 1, SEEDS = [2, 3, 4], CAP = 800
/** The seed-1 run the page is written around: its length and the sha256 of its token ids joined by commas. */
const SEED1 = { tokens: 359, sha256: '4bbfa20b8d458cf87bc0d01613a36bf8891b1fbfefcdb83eb4294c568effbdc1' }
/**
 * Qwen3's stop-thinking instruction (Qwen3 Technical Report, arXiv 2505.09388, section 4.3), after a blank line so it
 * does not run on from a cut sentence, and ending in the chat template's "</think>\n\n". The report writes a period
 * after the tag ("</think>.\n\n"); ALT is that form, after the same blank line.
 */
const STOP = '\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n'
const ALT = '\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>.\n\n'
/** Where the thought first says these, budget forcing also cuts 2 tokens before and 2 after. */
const LANDMARKS = ['ninth is R again', "That's three R's", 'So the answer is 3']
const MAX_FORK_TOPS = 40

const cfg = JSON.parse(readFileSync(`${DIR}/config.json`, 'utf8')), gen = JSON.parse(readFileSync(`${DIR}/generation_config.json`, 'utf8'))
const BYTES: Record<string, number> = { bfloat16: 2, float16: 2, float32: 4 }
const config = { layers: cfg.num_hidden_layers, kvHeads: cfg.num_key_value_heads, headDim: cfg.head_dim ?? cfg.hidden_size / cfg.num_attention_heads, bytes: BYTES[cfg.torch_dtype] }
if (!config.bytes) throw new Error(`unknown dtype ${cfg.torch_dtype}`)
const sampling = { temperature: gen.temperature, topK: gen.top_k, topP: gen.top_p }
if (Object.values(sampling).some((v) => typeof v !== 'number')) throw new Error(`generation_config.json lacks temperature, top_k or top_p`)

const q = await Qwen.load(DIR)
const tok = q.tok, END = tok.special.get('<|im_end|>')!, EOS = tok.special.get('<|endoftext|>')!
const rightIds = tok.encode(RIGHT)
if (rightIds.length !== 1) throw new Error('the right answer must be one token')
const RIGHT_ID = rightIds[0]
const t0 = performance.now(), log = (...a: unknown[]) => console.log(`[${Math.round((performance.now() - t0) / 1000)}s]`, ...a)
type Top = [string, number][]
/** 3 significant digits. */
const sig = (v: number) => Number(v.toPrecision(3))
/** The k most likely ids, most likely first (ties: lower id first). */
function best(lp: Float32Array, k: number) {
  const ids: number[] = []
  for (let i = 0; i < lp.length; i++) {
    if (ids.length === k && lp[i] <= lp[ids[k - 1]]) continue
    let j = ids.length
    while (j > 0 && lp[ids[j - 1]] < lp[i]) j--
    ids.splice(j, 0, i)
    if (ids.length > k) ids.pop()
  }
  return ids
}
const top = (lp: Float32Array, k: number): Top => best(lp, k).map((i) => [tok.piece(i), sig(Math.exp(lp[i]))])
const isDigit = (s: string) => /^\s*\d+$/.test(s)

/* ---------- thinking off: greedy, after the template's empty think block ---------- */
q.reset()
const offPrompt = chatPrompt([{ role: 'user', content: QUESTION }])
let firstLp = undefined as Float32Array | undefined
const offRun = q.generate(offPrompt, { max: 40, onStep: (_s, i, lp) => { if (i === 0) firstLp = lp } })
if (offRun.stopped !== '<|im_end|>' || !firstLp) throw new Error('thinking off did not finish')
const fl = firstLp, kept = warp(fl, sampling), k3 = kept.ids.indexOf(RIGHT_ID)
const off = {
  prompt: offPrompt, promptTokens: tok.encode(offPrompt).length, answer: offRun.text, tokens: offRun.steps.length, first: top(fl, 8),
  rightP: sig(Math.exp(fl[RIGHT_ID])), rightRank: 1 + fl.reduce((c, v, i) => c + (v > fl[RIGHT_ID] || (v === fl[RIGHT_ID] && i < RIGHT_ID) ? 1 : 0), 0),
  rightSampled: k3 < 0 ? 0 : sig(kept.w[k3] / kept.z),
}
log('off', JSON.stringify(off.answer), off.first.slice(0, 4), 'P(3)', off.rightP, 'rank', off.rightRank, 'sampled', off.rightSampled)

/* ---------- thinking on: seed 1, every token's probability, forks, the top tokens where it matters ---------- */
q.reset()
const onPrompt = chatPrompt([{ role: 'user', content: QUESTION }], { think: true }), base = tok.encode(onPrompt).length
const rawP: number[] = [], forks: number[] = [], tops5 = new Map<number, Top>()
let closed = false
const onRun = q.generate(onPrompt, {
  max: CAP, sample: { seed: SEED, ...sampling },
  onStep: (s, i, lp) => {
    rawP.push(Math.exp(lp[s.id]))
    const fork = s.id !== best(lp, 1)[0]
    if (fork) forks.push(i)
    if (fork || /^ ?Wait$/.test(s.text) || s.text === '</think>' || closed) tops5.set(i, top(lp, 5))
    if (s.text === '</think>') closed = true
    if (i % 50 === 0) log('on', i)
  },
})
const ids = onRun.steps.map((s) => s.id), pieces = onRun.steps.map((s) => s.text)
const hash = createHash('sha256').update(ids.join(',')).digest('hex')
if (onRun.stopped !== '<|im_end|>' || ids.length !== SEED1.tokens || hash !== SEED1.sha256)
  throw new Error(`the seed-1 run changed: ${ids.length} tokens, sha256 ${hash}, stopped at ${onRun.stopped}`)
const open = pieces.indexOf('<think>'), close = pieces.indexOf('</think>')
const at = pieces.findIndex((s, i) => i > close && s.trim() !== '')
const waits = pieces.flatMap((s, i) => (/^ ?Wait$/.test(s) ? [i] : []))
const forkTops = forks.length > MAX_FORK_TOPS ? [...forks].sort((a, b) => rawP[a] - rawP[b]).slice(0, MAX_FORK_TOPS) : forks
const topAt = [...new Set([...waits, ...forkTops, close, at])].sort((a, b) => a - b)
const on = {
  seed: SEED, prompt: onPrompt, promptTokens: base, pieces, p: rawP.map(sig), forks, open, close,
  answer: tok.decode(ids.slice(close + 1)).trim(), answerP: sig(rawP[at]), tops: topAt.map((i) => ({ i, top: tops5.get(i)! })),
}
log('on', ids.length, 'tokens, thought', close - open - 1, 'answer', JSON.stringify(on.answer), 'forks', forks.length, 'waits', waits.length)

/* ---------- budget forcing: cut the thought after n tokens, close it with the stop string, read the answer ---------- */
const full = close - open - 1
const landmark = (phrase: string) => {
  let text = ''
  for (let i = open + 1; i < close; i++) { text += pieces[i]; if (text.includes(phrase)) return i - open }
  throw new Error(`the thought never says ${phrase}`)
}
const marks = LANDMARKS.map(landmark), clamp = (n: number) => Math.max(0, Math.min(full, n))
const grid = Array.from({ length: 21 }, (_, k) => Math.round((k * full) / 20))
const ns = [...new Set([0, ...grid, ...marks.flatMap((m) => [m - 2, m + 2]).map(clamp), full])].sort((a, b) => a - b)
const altNs = new Set([0, grid[5], marks[0] - 2, marks[0] + 2, marks[1] - 2, marks[1] + 2, marks[2] - 2, full].map(clamp))
log('landmarks', marks, 'cuts', ns.length, ns, 'alt', [...altNs])
const stopIds = tok.encode(STOP), altIds = tok.encode(ALT)
type Cut = { n: number; top: Top; argmax: string; rightP: number; text?: string }
const cuts = new Map<number, Cut>(), altCuts = new Map<number, { n: number; argmax: string; rightP: number }>()
/** Keep <think> and the first n thought tokens, feed the stop string as its own tokens, read the next token. */
function cut(n: number, stop: number[]) {
  q.truncate(base + open + 1 + n) // only ever shrinks: cuts go in descending order, after the run itself
  const lp = q.logprobs(q.feed(stop)), am = best(lp, 1)[0]
  return { lp, am }
}
for (const n of [...ns].reverse()) {
  const { lp, am } = cut(n, stopIds)
  const c: Cut = { n, top: top(lp, 5), argmax: tok.piece(am), rightP: sig(Math.exp(lp[RIGHT_ID])) }
  if (!isDigit(c.argmax)) {
    // not a number: what it writes instead, greedily, up to 8 tokens
    const out = [am]
    for (let k = 1; k < 8; k++) {
      const next = best(q.logprobs(q.feed([out[out.length - 1]])), 1)[0]
      if (next === END || next === EOS) break
      out.push(next)
    }
    c.text = tok.decode(out)
  }
  cuts.set(n, c)
  if (altNs.has(n)) {
    const a = cut(n, altIds)
    altCuts.set(n, { n, argmax: tok.piece(a.am), rightP: sig(Math.exp(a.lp[RIGHT_ID])) })
  }
  log('cut', n, JSON.stringify(c.argmax), c.rightP, c.text ? JSON.stringify(c.text) : '', altCuts.has(n) ? `alt ${JSON.stringify(altCuts.get(n)!.argmax)} ${altCuts.get(n)!.rightP}` : '')
}
if (cuts.get(full)!.argmax !== RIGHT) throw new Error(`the whole thought closed with the stop string gives ${cuts.get(full)!.argmax}`)
const budget = {
  stop: STOP, cuts: ns.map((n) => cuts.get(n)!),
  alt: { stop: ALT, cuts: [...altNs].sort((a, b) => a - b).map((n) => altCuts.get(n)!) },
}

/* ---------- more seeds of the same question; the file is written before each and after the last ---------- */
const samples: { seed: number; tokens: number; thought: number | null; answer: string | null; capped: boolean }[] = [
  { seed: SEED, tokens: ids.length, thought: full, answer: on.answer, capped: false },
]
function write() {
  const json = JSON.stringify({ model: 'Qwen3-1.7B', question: QUESTION, right: RIGHT, config, sampling, off, on, budget, samples, cap: CAP })
  if (json.includes('\uFFFD')) throw new Error('a token in the data is not whole UTF-8 (U+FFFD)')
  log(`src/data/think.json: ${(json.length / 1024).toFixed(1)} KiB, ${samples.length} sample(s)`)
  writeFileSync(new URL('../src/data/think.json', import.meta.url), json)
}
write()
for (const seed of SEEDS) {
  q.reset()
  const r = q.generate(onPrompt, { max: CAP, sample: { seed, ...sampling }, onStep: (_s, i) => { if (i % 100 === 0) log('seed', seed, i) } })
  const rid = r.steps.map((s) => s.id), o = rid.indexOf(tok.special.get('<think>')!), c = rid.indexOf(tok.special.get('</think>')!)
  const capped = r.stopped === undefined
  samples.push({ seed, tokens: rid.length, thought: o >= 0 && c > o ? c - o - 1 : null, answer: capped || c < 0 ? null : tok.decode(rid.slice(c + 1)).trim(), capped })
  log('seed', seed, JSON.stringify(samples[samples.length - 1]))
  write()
}
q.close()
