/*
 * Structured output for real, offline: constrained decoding with a JSON schema. A small character-level automaton
 * accepts exactly the documents the schema allows; at every step each token of the vocabulary is checked against it
 * (the text so far plus the token must still be the start of a valid document), the rest are masked out, and the
 * pick is the most likely token that is left. Run on GPT-2 small (a base model that never learned to answer in JSON)
 * and on Qwen3-1.7B (thinking off), each without the mask and with it. Records every step: the token, the model's
 * top choices before the mask, how many tokens the mask let through and how much probability they had.
 * The browser never runs a model.
 *
 *   node scripts/json-export.ts            (Node 23+, which runs TypeScript directly; about 20 minutes on 4 slow cores)
 *
 * Needs ~/.cache/token-trails/gpt2/ (model.safetensors, merges.txt) and ~/.cache/token-trails/qwen3/
 * (see scripts/qwen-model.ts). Writes src/data/json.json.
 */
import { readFileSync, writeFileSync } from 'node:fs'
import { Gpt2Bpe } from '../src/lib/gpt2/bpe.ts'
import { SCHEMA, START, done, feed, type St } from '../src/lib/json/schema.ts'
import { loadSafetensors, model } from './gpt2-model.ts'
import { Qwen, THINK_OFF, chatPrompt } from './qwen-model.ts'

const HOME = `${process.env.HOME}/.cache/token-trails`
const BAD = String.fromCharCode(0xfffd) // a token that ends inside a UTF-8 character decodes to this
const r4 = (v: number) => Math.round(v * 10000) / 10000

/* ---------- decoding with and without the mask ---------- */

type Tok = { text: string; p: number }
type StepRec = { text: string; p: number; top: Tok[]; allowed: number; mass: number; ctop?: Tok[] }
interface Model { vocab: string[]; eos: number; reset(prompt: string): void; next(): Float32Array; push(id: number): void }

function decode(m: Model, prompt: string, constrained: boolean, max: number) {
  m.reset(prompt)
  const steps: StepRec[] = []
  let st: St | null = START, text = ''
  for (let n = 0; n < max; n++) {
    const lp = m.next()
    const p = (i: number) => Math.exp(lp[i])
    const order = [...lp.keys()].sort((a, b) => lp[b] - lp[a])
    /** A token's text for the data: specials and tokens that end inside a UTF-8 character get a label (no U+FFFD in the page). */
    const label = (i: number) => (i === m.eos ? '<end>' : !m.vocab[i] ? '<special>' : m.vocab[i].includes(BAD) ? '<partial byte>' : m.vocab[i])
    const top = order.slice(0, 6).map((i) => ({ text: label(i), p: r4(p(i)) }))
    let pick = order[0], allowed = m.vocab.length, mass = 1, ctop: Tok[] | undefined
    if (constrained) {
      allowed = 0; mass = 0
      const ok: number[] = []
      for (let i = 0; i < m.vocab.length; i++) {
        const t = m.vocab[i]
        const good = i === m.eos ? done(st) : !!t && !t.includes(BAD) && feed(st, t) !== null
        if (good) { allowed++; mass += p(i); ok.push(i) }
      }
      ok.sort((a, b) => lp[b] - lp[a])
      pick = ok[0]
      ctop = ok.slice(0, 6).map((i) => ({ text: label(i), p: r4(p(i) / mass) }))
    }
    if (pick === m.eos) { steps.push({ text: '<end>', p: r4(p(pick)), top, allowed, mass: r4(mass), ctop }); break }
    const t = m.vocab[pick]
    steps.push({ text: t, p: r4(p(pick)), top, allowed, mass: r4(mass), ctop })
    text += t
    if (constrained) st = feed(st, t)
    m.push(pick)
    process.stdout.write(t)
  }
  process.stdout.write('\n')
  let valid = false, parsed: unknown = null
  try { parsed = JSON.parse(text); valid = true } catch { /* not JSON */ }
  return { text, valid, schema: done(feed(START, text.trim())), parsed, steps }
}

/* ---------- the two models ---------- */

const bpe = new Gpt2Bpe(readFileSync(`${HOME}/gpt2/merges.txt`, 'utf8'))
const gpt2 = model(loadSafetensors(`${HOME}/gpt2/model.safetensors`), 12)
const GV = Array.from({ length: 50257 }, (_, i) => bpe.decode([i]))
let gctx: number[] = []
const G2: Model = {
  vocab: GV, eos: 50256,
  reset(prompt) { gctx = bpe.encode(prompt) },
  next() { const lp = gpt2(gctx); return lp[lp.length - 1] },
  push(id) { gctx.push(id) },
}
GV[50256] = '' // <|endoftext|> is the end, not text

const q = await Qwen.load(`${HOME}/qwen3`)
const QV = Array.from({ length: q.V }, (_, i) => { const s = q.tok.inv[i]; return s === undefined || q.tok.special.has(s) ? '' : q.tok.piece(i) })
const QEND = q.tok.special.get('<|im_end|>')!
let qh = new Float32Array(0)
const QW: Model = {
  vocab: QV, eos: QEND,
  reset(prompt) { q.reset(); qh = q.feed(q.tok.encode(prompt)) },
  next() { return q.logprobs(qh) },
  push(id) { qh = q.feed([id]) },
}

const G2_PROMPT = 'GPT-2 small, described in JSON:\n'
const ASK = 'Describe GPT-2 small as a JSON object with the keys "name" (a string), "layers" (an integer) and "attention" (one of "MHA", "GQA", "MQA", "MLA").'
const Q_PROMPT = chatPrompt([{ role: 'user', content: ASK }], { generation: true }) + THINK_OFF
const truth = { name: 'GPT-2 small', layers: 12, attention: 'MHA' }

const runs = {
  gpt2: { prompt: G2_PROMPT, free: decode(G2, G2_PROMPT, false, 40), masked: decode(G2, G2_PROMPT, true, 60) },
  qwen: { prompt: ASK, free: decode(QW, Q_PROMPT, false, 80), masked: decode(QW, Q_PROMPT, true, 80) },
}
writeFileSync(new URL('../src/data/json.json', import.meta.url), JSON.stringify({
  schema: SCHEMA, truth,
  vocab: { gpt2: GV.length, qwen: QV.filter(Boolean).length + 1 },
  gpt2: { prompt: runs.gpt2.prompt, free: runs.gpt2.free, masked: runs.gpt2.masked },
  qwen: { model: 'Qwen3-1.7B', prompt: runs.qwen.prompt, free: runs.qwen.free, masked: runs.qwen.masked },
}))
console.log('wrote src/data/json.json')
q.close()
