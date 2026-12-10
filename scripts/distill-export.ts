/*
 * Knowledge distillation for real, offline: GPT-2 small (the teacher) and distilgpt2 (the student, 6 layers, distilled
 * from GPT-2 small by Hugging Face) on the same tokens. At one position: the teacher's full next-token distribution at
 * temperatures 1, 1.5 and 2 against the one hard label, the student's, and the distillation loss terms over the whole
 * vocabulary. Over a text neither model saw (this site's glossary, as in scaling-export.ts): each token's loss for both
 * and the KL divergence from teacher to student. The browser never runs a model.
 *
 *   node scripts/distill-export.ts            (Node 23+, which runs TypeScript directly)
 *
 * Needs ~/.cache/token-trails/gpt2 (model.safetensors, merges.txt) and ~/.cache/token-trails/distilgpt2/model.safetensors
 * from https://huggingface.co/distilbert/distilgpt2. Writes src/data/distill.json.
 */
import { readFileSync, writeFileSync } from 'node:fs'
import { Gpt2Bpe } from '../src/lib/gpt2/bpe.ts'
import { loadSafetensors, model } from './gpt2-model.ts'

const HOME = `${process.env.HOME}/.cache/token-trails`
const bpe = new Gpt2Bpe(readFileSync(`${HOME}/gpt2/merges.txt`, 'utf8'))
const sym = (id: number) => bpe.symbolOf(id)
const tW = loadSafetensors(`${HOME}/gpt2/model.safetensors`), sW = loadSafetensors(`${HOME}/distilgpt2/model.safetensors`)
const teacher = model(tW, 12), student = model(sW, 6)
const count = (W: Map<string, Float32Array>) => [...W].filter(([k]) => !/(^|\.)attn\.(masked_)?bias$/.test(k)).reduce((s, [, v]) => s + v.length, 0)
const r4 = (v: number) => Number(v.toPrecision(4))

/** softmax(lp / T) over the whole vocabulary, as probabilities. */
function soft(lp: Float32Array, T: number): Float64Array {
  let m = -Infinity
  for (const v of lp) if (v / T > m) m = v / T
  const p = new Float64Array(lp.length); let z = 0
  for (let i = 0; i < lp.length; i++) { p[i] = Math.exp(lp[i] / T - m); z += p[i] }
  for (let i = 0; i < p.length; i++) p[i] /= z
  return p
}
const kl = (p: Float64Array, q: Float64Array) => { let s = 0; for (let i = 0; i < p.length; i++) if (p[i] > 0) s += p[i] * Math.log(p[i] / Math.max(q[i], 1e-300)); return s }
const ent = (p: Float64Array) => { let s = 0; for (const v of p) if (v > 0) s -= v * Math.log(v); return s }
const top = (p: Float64Array, k: number) => [...p.keys()].sort((a, b) => p[b] - p[a]).slice(0, k)

/* ---------- one position: "The cat sat on the" → "floor" ---------- */
const PROMPT = 'The cat sat on the', LABEL = ' floor' // the Training pages' sentence
const ids = bpe.encode(PROMPT), label = bpe.encode(LABEL)[0]
const tl = teacher(ids)[ids.length - 1], sl = student(ids)[ids.length - 1]
const K = 10
const temps = [1, 1.5, 2].map((T) => {
  const pt = soft(tl, T), ps = soft(sl, T), ids10 = top(pt, K)
  const row = { T, tokens: ids10.map(sym), teacher: ids10.map((i) => r4(pt[i])), student: ids10.map((i) => r4(ps[i])),
    teacherRest: r4(1 - ids10.reduce((s, i) => s + pt[i], 0)), studentRest: r4(1 - ids10.reduce((s, i) => s + ps[i], 0)),
    label: r4(pt[label]), labelStudent: r4(ps[label]), entropy: r4(ent(pt)), kl: r4(kl(pt, ps)), over1pct: [...pt].filter((v) => v > 0.01).length }
  console.log(`T ${T}: teacher ${row.tokens.slice(0, 5).map((t, i) => `${JSON.stringify(t)} ${row.teacher[i]}`).join(', ')} · H ${row.entropy} · KL ${row.kl} · p(label) ${row.label}`)
  return row
})
const p1 = soft(sl, 1)
const one = { prompt: bpe.encode(PROMPT).map(sym), label: sym(label), hardCE: r4(-Math.log(p1[label])), temps }

/* ---------- a text neither saw: the glossary definitions scaling-export.ts scores ---------- */
// the very text the Scaling page scores, from its data
const { text, terms: PICK } = JSON.parse(readFileSync(new URL('../src/data/scaling.json', import.meta.url), 'utf8')) as { text: string; terms: string[] }
const tids = bpe.encode(text)
const t0 = Date.now(), TL = teacher(tids), SL = student(tids)
const per = tids.slice(1).map((t, i) => {
  const pt = soft(TL[i], 1), ps = soft(SL[i], 1)
  let at = 0, as = 0
  for (let k = 1; k < pt.length; k++) { if (pt[k] > pt[at]) at = k; if (ps[k] > ps[as]) as = k }
  return { tok: sym(t), t: r4(-TL[i][t]), s: r4(-SL[i][t]), kl: r4(kl(pt, ps)), same: at === as }
})
const mean = (f: (r: typeof per[0]) => number) => r4(per.reduce((s, r) => s + f(r), 0) / per.length)
const sum = { tokens: tids.length, scored: per.length, teacherLoss: mean((r) => r.t), studentLoss: mean((r) => r.s), kl: mean((r) => r.kl), agree: per.filter((r) => r.same).length }
console.log(`text: ${per.length} scored tokens · loss teacher ${sum.teacherLoss}, student ${sum.studentLoss} · KL ${sum.kl} · same top token ${sum.agree}/${per.length} (${((Date.now() - t0) / 1000).toFixed(0)} s)`)

writeFileSync(new URL('../src/data/distill.json', import.meta.url), JSON.stringify({
  teacher: { name: 'GPT-2 small', repo: 'openai-community/gpt2', layers: 12, params: count(tW) },
  student: { name: 'distilgpt2', repo: 'distilbert/distilgpt2', layers: 6, params: count(sW) },
  one, text: { terms: PICK, first: tids[0] ? sym(tids[0]) : '', ...sum, per },
}))
console.log('wrote src/data/distill.json')
