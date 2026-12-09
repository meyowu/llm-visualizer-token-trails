/*
 * Runs a real masked diffusion language model offline, MDLM (Sahoo et al. 2024) trained on OpenWebText, and
 * exports what the page shows: one sampling run from all-[MASK] frame by frame, the model's guesses on a real
 * sentence at three masking rates, one layer's attention, and samples at several step counts scored by
 * GPT-2 small. The browser never runs the model.
 *
 *   node scripts/mdlm-export.ts            (Node 22.18+, which runs TypeScript directly; about 30 minutes on 4 cores)
 *   node scripts/mdlm-export.ts --seeds 0,1,2   prints the run's sample for those seeds and writes nothing
 *
 * Needs, in ~/.cache/token-trails/mdlm/: config.json and model.safetensors from
 * https://huggingface.co/kuleshov-group/mdlm-owt, and in ~/.cache/token-trails/gpt2/: model.safetensors and
 * merges.txt from https://huggingface.co/openai-community/gpt2. Writes src/data/mdlm.json.
 *
 * The network is the checkpoint's own modeling_mdlm.py (SEDD's DDiT): token embedding, 12 blocks of
 * weight-only LayerNorm → adaLN (x · (1 + scale) + shift) → bidirectional attention with rotary positions on q
 * and k → gated residual, the same around a tanh-GELU MLP, then a final adaLN and a linear head that is not
 * tied to the embedding. The adaLN vectors come from an embedding of σ; this checkpoint has
 * time_conditioning = false, so σ is zeroed and they are constants. The sampler is MDLM's ancestral one with
 * the "subs" parameterization (github.com/kuleshov-group/mdlm, diffusion.py: _ddpm_caching_update and the
 * final noise-removal pass): the [MASK] logit is −∞, unmasked positions stay as they are, and from time t to
 * s each masked position is revealed with probability (t − s) / t (log-linear schedule) by drawing from the
 * model's distribution; anything still masked after the last step takes the model's top token. Sampling draws
 * from float64 probabilities with a seeded generator instead of torch's Gumbel noise.
 * A step that unmasks nothing reuses the last pass's output, and no final pass runs when nothing is left masked,
 * so the pass counts written are the forward passes this script ran.
 *
 * Perplexity under GPT-2 small: the sample's L tokens alone as the context (no <|endoftext|> in front), the
 * negative log-likelihood of tokens 2…L each given the tokens before it, averaged and exponentiated.
 */
import { readFileSync, writeFileSync } from 'node:fs'
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads'
import { Gpt2Bpe, symbolText } from '../src/lib/gpt2/bpe.ts'
import { loadSafetensors, model as gpt2 } from './gpt2-model.ts'

const CACHE = `${process.env.HOME}/.cache/token-trails`
const REPO = 'kuleshov-group/mdlm-owt'
/** Tokens per sequence everywhere, the run's steps and seed, the block whose attention is exported (from 1). */
const LEN = 32, RUN_STEPS = 16, RUN_SEED = 5, ATTN_LAYER = 6
const CURVE_STEPS = [2, 4, 8, 16, 32, 64], CURVE_SEEDS = [5, 0, 1, 2, 3, 4, 6, 7]
const SENTENCE = 'The Moon is the only natural satellite of the Earth. It takes about a month to go once around the planet, and the same side always faces towards us.'
const RATES = [0.25, 0.5, 0.85], GUESS_SEED = 1

const cfg = JSON.parse(readFileSync(`${CACHE}/mdlm/config.json`, 'utf8')) as { hidden_dim: number; n_blocks: number; n_heads: number; cond_dim: number; vocab_size: number; model_length: number; time_conditioning: boolean }
const D = cfg.hidden_dim, NB = cfg.n_blocks, H = cfg.n_heads, DH = D / H, CD = cfg.cond_dim, V = cfg.vocab_size, FF = 4 * D
/** MDLM adds [MASK] after GPT-2's 50,257 tokens. */
const MASK = V - 1

/* ---------- arithmetic ---------- */
/** Y = X · Wᵀ (+ b): X is n × nin, W is nout × nin as torch stores a Linear. Rows of W stay in cache across X. */
function linear(X: Float32Array, n: number, W: Float32Array, nin: number, nout: number, b?: Float32Array, j0 = 0, j1 = nout, Y = new Float32Array(n * nout)): Float32Array {
  for (let j = j0; j < j1; j++) {
    const wo = j * nin, bj = b ? b[j] : 0
    for (let i = 0; i < n; i++) {
      const xo = i * nin
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0, k = 0
      for (; k + 3 < nin; k += 4) {
        s0 += X[xo + k] * W[wo + k]; s1 += X[xo + k + 1] * W[wo + k + 1]
        s2 += X[xo + k + 2] * W[wo + k + 2]; s3 += X[xo + k + 3] * W[wo + k + 3]
      }
      for (; k < nin; k++) s0 += X[xo + k] * W[wo + k]
      Y[i * nout + j] = s0 + s1 + s2 + s3 + bj
    }
  }
  return Y
}

/* ---------- worker threads: each computes a band of output columns of the large products ---------- */
interface Job { x: Float32Array; n: number; name: string; nin: number; nout: number; bias: string | null; j0: number; j1: number; y: Float32Array }
if (!isMainThread) {
  const W = workerData.weights as Map<string, Float32Array>
  parentPort!.on('message', (job: Job) => {
    linear(job.x, job.n, W.get(job.name)!, job.nin, job.nout, job.bias ? W.get(job.bias)! : undefined, job.j0, job.j1, job.y)
    parentPort!.postMessage(0)
  })
}

/** The checkpoint with every tensor in shared memory, so the workers read the same copy. */
function shared(W: Map<string, Float32Array>): Map<string, Float32Array> {
  const out = new Map<string, Float32Array>()
  for (const [name, t] of W) { const s = new Float32Array(new SharedArrayBuffer(t.byteLength)); s.set(t); out.set(name, s) }
  return out
}

async function main() {
  const W = shared(loadSafetensors(`${CACHE}/mdlm/model.safetensors`))
  const w = (name: string) => { const t = W.get('backbone.' + name); if (!t) throw new Error(name); return t }
  let params = 0
  for (const t of W.values()) params += t.length
  console.log(`${REPO}: ${NB} blocks, d ${D}, ${H} heads, vocab ${V}, ${params.toLocaleString('en')} parameters, time conditioning ${cfg.time_conditioning}`)

  const THREADS = 4
  const workers = Array.from({ length: THREADS - 1 }, () => new Worker(new URL(import.meta.url), { workerData: { weights: W } }))
  /** linear() on a named weight, its output columns split over the threads. */
  async function par(X: Float32Array, n: number, name: string, nin: number, nout: number, bias: string | null): Promise<Float32Array> {
    const x = new Float32Array(new SharedArrayBuffer(X.byteLength)); x.set(X)
    const y = new Float32Array(new SharedArrayBuffer(n * nout * 4)), band = Math.ceil(nout / THREADS)
    const done = workers.map((wk, i) => new Promise<void>((ok) => {
      wk.once('message', () => ok())
      wk.postMessage({ x, n, name: 'backbone.' + name, nin, nout, bias: bias && 'backbone.' + bias, j0: (i + 1) * band, j1: Math.min(nout, (i + 2) * band), y } satisfies Job)
    }))
    linear(x, n, w(name), nin, nout, bias ? w(bias) : undefined, 0, band, y)
    await Promise.all(done)
    return y
  }

  /** torch's F.layer_norm (eps 1e-5) with a weight and no bias, then adaLN: · (1 + scale) + shift. */
  function normMod(X: Float32Array, n: number, g: Float32Array, mod: Float32Array, shift: number, scale: number): Float32Array {
    const Y = new Float32Array(n * D)
    for (let i = 0; i < n; i++) {
      const o = i * D
      let m = 0
      for (let k = 0; k < D; k++) m += X[o + k]
      m /= D
      let v = 0
      for (let k = 0; k < D; k++) v += (X[o + k] - m) ** 2
      const sd = Math.sqrt(v / D + 1e-5)
      for (let k = 0; k < D; k++) Y[o + k] = ((X[o + k] - m) / sd) * g[k] * (1 + mod[scale * D + k]) + mod[shift * D + k]
    }
    return Y
  }
  const silu = (x: number) => x / (1 + Math.exp(-x))
  const gelu = (x: number) => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)))

  /** The conditioning vector c = SiLU(MLP(sinusoids of σ)); σ is zeroed when the checkpoint is not time-conditioned. */
  function cond(sigma: number): Float32Array {
    const sg = cfg.time_conditioning ? sigma : 0, half = 128, f = new Float32Array(2 * half)
    for (let i = 0; i < half; i++) { const a = sg * Math.exp((-Math.log(10000) * i) / half); f[i] = Math.cos(a); f[half + i] = Math.sin(a) }
    const h = linear(f, 1, w('sigma_map.mlp.0.weight'), 2 * half, CD, w('sigma_map.mlp.0.bias')).map(silu)
    return linear(h, 1, w('sigma_map.mlp.2.weight'), CD, CD, w('sigma_map.mlp.2.bias')).map(silu)
  }

  const invFreq = w('rotary_emb.inv_freq')
  /** Rotary positions on q and k (v untouched): the two halves of each head's vector are rotated by position · frequency. */
  function rotary(qkv: Float32Array, n: number) {
    const half = DH / 2
    for (let i = 0; i < n; i++) for (let part = 0; part < 2; part++) for (let h = 0; h < H; h++) {
      const o = i * 3 * D + part * D + h * DH
      for (let k = 0; k < half; k++) {
        const a = i * invFreq[k], c = Math.cos(a), s = Math.sin(a), x1 = qkv[o + k], x2 = qkv[o + half + k]
        qkv[o + k] = x1 * c - x2 * s
        qkv[o + half + k] = x1 * s + x2 * c
      }
    }
  }

  let forwardPasses = 0
  /**
   * One forward pass with the subs parameterization: the distribution over the 50,257 real tokens at every
   * masked position. onAttn receives a block's attention averaged over heads (rows attend to columns).
   */
  async function denoise(ids: number[], sigma: number, onAttn?: (block: number, rows: number[][]) => void): Promise<Map<number, Float64Array>> {
    forwardPasses++
    const n = ids.length, emb = w('vocab_embed.embedding'), c = cond(sigma)
    let x = new Float32Array(n * D)
    for (let i = 0; i < n; i++) x.set(emb.subarray(ids[i] * D, (ids[i] + 1) * D), i * D)
    for (let b = 0; b < NB; b++) {
      const P = `blocks.${b}.`
      // shift, scale and gate for the attention half, then for the MLP half
      const mod = linear(c, 1, w(P + 'adaLN_modulation.weight'), CD, 6 * D, w(P + 'adaLN_modulation.bias'))
      const qkv = await par(normMod(x, n, w(P + 'norm1.weight'), mod, 0, 1), n, P + 'attn_qkv.weight', D, 3 * D, null)
      rotary(qkv, n)
      const o = new Float32Array(n * D), mean = onAttn ? Array.from({ length: n }, () => new Array<number>(n).fill(0)) : null
      const sc = new Float64Array(n)
      for (let h = 0; h < H; h++) for (let i = 0; i < n; i++) {
        const qo = i * 3 * D + h * DH
        let mx = -Infinity
        for (let j = 0; j < n; j++) {
          const ko = j * 3 * D + D + h * DH
          let s = 0
          for (let k = 0; k < DH; k++) s += qkv[qo + k] * qkv[ko + k]
          sc[j] = s / Math.sqrt(DH)
          if (sc[j] > mx) mx = sc[j]
        }
        let z = 0
        for (let j = 0; j < n; j++) { sc[j] = Math.exp(sc[j] - mx); z += sc[j] }
        for (let j = 0; j < n; j++) {
          const p = sc[j] / z, vo = j * 3 * D + 2 * D + h * DH, oo = i * D + h * DH
          if (mean) mean[i][j] += p / H
          for (let k = 0; k < DH; k++) o[oo + k] += p * qkv[vo + k]
        }
      }
      if (mean) onAttn!(b, mean)
      const att = await par(o, n, P + 'attn_out.weight', D, D, null)
      for (let i = 0; i < n; i++) for (let k = 0; k < D; k++) x[i * D + k] += mod[2 * D + k] * att[i * D + k]
      const hid = (await par(normMod(x, n, w(P + 'norm2.weight'), mod, 3, 4), n, P + 'mlp.0.weight', D, FF, P + 'mlp.0.bias')).map(gelu)
      const mlp = await par(hid, n, P + 'mlp.2.weight', FF, D, P + 'mlp.2.bias')
      for (let i = 0; i < n; i++) for (let k = 0; k < D; k++) x[i * D + k] += mod[5 * D + k] * mlp[i * D + k]
    }
    // the head, only where the input is masked: elsewhere subs puts all the probability on the input token
    const masked = ids.flatMap((id, i) => (id === MASK ? [i] : []))
    const mod = linear(c, 1, w('output_layer.adaLN_modulation.weight'), CD, 2 * D, w('output_layer.adaLN_modulation.bias'))
    const f = normMod(x, n, w('output_layer.norm_final.weight'), mod, 0, 1), rows = new Float32Array(masked.length * D)
    masked.forEach((p, r) => rows.set(f.subarray(p * D, (p + 1) * D), r * D))
    const logits = await par(rows, masked.length, 'output_layer.linear.weight', D, V, 'output_layer.linear.bias')
    const out = new Map<number, Float64Array>()
    masked.forEach((p, r) => {
      // the [MASK] logit is −∞: softmax over the real tokens only
      const z = logits.subarray(r * V, r * V + MASK), pr = new Float64Array(MASK)
      let mx = -Infinity, sum = 0
      for (let t = 0; t < MASK; t++) if (z[t] > mx) mx = z[t]
      for (let t = 0; t < MASK; t++) { pr[t] = Math.exp(z[t] - mx); sum += pr[t] }
      for (let t = 0; t < MASK; t++) pr[t] /= sum
      out.set(p, pr)
    })
    return out
  }

  /* ---------- tokens ---------- */
  const bpe = new Gpt2Bpe(readFileSync(`${CACHE}/gpt2/merges.txt`, 'utf8'))
  const text = (id: number) => symbolText(bpe.symbolOf(id))
  const r4 = (v: number) => +v.toFixed(4)
  function top(pr: Float64Array, k: number): number[] {
    const best: number[] = []
    for (let t = 0; t < pr.length; t++) {
      if (best.length === k && pr[t] <= pr[best[k - 1]]) continue
      best.push(t)
      best.sort((a, b) => pr[b] - pr[a])
      if (best.length > k) best.pop()
    }
    return best
  }
  /** mulberry32: a small seeded generator, uniform in [0, 1). */
  function rng(seed: number) {
    let a = seed >>> 0
    return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
  }

  /* ---------- MDLM's ancestral sampler ---------- */
  interface Reveal { pos: number; id: number; text: string; p: number }
  interface Step { t: number; s: number; input: number[]; masked: number[]; reveal: Reveal[]; probs: Map<number, Float64Array> }
  const EPS = 1e-5
  /** The log-linear schedule: σ(t) = −log(1 − (1 − 0.001) t), so a token is masked at time t with probability (1 − 0.001) t. */
  const moveChance = (t: number) => (1 - 1e-3) * t, sigmaOf = (t: number) => -Math.log(1 - moveChance(t))
  async function sample(steps: number, seed: number, onStep?: (st: Step) => void): Promise<{ ids: number[]; passes: number }> {
    const rand = rng(seed), x = new Array<number>(LEN).fill(MASK)
    let passes = 0, cache: Map<number, Float64Array> | null = null
    const predict = async (t: number) => {
      // without time conditioning the prediction depends on the tokens only: reuse it until one changes
      if (!cache || cfg.time_conditioning) { cache = await denoise(x, sigmaOf(t)); passes++ }
      return cache
    }
    for (let i = 0; i < steps; i++) {
      const t = 1 + (i * (EPS - 1)) / steps, s = 1 + ((i + 1) * (EPS - 1)) / steps
      const mt = moveChance(t), ms = moveChance(s), probs = await predict(t), input = [...x], reveal: Reveal[] = []
      for (const [pos, pr] of probs) {
        if (rand() < ms / mt) continue
        let u = rand(), id = 0
        for (; id < MASK - 1; id++) { u -= pr[id]; if (u < 0) break }
        x[pos] = id
        reveal.push({ pos, id, text: text(id), p: r4(pr[id]) })
      }
      onStep?.({ t, s, input, masked: [...probs.keys()], reveal, probs })
      if (reveal.length) cache = null
    }
    // noise removal: whatever is still masked takes the model's likeliest token
    if (x.includes(MASK)) {
      const probs = await predict(EPS), input = [...x], reveal: Reveal[] = []
      for (const [pos, pr] of probs) { const id = top(pr, 1)[0]; x[pos] = id; reveal.push({ pos, id, text: text(id), p: r4(pr[id]) }) }
      onStep?.({ t: EPS, s: 0, input, masked: [...probs.keys()], reveal, probs })
    }
    return { ids: x, passes }
  }

  const seedsArg = process.argv.indexOf('--seeds')
  if (seedsArg > 0) {
    for (const seed of process.argv[seedsArg + 1].split(',').map(Number)) {
      const t0 = Date.now(), r = await sample(RUN_STEPS, seed)
      console.log(`seed ${seed} (${r.passes} passes, ${Date.now() - t0} ms): ${JSON.stringify(bpe.decode(r.ids))}`)
    }
    for (const wk of workers) await wk.terminate()
    return
  }

  /* ---------- the run, frame by frame ---------- */
  const t0 = Date.now(), steps: Step[] = []
  const ran = await sample(RUN_STEPS, RUN_SEED, (st) => {
    steps.push(st)
    console.log(`run t ${st.t.toFixed(3)} → ${st.s.toFixed(3)}: ${st.masked.length} masked, revealed ${JSON.stringify(st.reveal.map((r) => r.text))}`)
  })
  // what the sampler must never do: change a position that was already unmasked
  for (const st of steps) st.input.forEach((id, p) => { if (id !== MASK && id !== ran.ids[p]) throw new Error(`position ${p} changed after it was unmasked`) })
  console.log(`run: ${JSON.stringify(bpe.decode(ran.ids))} (${ran.passes} passes, ${Date.now() - t0} ms)`)
  const frames = steps.map((st) => ({
    t: r4(st.t), s: r4(st.s), masked: st.masked, reveal: st.reveal,
    top: st.masked.map((pos) => { const pr = st.probs.get(pos)!; return { pos, cands: top(pr, 3).map((id) => [text(id), r4(pr[id])] as [string, number]) } }),
  }))

  /* ---------- one block's attention on the frame nearest to half masked ---------- */
  const attnFrame = steps.reduce((best, st, i) => (Math.abs(st.masked.length - LEN / 2) < Math.abs(steps[best].masked.length - LEN / 2) ? i : best), 0)
  let attnRows: number[][] = []
  await denoise(steps[attnFrame].input, sigmaOf(steps[attnFrame].t), (b, rows) => { if (b === ATTN_LAYER - 1) attnRows = rows })
  for (const row of attnRows) { const sum = row.reduce((a, v) => a + v, 0); if (Math.abs(sum - 1) > 1e-6) throw new Error(`attention row sums to ${sum}`) }
  console.log(`attention: block ${ATTN_LAYER} on frame ${attnFrame} (${steps[attnFrame].masked.length} of ${LEN} masked), rows sum to 1`)

  /* ---------- a real sentence, masked at three rates ---------- */
  const truth = bpe.encode(SENTENCE)
  if (truth.length !== LEN) throw new Error(`the sentence is ${truth.length} tokens, not ${LEN}`)
  const cases = []
  for (const rate of RATES) {
    const rand = rng(GUESS_SEED), order = truth.map((_, i) => i)
    for (let i = LEN - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [order[i], order[j]] = [order[j], order[i]] }
    const masked = order.slice(0, Math.round(rate * LEN)).sort((a, b) => a - b)
    const probs = await denoise(truth.map((id, i) => (masked.includes(i) ? MASK : id)), sigmaOf(rate))
    const out = masked.map((pos) => { const pr = probs.get(pos)!, best = top(pr, 1)[0]; return { pos, text: text(best), p: r4(pr[best]), pTrue: r4(pr[truth[pos]]), right: best === truth[pos] } })
    console.log(`guess at ${rate}: ${out.filter((o) => o.right).length} of ${out.length} right, mean p(true) ${(out.reduce((a, o) => a + o.pTrue, 0) / out.length).toFixed(3)}`)
    console.log('  ' + out.map((o) => `${JSON.stringify(text(truth[o.pos]))}→${JSON.stringify(o.text)}`).join(' '))
    cases.push({ rate, masked, out })
  }

  /* ---------- samples at several step counts, scored by GPT-2 small ---------- */
  const scorer = gpt2(loadSafetensors(`${CACHE}/gpt2/model.safetensors`), 12)
  function perplexity(ids: number[]): number {
    const lp = scorer(ids)
    let nll = 0
    for (let i = 1; i < ids.length; i++) nll -= lp[i - 1][ids[i]]
    return Math.exp(nll / (ids.length - 1))
  }
  const curve = []
  for (const n of CURVE_STEPS) {
    const ppl: number[] = [], passes: number[] = []
    let first = ''
    for (const seed of CURVE_SEEDS) {
      const r = await sample(n, seed), p = perplexity(r.ids), s = bpe.decode(r.ids)
      ppl.push(+p.toFixed(1)); passes.push(r.passes)
      if (seed === CURVE_SEEDS[0]) first = s
      console.log(`${n} steps, seed ${seed}: ${r.passes} passes, perplexity ${p.toFixed(1)}  ${JSON.stringify(s)}`)
    }
    curve.push({ steps: n, ppl, passes, sample: first })
  }
  for (const wk of workers) await wk.terminate()

  const out = {
    model: { name: 'MDLM', repo: REPO, layers: NB, hidden: D, heads: H, vocab: V, maskId: MASK, params, trainedLength: cfg.model_length, timeConditioned: cfg.time_conditioning },
    length: LEN,
    run: { seed: RUN_SEED, steps: RUN_STEPS, final: ran.ids.map((id) => ({ id, text: text(id) })), frames },
    guess: { tokens: truth.map((id) => ({ id, text: text(id) })), source: 'written for this page', cases },
    attn: { frame: attnFrame, layer: ATTN_LAYER, rows: attnRows.map((row) => row.map((v) => +v.toFixed(3))) },
    curve,
    scorer: 'GPT-2 small: exp of the mean negative log-likelihood of tokens 2…L, each given the sample’s tokens before it',
  }
  const path = new URL('../src/data/mdlm.json', import.meta.url)
  writeFileSync(path, JSON.stringify(out))
  console.log(`wrote src/data/mdlm.json: ${(JSON.stringify(out).length / 1024).toFixed(1)} KB, ${forwardPasses} forward passes, ${((Date.now() - t0) / 60000).toFixed(1)} min`)
}

if (isMainThread) await main()
