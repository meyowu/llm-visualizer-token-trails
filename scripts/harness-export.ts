/*
 * A long-running agent harness for real, offline, with Qwen3-1.7B (thinking off). The task, four KV-cache sizes
 * to work out from fact sheets, is kept in a progress file on disk. The harness runs sessions: each starts from an
 * empty context with the progress file, does the next unchecked item with lookup and calculate tools, and ends by
 * calling record_result, where the harness ends the session; a checker program then recomputes the value, ticks the item or writes the failure into the
 * file, and the next session starts. For comparison, one session is asked to do all four in a single context.
 * Records every call's context length. The browser never runs a model.
 *
 *   node scripts/harness-export.ts            (Node 23+, which runs TypeScript directly; about an hour on 4 cores)
 *
 * Needs ~/.cache/token-trails/qwen3/ (see scripts/qwen-model.ts). Writes src/data/harness.json.
 */
import { writeFileSync } from 'node:fs'
import type { Message } from './qwen-model.ts'
import { Session, tool, type ToolCall } from './qwen-agent.ts'

const MODELS: { name: string; layers: number; kv: number; dh: number; sheet: string }[] = [
  { name: 'GPT-2 small', layers: 12, kv: 12, dh: 64, sheet: 'GPT-2 small (OpenAI, 2019): 12 layers; 12 attention heads per layer, each also a key-value head; head dimension 64; d_model 768; 124M parameters.' },
  { name: 'LLaMA 3 8B', layers: 32, kv: 8, dh: 128, sheet: 'LLaMA 3 8B (Meta, 2024): 32 layers; 32 query heads and 8 key-value heads per layer (grouped-query attention); head dimension 128; d_model 4096; 8.0B parameters.' },
  { name: 'Phi-3 mini', layers: 32, kv: 32, dh: 96, sheet: 'Phi-3 mini (Microsoft, 2024): 32 layers; 32 attention heads per layer, each also a key-value head; head dimension 96; d_model 3072; 3.8B parameters.' },
  { name: 'Qwen3-1.7B', layers: 28, kv: 8, dh: 128, sheet: 'Qwen3-1.7B (Alibaba, 2025): 28 layers; 16 query heads and 8 key-value heads per layer (grouped-query attention); head dimension 128; d_model 2048; 1.7B parameters.' },
]
const truth = (m: (typeof MODELS)[number]) => 2 * m.layers * m.kv * m.dh * 2
const FORMULA = 'bytes per token = 2 (a key and a value) × layers × key-value heads × head dimension × 2 (bytes per bf16 number)'
const lookup = (name: string) => MODELS.find((m) => m.name.toLowerCase() === name.toLowerCase().trim())?.sheet ?? `No fact sheet for "${name}". Sheets: ${MODELS.map((m) => m.name).join(', ')}.`
const calculate = (expr: string) => {
  const e = String(expr).replace(/×/g, '*').replace(/,/g, '')
  if (!/^[\d\s+\-*/().]+$/.test(e)) return 'Only numbers and + - * / ( ) are allowed.'
  try { return String(Function(`"use strict"; return (${e})`)()) } catch { return 'Could not evaluate that.' }
}
const TOOLS = [
  tool('lookup', 'Return the fact sheet of a model.', { name: 'The model name.' }),
  tool('calculate', 'Evaluate an arithmetic expression with + - * / and parentheses.', { expression: 'The expression, e.g. "2 * 3".' }),
  tool('record_result', 'Write the result of one item into the progress file. The harness then checks it.', { item: 'The model name, as in the list.', bytes: 'The number of bytes per token.' }),
]

/* ---------- the progress file ---------- */
const state = MODELS.map((m) => ({ name: m.name, done: false, value: 0, note: '' }))
const progress = () => [
  '# Task: the KV cache per token, in bytes, of four models in bf16',
  `Formula: ${FORMULA}`,
  ...state.map((s) => (s.done ? `- [x] ${s.name}: ${s.value.toLocaleString('en-US')} bytes (checked)` : `- [ ] ${s.name}${s.note ? ` (${s.note})` : ''}`)),
].join('\n')
const INITIAL = progress()
const SYSTEM = 'You are one session of a long-running agent. Your memory between sessions is the progress file. Do exactly one unchecked item: look up the model, calculate with the formula, then call record_result. Do not do other items.'

const s = await Session.load()
const sessions: any[] = []
for (let n = 1; n <= 7 && state.some((x) => !x.done); n++) {
  const file = progress()
  const messages: Message[] = [{ role: 'system', content: SYSTEM }, { role: 'user', content: `PROGRESS.md:\n${file}\n\nDo the next unchecked item.` }]
  const calls: number[] = []
  let recorded: { item: string; bytes: number; ok: boolean; expected: number } | null = null
  console.log(`=== session ${n}\n${file}`)
  const run = (c: ToolCall) => {
    if (c.name === 'lookup') return lookup(c.arguments.name)
    if (c.name === 'calculate') return calculate(c.arguments.expression)
    if (c.name === 'record_result') {
      const it = state.find((x) => x.name.toLowerCase() === String(c.arguments.item).toLowerCase().trim())
      const bytes = Number(String(c.arguments.bytes).replace(/[^\d.]/g, ''))
      if (!it) return `No item named "${c.arguments.item}".`
      const m = MODELS.find((x) => x.name === it.name)!, ok = bytes === truth(m)
      recorded = { item: it.name, bytes, ok, expected: truth(m) }
      if (ok) { it.done = true; it.value = bytes; it.note = '' } else it.note = `last session recorded ${bytes.toLocaleString('en-US')}; the check failed, so redo it`
      return ok ? 'Recorded and checked. Session over.' : 'Recorded, but the check failed. Session over.'
    }
    return `Unknown tool: ${c.name}`
  }
  const r = s.loop(messages, TOOLS, run, { turns: 6, max: 160, requireFirst: true, onCall: (res) => calls.push(res.context), endsAfter: (c) => c.name === 'record_result' })
  sessions.push({ file, steps: r.steps.map((st) => ({ name: st.call.name, arg: Object.values(st.call.arguments).join(', '), result: st.result })), answer: r.answer, recorded, calls })
}

// one session that does everything in one context
const ALL_SYS = 'You are an agent. Do every item of the task: for each model, look up the model, calculate with the formula, then call record_result.'
const single: number[] = []
const singleState = MODELS.map((m) => ({ name: m.name, value: 0, ok: false }))
const one = s.loop([{ role: 'system', content: ALL_SYS }, { role: 'user', content: `PROGRESS.md:\n${INITIAL}\n\nDo all the items.` }], TOOLS, (c) => {
  if (c.name === 'record_result') {
    const it = singleState.find((x) => x.name.toLowerCase() === String(c.arguments.item).toLowerCase().trim())
    const bytes = Number(String(c.arguments.bytes).replace(/[^\d.]/g, ''))
    if (!it) return `No item named "${c.arguments.item}".`
    it.value = bytes; it.ok = bytes === truth(MODELS.find((m) => m.name === it.name)!)
    return it.ok ? 'Recorded and checked.' : 'Recorded, but the check failed.'
  }
  return c.name === 'lookup' ? lookup(c.arguments.name) : c.name === 'calculate' ? calculate(c.arguments.expression) : `Unknown tool: ${c.name}`
}, { turns: 16, max: 160, requireFirst: true, onCall: (res) => single.push(res.context), endsAfter: () => singleState.every((x) => x.value > 0) })
s.close()

writeFileSync(new URL('../src/data/harness.json', import.meta.url), JSON.stringify({
  model: 'Qwen3-1.7B', system: SYSTEM, formula: FORMULA,
  models: MODELS.map((m) => ({ name: m.name, sheet: m.sheet, bytes: truth(m) })),
  tools: TOOLS.map((t) => ({ name: t.function.name, description: t.function.description })),
  sessions, final: progress(),
  single: { system: ALL_SYS, calls: single, steps: one.steps.map((st) => ({ name: st.call.name, arg: Object.values(st.call.arguments).join(', '), result: st.result })), results: singleState, answer: one.answer },
}))
console.log('wrote src/data/harness.json')
