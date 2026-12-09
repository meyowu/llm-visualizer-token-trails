/*
 * Prefix caching on real prompts: Qwen3-1.7B's tokenizer and chat template turn requests into token ids, and the
 * page finds what they share (block by block, as a serving engine does). Three sets of requests:
 * six questions to one agent (the same system prompt and tool schemas), a timestamp written at the top of the
 * system prompt or after the question, and the calls of the real agent run on the Context engineering page
 * (scripts/context-export.ts): its first call, its second, the follow-up on the full context, on the context with
 * old tool results cleared, and on the compacted one. Only the tokenizer runs; no model.
 *
 *   node scripts/prefix-export.ts            (Node 23+, which runs TypeScript directly; a few seconds)
 *
 * Needs ~/.cache/token-trails/qwen3/ (tokenizer.json, config.json) and ~/.cache/token-trails/context-main.json
 * (written by scripts/context-export.ts). Writes src/data/prefix.json.
 */
import { readFileSync, writeFileSync } from 'node:fs'
import { QwenTokenizer, chatPrompt, type Message } from './qwen-model.ts'
import { tool } from './qwen-agent.ts'

const HOME = `${process.env.HOME}/.cache/token-trails`
const tok = new QwenTokenizer(`${HOME}/qwen3`)
const cfg = JSON.parse(readFileSync(`${HOME}/qwen3/config.json`, 'utf8'))
const ctxData = JSON.parse(readFileSync(new URL('../src/data/context.json', import.meta.url), 'utf8'))
const main = JSON.parse(readFileSync(`${HOME}/context-main.json`, 'utf8')) as { messages: Message[] }

// the Context engineering run's tools and prompts, as scripts/context-export.ts wrote them
const TOOLS = [
  tool('list_files', 'List the files in a directory of the repository.', { dir: 'The directory, e.g. "scripts".' }),
  tool('read_file', 'Return the header comment of a file in the repository.', { path: 'The file path, e.g. "scripts/example.ts".' }),
]
const SYSTEM: string = ctxData.system, FOLLOW: string = ctxData.follow
const prompt = (m: Message[]) => chatPrompt(m, { tools: TOOLS })

/** Every request as token ids; every id used gets its text once, in `pieces`. */
const pieces: Record<number, string> = {}
const ids = (text: string) => { const r = tok.encode(text); for (const i of r) pieces[i] ??= tok.piece(i); return r }
const req = (label: string, m: Message[]) => ({ label, ids: ids(prompt(m)) })

// 1. six questions to the same agent
const QUESTIONS = [
  'Which export scripts run Qwen3-1.7B?',
  'What does rag-export.ts write?',
  'How long does think-export.ts take to run?',
  'Which model drafts tokens in spec-export.ts?',
  'Where does mdlm-export.ts keep its weights?',
  'Does tools-export.ts use a JSON schema?',
]
const shared = QUESTIONS.map((q, i) => req(`user ${i + 1}`, [{ role: 'system', content: SYSTEM }, { role: 'user', content: q }]))

// 2. a timestamp at the top of the system prompt, or after the question (the tool schemas follow the system prompt)
const TIMES = ['2026-12-09 14:03:12', '2026-12-09 14:03:41']
const timestamp = {
  top: TIMES.map((t, i) => req(`request ${i + 1}`, [{ role: 'system', content: `Current time: ${t}.\n${SYSTEM}` }, { role: 'user', content: QUESTIONS[0] }])),
  end: TIMES.map((t, i) => req(`request ${i + 1}`, [{ role: 'system', content: SYSTEM }, { role: 'user', content: `${QUESTIONS[0]}\nCurrent time: ${t}.` }])),
}

// 3. the agent run's calls
const M = main.messages
const lastTool = M.map((m) => m.role).lastIndexOf('tool')
const cleared: Message[] = M.map((m, i) => (m.role === 'tool' && i !== lastTool ? { role: 'tool', content: '[cleared: an old tool result]' } : m))
const compactStart: Message[] = [{ role: 'system', content: SYSTEM }, { role: 'user', content: `Summary of the conversation so far:\n${ctxData.summary.text}` }, { role: 'assistant', content: 'Understood. I will continue from the summary.' }]
const follow: Message = { role: 'user', content: FOLLOW }
const agent = [
  req('call 1', M.slice(0, 2)),
  req('call 2', M.slice(0, lastTool + 1)),
  req('follow-up, full', [...M, follow]),
  req('follow-up, cleared', [...cleared, follow]),
  req('follow-up, compacted', [...compactStart, follow]),
]

// the model's sizes, for the arithmetic on the page: KV bytes per token (bf16) and multiply-adds per token (no embeddings)
const L = cfg.num_hidden_layers, D = cfg.hidden_size, H = cfg.num_attention_heads, KV = cfg.num_key_value_heads, DH = cfg.head_dim, FF = cfg.intermediate_size
const perLayer = D * H * DH + 2 * D * KV * DH + H * DH * D + 3 * D * FF
const sizes = { layers: L, kvHeads: KV, headDim: DH, kvBytes: L * 2 * KV * DH * 2, params: L * perLayer, vocab: cfg.vocab_size }

writeFileSync(new URL('../src/data/prefix.json', import.meta.url), JSON.stringify({ model: 'Qwen3-1.7B', sizes, questions: QUESTIONS, times: TIMES, shared, timestamp, agent, fed: [ctxData.full.fed, ctxData.cleared.fed, ctxData.compact.fed], pieces }))
for (const r of [...shared, ...timestamp.top, ...timestamp.end, ...agent]) console.log(r.label.padEnd(22), r.ids.length)
console.log('wrote src/data/prefix.json', sizes)
