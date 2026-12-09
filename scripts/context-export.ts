/*
 * Context engineering for real, offline, with Qwen3-1.7B (thinking off): an agent answers a question about this
 * site's own export scripts with two tools, list_files and read_file (which returns a script's header comment, as
 * written in this repository); the question needs every header read. Records every call's context by part (system prompt, tool schemas, the question,
 * the model's turns, tool results), then two ways to make room: clearing old tool results, and compaction (the
 * model summarizes the run, and a fresh context starts from that summary). A follow-up question is answered from
 * the full context, the cleared one and the compacted one, each as an agent loop again (the model may re-read files). The browser never runs a model.
 *
 *   node scripts/context-export.ts            (Node 23+, which runs TypeScript directly; about 2–3 hours on 4 slow cores)
 *
 * Needs ~/.cache/token-trails/qwen3/ (see scripts/qwen-model.ts). Writes src/data/context.json.
 */
import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { homedir } from 'node:os'
import type { Message } from './qwen-model.ts'
import { Session, tool, type CallResult } from './qwen-agent.ts'

const FILES = ['react-export.ts', 'tools-export.ts', 'think-export.ts', 'rag-export.ts', 'multi-export.ts', 'mdlm-export.ts']
/** A script's header comment, the block before its first import, as the file has it. */
const header = (f: string) => {
  const s = readFileSync(new URL(`./${f}`, import.meta.url), 'utf8')
  return s.slice(s.indexOf('/*'), s.indexOf('*/') + 2)
}
const TOOLS = [
  tool('list_files', 'List the files in a directory of the repository.', { dir: 'The directory, e.g. "scripts".' }),
  tool('read_file', 'Return the header comment of a file in the repository.', { path: 'The file path, e.g. "scripts/example.ts".' }),
]
const run = (c: { name: string; arguments: Record<string, string> }) => {
  if (c.name === 'list_files') return String(c.arguments.dir ?? '').replace(/\/$/, '') === 'scripts' ? FILES.map((f) => `scripts/${f}`).join('\n') : 'No such directory. Try "scripts".'
  if (c.name === 'read_file') { const f = String(c.arguments.path ?? '').replace(/^scripts\//, ''); return FILES.includes(f) ? header(f) : `No such file: ${c.arguments.path}` }
  return `Unknown tool: ${c.name}`
}

const SYSTEM = 'You are a coding agent working in the Token Trails repository. A file\'s header comment says what it does and which models it runs. Read every file you need with the tools before you answer. Answer in one or two sentences.'
const QUESTION = `The export scripts are ${FILES.map((f) => `scripts/${f}`).join(', ')}. Read the header of each one and tell me which of them run Qwen3-1.7B.`
const FOLLOW = 'In rag-export.ts, how many layers does the embedding model have, and what is it called?'
const COMPACT = 'Your context is nearly full. Write a short summary of this conversation so far for yourself to continue from: the question, what you looked at, and what you found. Keep only what is needed.'

const s = await Session.load()
const calls: { context: number; fed: number; output: number; parts: { kind: string; tokens: number }[]; text: string }[] = []
const record = (r: CallResult, m: Message[]) => calls.push({ context: r.context, fed: r.fed, output: r.output, parts: s.parts(m, TOOLS), text: r.text })
const messages: Message[] = [{ role: 'system', content: SYSTEM }, { role: 'user', content: QUESTION }]
// the first question is greedy and slow: kept in the cache, so a rerun of the follow-ups starts from it
const MAIN = `${homedir()}/.cache/token-trails/context-main.json`
type Main = { messages: Message[]; calls: typeof calls; steps: ReturnType<typeof s.loop>['steps']; answer: string }
let loop: Main
if (existsSync(MAIN) && process.argv.includes('--follow-only')) {
  loop = JSON.parse(readFileSync(MAIN, 'utf8')) as Main
  messages.splice(0, messages.length, ...loop.messages)
  calls.push(...loop.calls)
} else {
  const r = s.loop(messages, TOOLS, run, { turns: 10, requireFirst: true, onCall: record })
  messages.push({ role: 'assistant', content: r.answer })
  loop = { messages, calls, steps: r.steps, answer: r.answer }
  writeFileSync(MAIN, JSON.stringify(loop))
}

// the follow-up on three contexts; each is an agent loop again, so the model may re-read what is gone
type Follow = { parts: { kind: string; tokens: number }[]; reads: string[]; readTokens: number; calls: number; fed: number; answer: string }
const follow = (start: Message[]): Follow => {
  const parts = s.parts([...start, { role: 'user', content: FOLLOW }], TOOLS)
  const m: Message[] = [...start, { role: 'user', content: FOLLOW }]
  let n = 0, fed = 0
  const r = s.loop(m, TOOLS, run, { turns: 8, onCall: (c) => { n++; fed += c.fed } })
  return { parts, reads: r.steps.map((st) => String(Object.values(st.call.arguments)[0] ?? '')), readTokens: r.steps.reduce((a, st) => a + s.tokens(st.result), 0), calls: n, fed, answer: r.answer }
}
const full = follow(messages)
console.log('--- follow-up, full context', full.reads, '\n' + full.answer)

// clearing: every tool result but the last becomes a one-line stub
const lastTool = messages.map((m) => m.role).lastIndexOf('tool')
const cleared: Message[] = messages.map((m, i) => (m.role === 'tool' && i !== lastTool ? { role: 'tool', content: '[cleared: an old tool result]' } : m))
const clearedAns = follow(cleared)
console.log('--- follow-up, cleared', clearedAns.reads, '\n' + clearedAns.answer)

// compaction: the model writes a summary, and a fresh context starts from it
const sum = s.call([...messages, { role: 'user', content: COMPACT }], TOOLS, { max: 200 })
console.log('--- summary\n' + sum.text)
const compactStart: Message[] = [{ role: 'system', content: SYSTEM }, { role: 'user', content: `Summary of the conversation so far:\n${sum.content}` }, { role: 'assistant', content: 'Understood. I will continue from the summary.' }]
const compact = follow(compactStart)
console.log('--- follow-up, compacted', compact.reads, '\n' + compact.answer)
s.close()

const sum3 = (ps: { tokens: number }[]) => ps.reduce((a, p) => a + p.tokens, 0)
writeFileSync(new URL('../src/data/context.json', import.meta.url), JSON.stringify({
  model: 'Qwen3-1.7B', system: SYSTEM, question: QUESTION, follow: FOLLOW, compactPrompt: COMPACT,
  tools: TOOLS.map((t) => ({ name: t.function.name, description: t.function.description })),
  files: FILES.map((f) => ({ path: `scripts/${f}`, tokens: s.tokens(header(f)), mentions: header(f).includes('Qwen3-1.7B') })),
  steps: loop.steps.map((st) => ({ name: st.call.name, arg: Object.values(st.call.arguments)[0] ?? '', tokens: s.tokens(st.result), result: st.result.slice(0, 400) })),
  answer: loop.answer, calls,
  full, cleared: clearedAns, summary: { text: sum.content, output: sum.output }, compact,
  totals: { full: sum3(full.parts), cleared: sum3(clearedAns.parts), compact: sum3(compact.parts), fedAll: calls.reduce((a, c) => a + c.fed, 0), contextAll: calls.reduce((a, c) => a + c.context, 0) },
}))
console.log('wrote src/data/context.json')
