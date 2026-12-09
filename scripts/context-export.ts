/*
 * Context engineering for real, offline, with Qwen3-1.7B (thinking off): an agent answers a question about this
 * site's own export scripts with two tools, list_files and read_file (which returns a script's header comment, as
 * written in this repository); the question needs every header read. Records every call's context by part (system prompt, tool schemas, the question,
 * the model's turns, tool results), then two ways to make room: clearing old tool results, and compaction (the
 * model summarizes the run, and a fresh context starts from that summary). A follow-up question is answered from
 * the full context and from the compacted one. The browser never runs a model.
 *
 *   node scripts/context-export.ts            (Node 23+, which runs TypeScript directly; about 30 minutes on 4 cores)
 *
 * Needs ~/.cache/token-trails/qwen3/ (see scripts/qwen-model.ts). Writes src/data/context.json.
 */
import { readFileSync, writeFileSync } from 'node:fs'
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
const FOLLOW = 'Which of those scripts also uses a second model, and which model is it?'
const COMPACT = 'Your context is nearly full. Write a short summary of this conversation so far for yourself to continue from: the question, what you looked at, and what you found. Keep only what is needed.'

const s = await Session.load()
const calls: { context: number; fed: number; output: number; parts: { kind: string; tokens: number }[]; text: string }[] = []
const record = (r: CallResult, m: Message[]) => calls.push({ context: r.context, fed: r.fed, output: r.output, parts: s.parts(m, TOOLS), text: r.text })
const messages: Message[] = [{ role: 'system', content: SYSTEM }, { role: 'user', content: QUESTION }]
const loop = s.loop(messages, TOOLS, run, { turns: 10, requireFirst: true, onCall: record })
messages.push({ role: 'assistant', content: loop.answer })

// the follow-up, with everything still in the context
const fullMsgs: Message[] = [...messages, { role: 'user', content: FOLLOW }]
const full = s.call(fullMsgs, TOOLS)
console.log('--- follow-up, full context\n' + full.text)

// clearing: every tool result but the last becomes a one-line stub
const lastTool = messages.map((m) => m.role).lastIndexOf('tool')
const cleared: Message[] = messages.map((m, i) => (m.role === 'tool' && i !== lastTool ? { role: 'tool', content: '[cleared: an old tool result]' } : m))

const clearedMsgs: Message[] = [...cleared, { role: 'user', content: FOLLOW }]
const clearedAns = s.call(clearedMsgs, TOOLS)
console.log('--- follow-up, cleared\n' + clearedAns.text)

// compaction: the model writes a summary, and a fresh context starts from it
const sum = s.call([...messages, { role: 'user', content: COMPACT }], TOOLS, { max: 200 })
console.log('--- summary\n' + sum.text)
const compactMsgs: Message[] = [{ role: 'system', content: SYSTEM }, { role: 'user', content: `Summary of the conversation so far:\n${sum.content}` }, { role: 'assistant', content: 'Understood. I will continue from the summary.' }, { role: 'user', content: FOLLOW }]
const compact = s.call(compactMsgs, TOOLS)
console.log('--- follow-up, compacted\n' + compact.text)
s.close()

const sum3 = (ps: { tokens: number }[]) => ps.reduce((a, p) => a + p.tokens, 0)
writeFileSync(new URL('../src/data/context.json', import.meta.url), JSON.stringify({
  model: 'Qwen3-1.7B', system: SYSTEM, question: QUESTION, follow: FOLLOW, compactPrompt: COMPACT,
  tools: TOOLS.map((t) => ({ name: t.function.name, description: t.function.description })),
  files: FILES.map((f) => ({ path: `scripts/${f}`, tokens: s.tokens(header(f)) })),
  steps: loop.steps.map((st) => ({ name: st.call.name, arg: Object.values(st.call.arguments)[0] ?? '', tokens: s.tokens(st.result), result: st.result.slice(0, 400) })),
  answer: loop.answer, calls,
  full: { parts: s.parts(fullMsgs, TOOLS), answer: full.content },
  cleared: { parts: s.parts(clearedMsgs, TOOLS), total: sum3(s.parts(clearedMsgs, TOOLS)), answer: clearedAns.content },
  summary: { text: sum.content, output: sum.output },
  compact: { parts: s.parts(compactMsgs, TOOLS), answer: compact.content },
  totals: { full: sum3(s.parts(fullMsgs, TOOLS)), compact: sum3(s.parts(compactMsgs, TOOLS)), fedAll: calls.reduce((a, c) => a + c.fed, 0), contextAll: calls.reduce((a, c) => a + c.context, 0) },
}))
console.log('wrote src/data/context.json')
