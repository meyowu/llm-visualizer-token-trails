/*
 * MCP and Skills for real, offline, with Qwen3-1.7B (thinking off). Four MCP servers (files, git, calendar, web;
 * written here in the shape an MCP server's tools/list returns: name, description, inputSchema) are turned into the
 * model's tool schemas, as a host does. Records each server's tokens in the system prompt, and which tool the model
 * calls for six requests when it is given only the server that serves them, two servers, and all four (its
 * probability of the right tool's name where it writes the name). Then Skills: five skills listed by name and
 * description, a load_skill tool, a request that one skill covers, the skill's body loaded into the context, and the
 * answer next to the same request without the skill. The browser never runs a model.
 *
 *   node scripts/mcp-export.ts            (Node 23+, which runs TypeScript directly; about an hour on 4 cores)
 *
 * Needs ~/.cache/token-trails/qwen3/ (see scripts/qwen-model.ts). Writes src/data/mcp.json.
 */
import { readFileSync, writeFileSync } from 'node:fs'
import { chatPrompt, pyJson, type Message, type ToolSpec } from './qwen-model.ts'
import { Session, tool } from './qwen-agent.ts'

type McpTool = { name: string; description: string; inputSchema: object }
const T = (name: string, description: string, props: Record<string, string>): McpTool => ({ name, description, inputSchema: tool(name, description, props).function.parameters })
const SERVERS: { name: string; tools: McpTool[] }[] = [
  { name: 'files', tools: [
    T('read_file', 'Read a text file and return its contents.', { path: 'Path of the file.' }),
    T('write_file', 'Write text to a file, replacing it if it exists.', { path: 'Path of the file.', content: 'The new contents.' }),
    T('list_directory', 'List the files and folders in a directory.', { path: 'Path of the directory.' }),
    T('search_files', 'Find files whose names match a glob pattern.', { pattern: 'A glob such as "**/*.md".' }),
    T('move_file', 'Move or rename a file.', { source: 'Current path.', destination: 'New path.' }),
  ] },
  { name: 'git', tools: [
    T('git_status', 'Show which files are modified, staged or untracked.', { repo: 'Path of the repository.' }),
    T('git_diff', 'Show the changes not yet staged.', { repo: 'Path of the repository.' }),
    T('git_log', 'Show recent commits with their messages.', { repo: 'Path of the repository.', count: 'How many commits.' }),
    T('git_commit', 'Record the staged changes with a message.', { repo: 'Path of the repository.', message: 'The commit message.' }),
    T('git_create_branch', 'Create a new branch.', { repo: 'Path of the repository.', name: 'Name of the branch.' }),
  ] },
  { name: 'calendar', tools: [
    T('list_events', 'List calendar events between two dates.', { start: 'First day, YYYY-MM-DD.', end: 'Last day, YYYY-MM-DD.' }),
    T('create_event', 'Add an event to the calendar.', { title: 'Title of the event.', start: 'Start, YYYY-MM-DD HH:MM.', minutes: 'Length in minutes.' }),
    T('delete_event', 'Remove an event from the calendar.', { id: 'The event id.' }),
    T('find_free_time', 'Find free slots of a given length on a day.', { day: 'The day, YYYY-MM-DD.', minutes: 'Length in minutes.' }),
  ] },
  { name: 'web', tools: [
    T('web_search', 'Search the web and return the top results with their URLs.', { query: 'The search query.' }),
    T('fetch_url', 'Download a web page and return its text.', { url: 'The URL.' }),
    T('get_weather', 'Current weather and forecast for a city.', { city: 'The city.' }),
  ] },
]
/** What a host does with tools/list: each MCP tool becomes a function schema in the model's prompt. */
const asSpec = (t: McpTool): ToolSpec => ({ type: 'function', function: { name: t.name, description: t.description, parameters: t.inputSchema } })
const REQUESTS: { text: string; server: string; tool: string }[] = [
  { text: 'What changed in the repository at ./site since the last commit?', server: 'git', tool: 'git_diff' },
  { text: 'Show me the last five commits in ./site.', server: 'git', tool: 'git_log' },
  { text: 'Am I free for an hour on 2026-12-14?', server: 'calendar', tool: 'find_free_time' },
  { text: 'Put lunch with Sam on my calendar on 2026-12-15 at 12:30 for an hour.', server: 'calendar', tool: 'create_event' },
  { text: 'Open notes/todo.md and tell me what is on it.', server: 'files', tool: 'read_file' },
  { text: 'Find every Markdown file in the project.', server: 'files', tool: 'search_files' },
]
const SYSTEM = 'You are an assistant with tools from connected MCP servers. Call the one tool that does what the user asks.'

/**
 * Where a greedy reply writes a name (until its closing quote): the probability of the whole name (each token's, multiplied)
 * and the token where the model was least sure, with what it had written of the name before it and its top choices there.
 */
function choicePoint(top: { text: string; p: number }[][]) {
  let prefix = '', p = 1, at = { prefix: '', options: [] as [string, number][], min: 2 }
  for (const t of top) {
    const piece = t[0].text
    if (piece.includes('"')) break
    if (t[0].p < at.min) at = { prefix, options: t.slice(0, 4).map((c) => [c.text, c.p]), min: t[0].p }
    p *= t[0].p; prefix += piece
  }
  return { p: Math.round(p * 1000) / 1000, prefix: at.prefix, options: at.options }
}

const s = await Session.load()
/** `--skills-only` reruns only the Skills part and keeps the rest of an existing src/data/mcp.json. */
const OLD = process.argv.includes('--skills-only') ? JSON.parse(readFileSync(new URL('../src/data/mcp.json', import.meta.url), 'utf8')) : null
const sets = OLD ? [] : [
  { name: 'one server', servers: (r: { server: string }) => [r.server] },
  { name: 'two servers', servers: (r: { server: string }) => (r.server === 'calendar' ? ['calendar', 'web'] : ['files', 'git']) },
  { name: 'four servers', servers: () => ['files', 'git', 'calendar', 'web'] },
]
const selection = OLD ? OLD.selection : sets.map((set) => ({
  name: set.name,
  runs: REQUESTS.map((r) => {
    const tools = SERVERS.filter((sv) => set.servers(r).includes(sv.name)).flatMap((sv) => sv.tools.map(asSpec))
    const res = s.call([{ role: 'system', content: SYSTEM }, { role: 'user', content: r.text }], tools, { force: '<tool_call>\n{"name": "', max: 40, keepTop: 6 })
    const name = res.text.match(/\{"name": "([\w-]+)"/)?.[1] ?? ''
    const c = choicePoint(res.top ?? [])
    console.log(`${set.name} | ${r.text} → ${name} (p ${c.p}; at "${c.prefix}": ${JSON.stringify(c.options.slice(0, 3))})`)
    return { request: r.text, expected: r.tool, called: name, ok: name === r.tool, tools: tools.length, context: res.context, p: c.p, prefix: c.prefix, choice: c.options }
  }),
}))

// Skills: names and descriptions up front, a body only when loaded
const SKILLS = [
  { name: 'commit-message', description: 'Write a git commit message in this team’s house style. Use when asked for a commit message.', body: [
    '# Commit messages',
    'Follow this format exactly:',
    '1. A subject line in the imperative mood ("Add", "Fix", "Remove"), at most 50 characters, no full stop.',
    '2. A blank line.',
    '3. A body of one to three lines saying why the change was made, not what the diff shows.',
    '4. A last line "Refs: #<issue>" when the request names an issue.',
    'Never write "This commit". Never use emoji.',
    'Reply with the commit message itself as plain text; it is not a tool to call.',
  ].join('\n') },
  { name: 'release-notes', description: 'Turn merged pull requests into release notes grouped by Added, Fixed and Changed.', body: '' },
  { name: 'sql-review', description: 'Review a SQL query for correctness and performance before it runs on production.', body: '' },
  { name: 'meeting-notes', description: 'Turn a meeting transcript into decisions, owners and dates.', body: '' },
  { name: 'pdf-forms', description: 'Fill in PDF forms field by field from data the user gives.', body: '' },
]
const LOAD = tool('load_skill', 'Load a skill’s full instructions into the conversation. Call it before doing a task that a skill covers.', { name: 'The skill’s name.' })
const skillList = SKILLS.map((k) => `- ${k.name}: ${k.description}`).join('\n')
const SKILL_SYS = `You are a coding assistant. These skills are available; load one with load_skill before a task it covers.\n\n${skillList}`
const ASK = 'Write the commit message for this change. It fixes issue 412: the sidebar list for a model family would not fold while one of its models was open, because the click opened the page instead.'
const sk: Message[] = [{ role: 'system', content: SKILL_SYS }, { role: 'user', content: ASK }]
// first unforced: does the model call load_skill at all, and with which name?
const free = s.call(sk, [LOAD], { max: 60, keepTop: 6 })
console.log('unforced: ' + free.text)
let acc = '', at = -1
;(free.top ?? []).forEach((_, i) => { if (at < 0 && /"arguments": \{"name": "$/.test(acc)) at = i; acc += free.top![i][0].text })
const freeLoad = free.toolCalls.find((c) => c.name === 'load_skill')?.arguments.name ?? ''
// then forced to load_skill, as a server does when the tool is required: only the name is the model's
const pick = s.call(sk, [LOAD], { force: '<tool_call>\n{"name": "load_skill", "arguments": {"name": "', max: 30, keepTop: 6 })
const loaded = pick.text.match(/"arguments": \{"name": "([\w-]+)"/)?.[1] ?? ''
const pickAt = choicePoint(pick.top ?? [])
console.log('skill picked: ' + loaded + ' ' + JSON.stringify(pickAt))
const body = SKILLS.find((k) => k.name === loaded)?.body || `No skill named ${loaded}.`
sk.push({ role: 'assistant', content: '', tool_calls: [{ name: 'load_skill', arguments: { name: loaded } }] }, { role: 'tool', content: body })
const withSkill = s.call(sk, [LOAD], { max: 120 })
console.log('--- with the skill\n' + withSkill.text)
const without = s.call([{ role: 'system', content: 'You are a coding assistant.' }, { role: 'user', content: ASK }], [], { max: 120 })
console.log('--- without\n' + without.text)
// every body inline instead: what the system prompt would cost if each skill were as long as the loaded one
const allInline = s.tokens(chatPrompt([{ role: 'system', content: `You are a coding assistant. Follow these skills.\n\n${SKILLS.map((k) => `## ${k.name}\n${SKILLS[0].body}`).join('\n\n')}` }, { role: 'user', content: ASK }], { generation: false }))
s.close()

writeFileSync(new URL('../src/data/mcp.json', import.meta.url), JSON.stringify({
  model: 'Qwen3-1.7B', system: SYSTEM,
  // a tool's tokens as the chat template writes it: a new line and its schema in json.dumps spacing
  servers: SERVERS.map((sv) => ({ name: sv.name, tools: sv.tools.map((t) => ({ name: t.name, description: t.description, tokens: s.tokens('\n' + pyJson(asSpec(t))) })) })),
  budget: (() => {
    const sys = s.tokens(chatPrompt([{ role: 'system', content: SYSTEM }], { generation: false }))
    const all = SERVERS.flatMap((sv) => sv.tools.map(asSpec)), withTools = s.tokens(chatPrompt([{ role: 'system', content: SYSTEM }], { tools: all, generation: false }))
    const schemas = all.reduce((a, t) => a + s.tokens('\n' + pyJson(t)), 0)
    return { system: sys, template: withTools - sys - schemas, schemas }
  })(),
  example: { listed: SERVERS[1].tools[1], spec: asSpec(SERVERS[1].tools[1]) },
  requests: REQUESTS, selection,
  skills: {
    system: SKILL_SYS, list: SKILLS.map((k) => ({ name: k.name, description: k.description, tokens: s.tokens(`- ${k.name}: ${k.description}`) })), request: ASK,
    choice: pickAt, loaded, free: { text: free.text, loaded: freeLoad, choice: at >= 0 ? choicePoint(free.top!.slice(at)) : null }, body, bodyTokens: s.tokens(body),
    listTokens: s.tokens(skillList), allInlineTokens: allInline,
    withSkill: withSkill.content, without: without.content,
    context: { listed: s.tokens(chatPrompt(sk.slice(0, 2), { tools: [LOAD], generation: false })), loaded: s.tokens(chatPrompt(sk, { tools: [LOAD], generation: false })) },
  },
}))
console.log('wrote src/data/mcp.json')
