/*
 * Agent plumbing over scripts/qwen-model.ts for the Agents exports: one model call at a time with the KV cache kept
 * between calls (a call whose prompt starts like the last one only feeds what is new, as a server's prompt cache
 * does), tool calls parsed from the reply, an agent loop, and token counts of a context by part. Calls are greedy
 * with thinking off, so they give the same text as calls from an empty cache.
 */
import { Qwen, chatPrompt, type Message, type ToolSpec } from './qwen-model.ts'

export type ToolCall = { name: string; arguments: Record<string, any> }
export interface CallResult { text: string; content: string; toolCalls: ToolCall[]; context: number; output: number; fed: number; top?: { text: string; p: number }[][] }

export const tool = (name: string, description: string, props: Record<string, string>, required = Object.keys(props)): ToolSpec => ({
  type: 'function',
  function: { name, description, parameters: { type: 'object', properties: Object.fromEntries(Object.entries(props).map(([k, d]) => [k, { type: 'string', description: d }])), required } },
})

export class Session {
  /** The prompt text now in the cache. */
  private cached = ''
  q: Qwen
  constructor(q: Qwen) { this.q = q }
  static async load() { return new Session(await Qwen.load(`${process.env.HOME}/.cache/token-trails/qwen3`)) }
  tokens(text: string) { return this.q.tok.encode(text).length }
  /**
   * One call. The cache is cut back to the last message boundary (<|im_start|>, a special token, so the text before it
   * tokenizes the same alone) that this prompt shares with the cached one, and only the rest is fed. `force` makes
   * the reply start with that text (as tool_choice="required" does with "<tool_call>\n").
   */
  call(messages: Message[], tools: ToolSpec[] = [], o: { force?: string; max?: number; keepTop?: number } = {}): CallResult {
    const prompt = chatPrompt(messages, { tools }) + (o.force ?? '')
    let n = 0
    while (n < prompt.length && n < this.cached.length && prompt[n] === this.cached[n]) n++
    const cut = prompt.lastIndexOf('<|im_start|>', n - 1)
    const keep = cut > 0 ? this.tokens(prompt.slice(0, cut)) : 0
    if (keep > this.q.ids.length) throw new Error('cache shorter than its text')
    this.q.truncate(keep)
    const rest = prompt.slice(Math.max(cut, 0))
    const g = this.q.generate(rest, { max: o.max ?? 300, keepTop: o.keepTop })
    // the cache holds the reply too; it is kept only up to the prompt, since the next prompt writes the reply its own way
    this.q.truncate(this.tokens(prompt)); this.cached = prompt
    const text = (o.force ?? '') + g.text
    const toolCalls = [...text.matchAll(/<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/g)].map((m) => { try { const c = JSON.parse(m[1]); return { name: String(c.name ?? 'invalid'), arguments: c.arguments ?? {} } } catch { return { name: 'invalid', arguments: { raw: m[1] } } } })
    // a reply cut off inside a tool call is a call that could not be read, not an answer
    if (/<tool_call>(?![\s\S]*<\/tool_call>)/.test(text)) toolCalls.push({ name: 'invalid', arguments: { raw: text.slice(text.lastIndexOf('<tool_call>')) } })
    return {
      text, content: text.replace(/<tool_call>[\s\S]*?<\/tool_call>/g, '').trim(), toolCalls,
      context: this.tokens(prompt) - (o.force ? this.tokens(o.force) : 0), output: g.steps.length, fed: this.tokens(rest),
      top: o.keepTop ? g.steps.map((s) => s.top) : undefined,
    }
  }
  /**
   * An agent loop: call, run the tool calls, append the results, until a reply has no tool call (or `turns` run out).
   * `onCall` sees every call with the messages it was given.
   */
  loop(messages: Message[], tools: ToolSpec[], run: (c: ToolCall) => string, o: { turns?: number; requireFirst?: boolean; max?: number; onCall?: (r: CallResult, m: Message[]) => void; endsAfter?: (c: ToolCall) => boolean } = {}) {
    const steps: { call: ToolCall; result: string }[] = []
    for (let i = 0; i < (o.turns ?? 8); i++) {
      const r = this.call(messages, tools, { force: o.requireFirst && i === 0 ? '<tool_call>\n' : '', max: o.max })
      o.onCall?.(r, messages.slice())
      console.log(`--- call ${i + 1}: ${r.context} in (${r.fed} fed), ${r.output} out\n${r.text}`)
      if (!r.toolCalls.length) return { messages, steps, answer: r.content, ended: false }
      messages.push({ role: 'assistant', content: r.content, tool_calls: r.toolCalls })
      for (const c of r.toolCalls) {
        const result = run(c); steps.push({ call: c, result }); messages.push({ role: 'tool', content: result })
        // a call the harness ends the session on: the rest of the reply is not run
        if (o.endsAfter?.(c)) return { messages, steps, answer: '', ended: true }
      }
    }
    return { messages, steps, answer: '', ended: false }
  }
  /**
   * A context's tokens by part: the system prompt, the tool schemas, then every message (a tool result's tokens
   * include its <tool_response> wrapping; an assistant turn's, its tool calls).
   */
  parts(messages: Message[], tools: ToolSpec[]) {
    const sys = messages[0]?.role === 'system' ? [messages[0]] : []
    const out: { kind: string; tokens: number }[] = []
    const base = this.tokens(chatPrompt(sys, { generation: false }))
    out.push({ kind: 'system', tokens: base })
    let prev = base
    if (tools.length) { const t = this.tokens(chatPrompt(sys, { tools, generation: false })); out.push({ kind: 'tools', tokens: t - prev }); prev = t }
    for (let i = sys.length; i < messages.length; i++) {
      const t = this.tokens(chatPrompt(messages.slice(0, i + 1), { tools, generation: false }))
      out.push({ kind: messages[i].role, tokens: t - prev }); prev = t
    }
    return out
  }
  close() { this.q.close() }
}
