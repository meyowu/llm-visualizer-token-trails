/*
 * MCP and Skills, exported offline by scripts/mcp-export.ts: four MCP servers' tools as Qwen3-1.7B's tool schemas,
 * their tokens, the tool the model called for six requests with one, two and four servers connected (and its
 * probability where the names part), and a skill loaded on demand with the answer it led to.
 */
import raw from '../../data/mcp.json'

export interface McpTool { name: string; description: string; inputSchema: { properties: Record<string, { type: string; description: string }>; required: string[] } }
export interface Run { request: string; expected: string; called: string; ok: boolean; tools: number; context: number; p: number; prefix: string; choice: [string, number][] }
export const mcp = raw as unknown as {
  model: string
  system: string
  /** Each tool's tokens as the prompt writes it. */
  servers: { name: string; tools: { name: string; description: string; tokens: number }[] }[]
  /** The four-server system prompt: its own words, the template's lines about tools, the schemas. */
  budget: { system: number; template: number; schemas: number }
  example: { listed: McpTool; spec: { type: string; function: { name: string; description: string; parameters: object } } }
  requests: { text: string; server: string; tool: string }[]
  selection: { name: string; runs: Run[] }[]
  skills: {
    system: string
    list: { name: string; description: string; tokens: number }[]
    request: string
    choice: { p: number; prefix: string; options: [string, number][] }
    /** The same request with nothing forced: its reply, and the skill it loaded if any. */
    free: { text: string; loaded: string }
    loaded: string
    body: string
    bodyTokens: number
    listTokens: number
    allInlineTokens: number
    withSkill: string
    without: string
    context: { listed: number; loaded: number }
  }
}
