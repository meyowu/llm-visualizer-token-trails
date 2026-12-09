/*
 * Context engineering, exported offline by scripts/context-export.ts: Qwen3-1.7B reads six export scripts' headers
 * to answer a question, then answers a follow-up from the full context, from one with old tool results cleared, and
 * from a fresh context that starts with its own summary.
 */
import raw from '../../data/context.json'

export interface Part { kind: 'system' | 'tools' | 'user' | 'assistant' | 'tool'; tokens: number }
export interface Follow {
  /** The context by part when the follow-up is asked. */
  parts: Part[]
  /** Files the model read again before answering. */
  reads: string[]
  readTokens: number
  calls: number
  fed: number
  answer: string
}
export const context = raw as unknown as {
  model: string
  system: string
  question: string
  follow: string
  compactPrompt: string
  tools: { name: string; description: string }[]
  files: { path: string; tokens: number; mentions: boolean }[]
  steps: { name: string; arg: string; tokens: number; result: string }[]
  answer: string
  calls: { context: number; fed: number; output: number; parts: Part[]; text: string }[]
  full: Follow
  cleared: Follow
  summary: { text: string; output: number }
  compact: Follow
  totals: { full: number; cleared: number; compact: number; fedAll: number; contextAll: number }
}
