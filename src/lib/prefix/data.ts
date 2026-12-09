/*
 * Prefix caching on real prompts, exported by scripts/prefix-export.ts: Qwen3-1.7B's tokenizer and chat template turn
 * requests into token ids (no model runs). The page finds what the requests share.
 */
import raw from '../../data/prefix.json'

export interface Req { label: string; ids: number[] }
export interface Prefix {
  model: string
  /** Qwen3-1.7B's sizes: KV bytes per token (bf16, every layer) and weights per token's multiply-adds (no embeddings). */
  sizes: { layers: number; kvHeads: number; headDim: number; kvBytes: number; params: number; vocab: number }
  questions: string[]
  times: string[]
  /** Six questions to one agent: the same system prompt and tool schemas, a different question. */
  shared: Req[]
  /** A timestamp at the top of the system prompt, or after the question. */
  timestamp: { top: Req[]; end: Req[] }
  /** The Context engineering run's calls: call 1, call 2, then the follow-up on the full, cleared and compacted contexts. */
  agent: Req[]
  /** Tokens the real Context run fed for its three follow-ups (full, cleared, compacted), from context.json. */
  fed: number[]
  /** The text of every token id used. */
  pieces: Record<string, string>
}
export const prefix = raw as unknown as Prefix

/** How many tokens two requests share from the start. */
export function lcp(a: number[], b: number[]) { let i = 0; while (i < a.length && i < b.length && a[i] === b[i]) i++; return i }
