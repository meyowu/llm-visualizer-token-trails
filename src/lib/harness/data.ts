/*
 * A long-running agent harness, exported offline by scripts/harness-export.ts: Qwen3-1.7B works through a progress
 * file one session at a time, each from an empty context; a checker recomputes every recorded value. Also the same
 * task in one context, and a second run whose failure notes say which input was off.
 */
import raw from '../../data/harness.json'

export interface Step { name: string; arg: string; result: string }
export interface Session {
  /** The progress file the session started from. */
  file: string
  steps: Step[]
  answer: string
  recorded: { item: string; bytes: number; ok: boolean; expected: number } | null
  /** Tokens in the context at each of the session's calls. */
  calls: number[]
}
export const harness = raw as unknown as {
  model: string
  system: string
  formula: string
  models: { name: string; sheet: string; bytes: number; factors: number[] }[]
  tools: { name: string; description: string }[]
  sessions: Session[]
  final: string
  single: { system: string; calls: number[]; steps: Step[]; results: { name: string; value: number; ok: boolean }[]; answer: string }
  retry: { note: string; sessions: Session[]; final: string }
}
