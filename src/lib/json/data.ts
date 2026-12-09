/*
 * Structured output, exported offline by scripts/json-export.ts: GPT-2 small and Qwen3-1.7B, each decoding greedily
 * without a mask and with the JSON schema's mask (src/lib/json/schema.ts).
 */
import raw from '../../data/json.json'

export interface Tok { text: string; p: number }
export interface Step {
  /** The token picked ('<end>' for the end of the text) and the model's own probability for it. */
  text: string; p: number
  /** The model's top tokens before any mask. */
  top: Tok[]
  /** How many of the vocabulary's tokens the mask let through (the whole vocabulary without a mask). */
  allowed: number
  /** The model's probability on those tokens together. */
  mass: number
  /** With the mask: the top allowed tokens, renormalized. */
  ctop?: Tok[]
}
export interface Run { text: string; valid: boolean; schema: boolean; parsed: unknown; steps: Step[] }
export interface JsonData {
  schema: object
  truth: { name: string; layers: number; attention: string }
  vocab: { gpt2: number; qwen: number }
  gpt2: { prompt: string; free: Run; masked: Run }
  qwen: { model: string; prompt: string; free: Run; masked: Run }
}
export const json = raw as unknown as JsonData
