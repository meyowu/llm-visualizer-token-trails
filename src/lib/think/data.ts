/*
 * A reasoning model thinking, exported offline by scripts/think-export.ts from real runs of Qwen3-1.7B: the
 * same question with thinking off (greedy) and on (sampled with the checkpoint's own settings), every token of
 * the thought with its probability, budget forcing (the thought cut after n tokens and closed with Qwen3's
 * stop-thinking instruction), and more seeded runs of the same question.
 */
import raw from '../../data/think.json'

/** A token and its probability, best first. */
export type Top = [string, number][]

export const think = raw as unknown as {
  model: string
  question: string
  /** The correct answer, as the model would write it. */
  right: string
  /** From the checkpoint's config.json: what one token costs in the KV cache is layers × 2 × kvHeads × headDim × bytes. */
  config: { layers: number; kvHeads: number; headDim: number; bytes: number }
  /** Thinking-mode sampling, from the checkpoint's generation_config.json. */
  sampling: { temperature: number; topK: number; topP: number }
  /** Thinking off: the chat template ends with an empty think block; greedy decoding. */
  off: {
    /** The whole prompt text, ending with <think>\n\n</think>\n\n. */
    prompt: string
    promptTokens: number
    /** What it wrote before <|im_end|>, and how many tokens that took. */
    answer: string
    tokens: number
    /** Top tokens at the first answer position (softmax at temperature 1). */
    first: Top
    /** The right answer's token at that position: probability and rank (1 = top). */
    rightP: number
    rightRank: number
    /** Probability of the right answer there after the sampling settings above (temperature, then top-k, then top-p): 0 when filtered out. */
    rightSampled: number
  }
  /** Thinking on: the template ends at <|im_start|>assistant\n and the model opens <think> itself. */
  on: {
    seed: number
    prompt: string
    promptTokens: number
    /** Every generated token, in order, from <think> to the last token before <|im_end|>. */
    pieces: string[]
    /** Probability of each generated token under the model's own distribution (temperature 1), 3 significant digits. */
    p: number[]
    /** Indices into pieces where the sampler picked a token that was not the model's top choice. */
    forks: number[]
    /** Indices of <think> and </think> in pieces. */
    open: number
    close: number
    /** The answer after </think> (trimmed), and the probability of its first token. */
    answer: string
    answerP: number
    /** Top 5 at chosen positions: each "Wait", each fork, </think> and the answer token. top[i] is the distribution pieces[i] was drawn from. */
    tops: { i: number; top: Top }[]
  }
  /**
   * Budget forcing: keep <think> and the first n thought tokens (pieces[open + 1 .. open + n]), append `stop`, and
   * read the first answer token. The last cut is the whole thought. `stop` is Qwen3's stop-thinking instruction from
   * its technical report, after a blank line and ending in the chat template's "</think>\n\n" (the report writes
   * "</think>.\n\n").
   */
  budget: {
    stop: string
    cuts: { n: number; top: Top; argmax: string; rightP: number; /** Greedy text, when the first token is not the answer. */ text?: string }[]
    /** The same cuts at a subset of n with the report's form of the ending, a period after the tag ("</think>.\n\n"), to show whether it matters. */
    alt: { stop: string; cuts: { n: number; argmax: string; rightP: number }[] }
  }
  /** Seeded runs with thinking on, seed 1 first (the run above); capped at `cap` generated tokens. */
  samples: { seed: number; tokens: number; thought: number | null; answer: string | null; capped: boolean }[]
  cap: number
}
