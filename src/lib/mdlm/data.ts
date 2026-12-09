import raw from '../../data/mdlm.json'

/*
 * A real masked diffusion language model (MDLM, trained on OpenWebText, GPT-2's tokenizer) run offline by
 * scripts/mdlm-export.ts: one sampling run frame by frame, its guesses on a real sentence at three masking rates,
 * one layer's attention, and samples at several step counts scored by GPT-2 small.
 */

/** A GPT-2 token: its id and its text as GPT-2 spells it (a leading space is a real space). */
export interface Tok { id: number; text: string }

export interface Frame {
  /** Time before and after this step, 1 = everything masked, 0 = nothing masked. */
  t: number; s: number
  /** Positions still masked going into the step. */
  masked: number[]
  /** Positions unmasked by this step, with the sampled token and the model's probability for it. */
  reveal: { pos: number; id: number; text: string; p: number }[]
  /** The model's three likeliest tokens at every masked position. */
  top: { pos: number; cands: [string, number][] }[]
}

export interface Mdlm {
  model: { name: string; repo: string; layers: number; hidden: number; heads: number; vocab: number; maskId: number; params: number; trainedLength: number; timeConditioned: boolean }
  /** Tokens per sequence in every run here. */
  length: number
  run: { seed: number; steps: number; final: Tok[]; frames: Frame[] }
  /** A real sentence with some tokens masked: what the model guesses at each masked position. */
  guess: { tokens: Tok[]; source: string; cases: { rate: number; masked: number[]; out: { pos: number; text: string; p: number; pTrue: number; right: boolean }[] }[] }
  /** Attention averaged over the heads of one layer, on the input of one frame of the run (frame counts from 0, layer from 1): rows attend to columns. */
  attn: { frame: number; layer: number; rows: number[][] }
  /** The same sampler at several step counts: per seed, the sample's perplexity under the scorer and the forward passes run. */
  curve: { steps: number; ppl: number[]; passes: number[]; sample: string }[]
  scorer: string
}

export const MDLM = raw as unknown as Mdlm
