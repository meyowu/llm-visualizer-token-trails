import { poke } from '../core/stage'
import { Gpt2Bpe } from '../lib/gpt2/bpe'

let loading: Promise<Gpt2Bpe> | null = null
export const MERGE_ERROR = 'Could not load the tokenizer. Reload the page to try again.'

/** Share the rules across pages, but wake only live views when the import settles. */
export function loadTokenizer(signal: AbortSignal, onReady?: () => void) {
  const state = { bpe: null as Gpt2Bpe | null, failed: false }
  const request = loading ??= import('../lib/gpt2/merges.txt?raw').then((m) => new Gpt2Bpe(m.default))
  request.then((bpe) => {
    if (signal.aborted) return
    state.bpe = bpe
    onReady?.()
    poke()
  }, (err) => {
    if (loading === request) loading = null
    if (signal.aborted) return
    console.error(err)
    state.failed = true
    poke()
  })
  return state
}
