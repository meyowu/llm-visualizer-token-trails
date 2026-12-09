import { t } from '../../core/i18n'
import { C, rgba, type RGB } from '../../core/theme'
import { kindOf, type Kind, type Model } from '../../lib/models/data'

/*
 * A model's layers in words and as cells, from src/data/models.json: shared by the model page (compare.ts) and the
 * hybrid attention page.
 */

export const nf = (n: number) => n.toLocaleString('en-US')

export const WORD: Record<Kind, string> = { F: 'full', S: 'sliding', C: 'chunked', M: 'latent', K: 'compressed', L: 'linear' }
/** The shortest repeating unit of the layer codes (a partial last repeat allowed). */
export function period(codes: string): number {
  for (let p = 1; p <= codes.length; p++) {
    const n = Math.floor(codes.length / p) * p
    if (p === codes.length || (n >= 2 * p && codes.slice(0, n) === codes.slice(0, p).repeat(n / p))) return p
  }
  return codes.length
}
export function layerWord(m: Model, code: string): string {
  const k = m.attn.kinds[code], kind = WORD[k.kind]
  // a compressed layer is named by its ratio; a latent layer by its indexer when the model's other latent layers have none
  const w = k.every ? `${kind} ${k.every}:1` : k.window ? `${kind} (${nf(k.window)})`
    : k.index && Object.values(m.attn.kinds).some((o) => o.kind === 'M' && !o.index) ? `${kind} + index` : kind
  return noRope(m, code) ? `${w}, no RoPE` : w
}
/** An attention layer without RoPE in a model that has it elsewhere (a linear layer never has positions to rotate). */
export const noRope = (m: Model, code: string) => !m.attn.kinds[code].rope && m.pos.kind === 'rope' && kindOf(m, code) !== 'L'
export function patternText(m: Model): string[] {
  const codes = m.attn.codes, order = [...new Set(codes)]
  const out = order.map((c) => `${[...codes].filter((x) => x === c).length} ${layerWord(m, c)}`)
  if (order.length > 1 && period(codes) < codes.length) {
    const unit = codes.slice(0, period(codes))
    out.push(order.map((c) => [...unit].filter((x) => x === c).length).join(' : '))
  }
  return out
}
/** One layer's attention as a cell: how much of it is filled is what the layer keeps. `fine`: a compressed layer with a small ratio. */
export function drawAttnCell(ctx: CanvasRenderingContext2D, kind: Kind, x: number, y: number, w: number, h: number, col: RGB, a: number, bare = false, fine = true) {
  ctx.lineWidth = 1
  if (kind === 'F') { ctx.fillStyle = rgba(col, 0.85 * a); ctx.fillRect(x, y, w, h) }
  else if (kind === 'M') { ctx.fillStyle = rgba(col, 0.85 * a); ctx.fillRect(x, y + h * 0.55, w, h * 0.45); ctx.strokeStyle = rgba(col, 0.7 * a); ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1) }
  else if (kind === 'S' || kind === 'C' || kind === 'K') {
    // the window at the bottom; above it a compressed layer's entries, one line for a block of tokens
    const hw = kind === 'K' ? 0.2 : 0.25
    ctx.fillStyle = rgba(col, 0.85 * a); ctx.fillRect(x, y + h * (1 - hw), w, h * hw)
    if (kind === 'K') for (let i = 0, n = fine ? 4 : 1; i < n; i++) ctx.fillRect(x, y + h * (0.64 - i * 0.17) - 1, w, 2)
    if (kind === 'C') ctx.setLineDash([2, 2])
    ctx.strokeStyle = rgba(col, 0.6 * a); ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1); ctx.setLineDash([])
  } else { ctx.strokeStyle = rgba(col, 0.7 * a); ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1); ctx.fillStyle = rgba(col, 0.85 * a); ctx.fillRect(x + 1, y + h / 2 - 1, w - 2, 2) }
  if (bare) { ctx.strokeStyle = rgba(C.ink, 0.8 * a); ctx.beginPath(); ctx.arc(x + w / 2, y - 5, Math.min(2.5, w / 2), 0, 7); ctx.stroke() }
}
/** A compressed layer with a small ratio (several entries drawn) rather than a heavy one. */
export const fine = (m: Model, code: string) => (m.attn.kinds[code].every ?? 0) <= 16
export const KIND_NOTE: Record<Kind, string> = {
  F: 'attends to every earlier token and keeps its K and V',
  S: 'attends to the last tokens only, a sliding window',
  C: 'attends within its chunk of the text only',
  M: 'caches one compressed latent per token (MLA)',
  K: 'keeps the last tokens as they are and pools older ones, several tokens into one entry',
  L: 'linear attention: a fixed-size state, whatever the length',
}
export function kindLine(m: Model, code: string): string {
  const k = m.attn.kinds[code]
  if (k.kind === 'L') return t(`state ${nf(k.state ?? 0)} numbers`)
  if (k.every) return `${t(`${nf(k.perBlock ?? 0)} numbers per ${k.every} tokens`)} · ${t(`window ${nf(k.window ?? 0)}`)}`
  return t(`${nf(k.perToken)} numbers per token`) + (k.window ? ` · ${t(`window ${nf(k.window)}`)}` : '')
}
