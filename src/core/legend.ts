/*
 * The legend of the site's visual language, shared by the start page and the "How to read the
 * pictures" panel under every exhibit.
 */
import { t } from './i18n'

/** The site's visual language: [small SVG drawn with the site's tokens, what it means]. */
export const LEGEND: [string, string][] = [
  ['<svg viewBox="0 0 64 20"><rect x="1" y="3" width="26" height="14" rx="4" fill="none" stroke="var(--t0)"/><rect x="35" y="3" width="26" height="14" rx="4" fill="none" stroke="var(--t2)"/></svg>', 'Colours mark token positions and repeat every seven positions. The same position keeps its colour across pages.'],
  ['<svg viewBox="0 0 64 20"><path d="M2 10h30" stroke="var(--t1)" stroke-width="2"/><path d="M32 10h30" stroke="var(--ink2)" stroke-width="2"/></svg>', 'Each lane tracks one token’s vector. Its colour changes as attention brings in information from other tokens.'],
  ['<svg viewBox="0 0 64 20"><path d="M26 17l8-5V1l-8 5z" fill="none" stroke="var(--ink2)"/><path d="M40 17l8-5V1l-8 5z" fill="none" stroke="var(--mute)"/></svg>', 'Each glass plate represents one layer of the model.'],
  ['<svg viewBox="0 0 64 20"><rect x="14" y="4" width="11" height="11" fill="var(--ink2)"/><rect x="39" y="4.5" width="10" height="10" fill="none" stroke="var(--ink2)"/><path d="M52 15l10-10M52 10l5-5M57 15l5-5" stroke="var(--mute)"/></svg>', 'In a matrix, a filled cell is positive, an outlined cell is negative, and a hatched cell is masked out. In the Serving pictures of memory, hatching marks space that is reserved but empty.'],
  ['<svg viewBox="0 0 64 20"><rect x="1" y="7" width="14" height="6" fill="none" stroke="var(--mute)"/><rect x="24" y="1" width="6" height="18" fill="none" stroke="var(--mute)"/><rect x="24" y="7" width="6" height="6" fill="var(--ink2)"/><path d="M15 10h9" stroke="var(--faint)" stroke-dasharray="2 2"/></svg>', 'In C = A · B, cell (i, j) is the dot product of row i of A and column j of B. The animation fills one cell at a time. A GPU computes many in parallel.'],
  ['<svg viewBox="0 0 64 20"><circle cx="32" cy="10" r="6" fill="none" stroke="var(--ink2)"/><path d="M29 10h6M32 7v6" stroke="var(--ink2)"/></svg>', '⊕ adds the layer’s output back to the residual stream.'],
  ['<svg viewBox="0 0 64 20"><text x="32" y="15" text-anchor="middle" fill="var(--ink)" font-size="14" font-family="var(--mono)">↗</text></svg>', 'Parts marked ↗ open a detail view. Hover or tap any matrix cell to see its formula; click to pin it.'],
]

export const legendList = () =>
  `<ul class="legend-list">${LEGEND.map(([svg, s]) => `<li><span class="sw" aria-hidden="true">${svg}</span><span>${t(s)}</span></li>`).join('')}</ul>`
