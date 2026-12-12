/*
 * The legend of the site's visual language, shared by the start page and the "How to read the
 * pictures" panel under every exhibit.
 */
import { t } from './i18n'

export type LegendId =
  | 'tokens'
  | 'lanes'
  | 'plates'
  | 'cells'
  | 'cells-masked'
  | 'gemm'
  | 'add'
  | 'open'
  | 'pills'
  | 'inspect'
  | 'hover'
  | 'hover-read'
  | 'hatch-mem'
  | 'hatch-moe'
  | 'hatch-hyp'
  | 'who'
  | 'cache-col'
  | 'mask-tok'
  | 'gain-tok'

/** All visual-language entries keyed by id: [small SVG drawn with site tokens, what it means]. */
export const LEGEND_ITEMS: Record<LegendId, [string, string]> = {
  tokens: [
    '<svg viewBox="0 0 64 20"><rect x="1" y="3" width="26" height="14" rx="4" fill="none" stroke="var(--t0)"/><rect x="35" y="3" width="26" height="14" rx="4" fill="none" stroke="var(--t2)"/></svg>',
    'Colours mark token positions and repeat every seven positions. The same position keeps its colour across pages.',
  ],
  lanes: [
    '<svg viewBox="0 0 64 20"><path d="M2 10h30" stroke="var(--t1)" stroke-width="2"/><path d="M32 10h30" stroke="var(--ink2)" stroke-width="2"/></svg>',
    'Each lane tracks one token’s vector. Its colour changes as attention brings in information from other tokens.',
  ],
  plates: [
    '<svg viewBox="0 0 64 20"><path d="M26 17l8-5V1l-8 5z" fill="none" stroke="var(--ink2)"/><path d="M40 17l8-5V1l-8 5z" fill="none" stroke="var(--mute)"/></svg>',
    'Each glass plate represents one layer of the model.',
  ],
  cells: [
    '<svg viewBox="0 0 64 20"><rect x="18" y="4" width="11" height="11" fill="var(--ink2)"/><rect x="35" y="4.5" width="10" height="10" fill="none" stroke="var(--ink2)"/></svg>',
    'In a matrix, a filled cell is positive and an outlined cell is negative.',
  ],
  'cells-masked': [
    '<svg viewBox="0 0 64 20"><rect x="14" y="4" width="11" height="11" fill="var(--ink2)"/><rect x="31" y="4.5" width="10" height="10" fill="none" stroke="var(--ink2)"/><rect x="47" y="4.5" width="10" height="10" fill="none" stroke="var(--mute)"/><path d="M47 14.5l10-10M47 9.5l5-5M52 14.5l5-5" stroke="var(--mute)"/></svg>',
    'In a matrix, a filled cell is positive, an outlined cell is negative, and a hatched cell is masked out.',
  ],
  gemm: [
    '<svg viewBox="0 0 64 20"><rect x="1" y="7" width="14" height="6" fill="none" stroke="var(--mute)"/><rect x="24" y="1" width="6" height="18" fill="none" stroke="var(--mute)"/><rect x="24" y="7" width="6" height="6" fill="var(--ink2)"/><path d="M15 10h9" stroke="var(--faint)" stroke-dasharray="2 2"/></svg>',
    'In C = A · B, cell (i, j) is the dot product of row i of A and column j of B. The animation fills one cell at a time. A GPU computes many in parallel.',
  ],
  add: [
    '<svg viewBox="0 0 64 20"><circle cx="32" cy="10" r="6" fill="none" stroke="var(--ink2)"/><path d="M29 10h6M32 7v6" stroke="var(--ink2)"/></svg>',
    '⊕ adds the layer’s output back to the residual stream.',
  ],
  open: [
    '<svg viewBox="0 0 64 20"><text x="32" y="15" text-anchor="middle" fill="var(--ink)" font-size="14" font-family="var(--mono)">↗</text></svg>',
    'Parts marked ↗ open a detail view.',
  ],
  pills: [
    '<svg viewBox="0 0 64 20"><rect x="10" y="3" width="44" height="14" rx="7" fill="var(--ink)"/><line x1="20" y1="10" x2="44" y2="10" stroke="var(--bg)" stroke-width="1.5"/></svg>',
    'Click a dark label on the drawing to jump straight to that step.',
  ],
  inspect: [
    '<svg viewBox="0 0 64 20"><rect x="17" y="4" width="9" height="9" fill="none" stroke="var(--mute)"/><rect x="27" y="4" width="9" height="9" fill="var(--ink2)" stroke="var(--ink)" stroke-width="1.4"/><rect x="37" y="4" width="9" height="9" fill="none" stroke="var(--mute)"/></svg>',
    'Hover or tap a matrix cell to see its formula; click to pin it.',
  ],
  hover: [
    '<svg viewBox="0 0 64 20"><rect x="17" y="4" width="9" height="9" fill="none" stroke="var(--mute)"/><rect x="27" y="4" width="9" height="9" fill="var(--ink2)" stroke="var(--ink)" stroke-width="1.4"/><rect x="37" y="4" width="9" height="9" fill="none" stroke="var(--mute)"/></svg>',
    'Hover or tap an item in the drawing to see its numbers; click to pin it.',
  ],
  'hover-read': [
    '<svg viewBox="0 0 64 20"><rect x="26" y="4" width="12" height="12" fill="none" stroke="var(--ink)" stroke-width="1.4"/><rect x="29" y="7" width="6" height="6" fill="var(--ink2)"/></svg>',
    'Hover an element in the drawing to read its values.',
  ],
  'hatch-mem': [
    '<svg viewBox="0 0 64 20"><rect x="25" y="4.5" width="14" height="11" fill="none" stroke="var(--mute)"/><path d="M25 15.5l11-11M25 10.5l6-6M30 15.5l9-9M35 15.5l4-4" stroke="var(--mute)"/></svg>',
    'Hatching marks memory or batch slots that are reserved but empty.',
  ],
  'hatch-moe': [
    '<svg viewBox="0 0 64 20"><rect x="25" y="4.5" width="14" height="11" fill="none" stroke="var(--mute)"/><path d="M25 15.5l11-11M25 10.5l6-6M30 15.5l9-9M35 15.5l4-4" stroke="var(--mute)"/></svg>',
    'Hatching marks experts that stay in memory but are inactive for this token.',
  ],
  'hatch-hyp': [
    '<svg viewBox="0 0 64 20"><rect x="16" y="5" width="32" height="10" fill="none" stroke="var(--ink2)"/><path d="M16 15l10-10M22 15l10-10M28 15l10-10M34 15l10-10M40 15l8-8" stroke="var(--mute)"/></svg>',
    'A hatched bar shows what the KV Cache would cost if every layer used full attention.',
  ],
  who: [
    '<svg viewBox="0 0 64 20"><rect x="14" y="3" width="4" height="14" fill="var(--ink)"/><rect x="30" y="3.5" width="3.5" height="13" fill="none" stroke="var(--ink)"/><rect x="46" y="3" width="1.2" height="14" fill="var(--mute)"/></svg>',
    'In the left gutter, a filled bar is text written by the model, an outlined bar is text added by the program, and a thin rule is the prompt’s author.',
  ],
  'cache-col': [
    '<svg viewBox="0 0 64 20"><rect x="6" y="5" width="24" height="10" rx="2" fill="var(--mute)" opacity=".45"/><rect x="34" y="5" width="24" height="10" rx="2" fill="var(--t0)" opacity=".7"/></svg>',
    'Grey marks cached prefix tokens reused from memory; colour marks tokens that must be computed fresh.',
  ],
  'mask-tok': [
    '<svg viewBox="0 0 64 20"><rect x="6" y="4" width="22" height="12" rx="3" fill="none" stroke="var(--mute)"/><line x1="8" y1="10" x2="26" y2="10" stroke="var(--mute)"/><rect x="36" y="5" width="22" height="10" fill="none" stroke="var(--ink2)"/></svg>',
    'Struck tokens are ruled out by the grammar; an outlined bar marks a step where the mask changed the model’s pick.',
  ],
  'gain-tok': [
    '<svg viewBox="0 0 64 20"><rect x="14" y="4" width="15" height="12" fill="var(--t0)" opacity=".65"/><rect x="35" y="4.5" width="15" height="11" fill="none" stroke="var(--ink2)"/></svg>',
    'Filled token boxes mark tokens that got easier for the larger model; outlined boxes mark tokens that got harder.',
  ],
}

/** The site's general visual language, used by the start page and the RAG corpus export. */
export const LEGEND: [string, string][] = [
  LEGEND_ITEMS.tokens,
  LEGEND_ITEMS.lanes,
  LEGEND_ITEMS.plates,
  ['<svg viewBox="0 0 64 20"><rect x="14" y="4" width="11" height="11" fill="var(--ink2)"/><rect x="39" y="4.5" width="10" height="10" fill="none" stroke="var(--ink2)"/><path d="M52 15l10-10M52 10l5-5M57 15l5-5" stroke="var(--mute)"/></svg>', 'In a matrix, a filled cell is positive, an outlined cell is negative, and a hatched cell is masked out. In the Serving pictures of memory, hatching marks space that is reserved but empty.'],
  LEGEND_ITEMS.gemm,
  LEGEND_ITEMS.add,
  ['<svg viewBox="0 0 64 20"><text x="32" y="15" text-anchor="middle" fill="var(--ink)" font-size="14" font-family="var(--mono)">↗</text></svg>', 'Parts marked ↗ open a detail view. Hover or tap any matrix cell to see its formula; click to pin it.'],
]

export const legendList = (ids?: LegendId[]) => {
  const items = ids ? ids.map((id) => LEGEND_ITEMS[id]) : LEGEND
  return `<ul class="legend-list">${items.map(([svg, s]) => `<li><span class="sw" aria-hidden="true">${svg}</span><span>${t(s)}</span></li>`).join('')}</ul>`
}
