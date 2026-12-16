/*
 * The JSON schema of the Structured output page as a character-level automaton: it accepts exactly the documents the
 * schema allows (keys in order, a string of up to 40 characters, an integer, one of four values, up to 4 spaces or
 * newlines between parts). Used by scripts/json-export.ts to mask the vocabulary and by the page to show where a
 * text is. No imports, so Node can load it.
 */

export const ENUM = ['MHA', 'GQA', 'MQA', 'MLA']
export const SCHEMA = {
  type: 'object',
  properties: { name: { type: 'string', minLength: 1, maxLength: 40 }, layers: { type: 'integer', minimum: 0, maximum: 999999 }, attention: { enum: ENUM } },
  required: ['name', 'layers', 'attention'],
  additionalProperties: false,
}
/** The schema as a sequence of pieces, in the order the keys must come. */
export type Seg = { k: 'lit'; s: string } | { k: 'ws' } | { k: 'str' } | { k: 'int' } | { k: 'enum' }
const lit = (s: string): Seg => ({ k: 'lit', s })
const WS: Seg = { k: 'ws' }
export const SEGS: Seg[] = [lit('{'), WS, lit('"name"'), WS, lit(':'), WS, { k: 'str' }, WS, lit(','), WS, lit('"layers"'), WS, lit(':'), WS, { k: 'int' }, WS, lit(','), WS, lit('"attention"'), WS, lit(':'), WS, { k: 'enum' }, WS, lit('}')]
const MAX_WS = 4, MAX_STR = 40, MAX_INT = 6
/** Where the automaton is: which piece, how far into it, and the value read so far. */
export type St = { i: number; n: number; buf: string }
export const START: St = { i: 0, n: 0, buf: '' }
/** One character in; the new state, or null when no valid document starts this way. */
export function step(st: St, c: string): St | null {
  let { i, n, buf } = st
  for (;;) {
    const g = SEGS[i]
    if (!g) return null // the document is complete: nothing may follow
    if (g.k === 'lit') { if (c === g.s[n]) return n + 1 === g.s.length ? { i: i + 1, n: 0, buf: '' } : { i, n: n + 1, buf: '' }; return null }
    if (g.k === 'ws') { if ((c === ' ' || c === '\n') && n < MAX_WS) return { i, n: n + 1, buf: '' }; i++; n = 0; continue }
    if (g.k === 'str') {
      if (n === 0) return c === '"' ? { i, n: 1, buf: '' } : null
      if (c === '"') return buf.length ? { i: i + 1, n: 0, buf: '' } : null
      // n includes the opening quote. feed iterates code points, while buf.length counts UTF-16 units.
      if (c === '\\' || c < ' ' || n - 1 >= MAX_STR) return null
      return { i, n: n + 1, buf: buf + c }
    }
    if (g.k === 'int') {
      if (c >= '0' && c <= '9') { if (buf === '0' || buf.length >= MAX_INT) return null; return { i, n: n + 1, buf: buf + c } }
      if (!buf) return null
      i++; n = 0; buf = ''; continue // the number ended; this character belongs to what follows
    }
    // enum: a quoted value from the list
    const nb = buf + c
    if (!ENUM.some((e) => `"${e}"`.startsWith(nb))) return null
    return ENUM.some((e) => `"${e}"` === nb) ? { i: i + 1, n: 0, buf: '' } : { i, n: n + 1, buf: nb }
  }
}
export const feed = (st: St | null, s: string): St | null => { for (const c of s) { if (!st) return null; st = step(st, c) } return st }
/** Complete: every piece consumed (an integer still being read counts). Nothing may follow the closing brace. */
export const done = (st: St | null) => !!st && SEGS.slice(st.i).every((g, j) => g.k === 'ws' || (j === 0 && g.k === 'int' && st.buf !== ''))
