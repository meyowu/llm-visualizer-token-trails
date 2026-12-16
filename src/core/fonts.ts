/*
 * The site's three families ship with it as woff2 files (no Google Fonts request, which is slow
 * or blocked in some regions). Only the weights, styles and subsets the site uses are
 * registered; Latin Extended holds GPT-2's Ġ and Ċ, Greek holds the math letters.
 */
import f0 from '@fontsource/inter/files/inter-latin-400-normal.woff2?url'
import f1 from '@fontsource/inter/files/inter-latin-ext-400-normal.woff2?url'
import f2 from '@fontsource/inter/files/inter-greek-400-normal.woff2?url'
import f3 from '@fontsource/inter/files/inter-latin-500-normal.woff2?url'
import f4 from '@fontsource/inter/files/inter-latin-ext-500-normal.woff2?url'
import f5 from '@fontsource/inter/files/inter-greek-500-normal.woff2?url'
import f6 from '@fontsource/inter/files/inter-latin-600-normal.woff2?url'
import f7 from '@fontsource/inter/files/inter-latin-ext-600-normal.woff2?url'
import f8 from '@fontsource/inter/files/inter-greek-600-normal.woff2?url'
import f9 from '@fontsource/inter/files/inter-latin-700-normal.woff2?url'
import f10 from '@fontsource/inter/files/inter-latin-ext-700-normal.woff2?url'
import f11 from '@fontsource/inter/files/inter-greek-700-normal.woff2?url'
import f12 from '@fontsource/dm-mono/files/dm-mono-latin-400-normal.woff2?url'
import f13 from '@fontsource/dm-mono/files/dm-mono-latin-ext-400-normal.woff2?url'
import f14 from '@fontsource/dm-mono/files/dm-mono-latin-500-normal.woff2?url'
import f15 from '@fontsource/dm-mono/files/dm-mono-latin-ext-500-normal.woff2?url'
import f16 from '@fontsource/cormorant-garamond/files/cormorant-garamond-latin-400-italic.woff2?url'
import f17 from '@fontsource/cormorant-garamond/files/cormorant-garamond-latin-ext-400-italic.woff2?url'
import f18 from '@fontsource/cormorant-garamond/files/cormorant-garamond-latin-700-italic.woff2?url'
import f19 from '@fontsource/cormorant-garamond/files/cormorant-garamond-latin-ext-700-italic.woff2?url'

const LATIN = 'U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,U+0329,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD'
const LATIN_EXT = 'U+0100-02BA,U+02BD-02C5,U+02C7-02CC,U+02CE-02D7,U+02DD-02FF,U+0304,U+0308,U+0329,U+1D00-1DBF,U+1E00-1E9F,U+1EF2-1EFF,U+2020,U+20A0-20AB,U+20AD-20C0,U+2113,U+2C60-2C7F,U+A720-A7FF'
const GREEK = 'U+0370-0377,U+037A-037F,U+0384-038A,U+038C,U+038E-03A1,U+03A3-03FF'

const FACES: [string, string, string, string, string][] = [
  ['Inter', f0, '400', 'normal', LATIN],
  ['Inter', f1, '400', 'normal', LATIN_EXT],
  ['Inter', f2, '400', 'normal', GREEK],
  ['Inter', f3, '500', 'normal', LATIN],
  ['Inter', f4, '500', 'normal', LATIN_EXT],
  ['Inter', f5, '500', 'normal', GREEK],
  ['Inter', f6, '600', 'normal', LATIN],
  ['Inter', f7, '600', 'normal', LATIN_EXT],
  ['Inter', f8, '600', 'normal', GREEK],
  ['Inter', f9, '700', 'normal', LATIN],
  ['Inter', f10, '700', 'normal', LATIN_EXT],
  ['Inter', f11, '700', 'normal', GREEK],
  ['DM Mono', f12, '400', 'normal', LATIN],
  ['DM Mono', f13, '400', 'normal', LATIN_EXT],
  ['DM Mono', f14, '500', 'normal', LATIN],
  ['DM Mono', f15, '500', 'normal', LATIN_EXT],
  ['Cormorant Garamond', f16, '400', 'italic', LATIN],
  ['Cormorant Garamond', f17, '400', 'italic', LATIN_EXT],
  ['Cormorant Garamond', f18, '700', 'italic', LATIN],
  ['Cormorant Garamond', f19, '700', 'italic', LATIN_EXT],
]

/** Register and load every face now: canvas text does not make the browser fetch a font by itself. */
export function registerFonts() {
  if (!('fonts' in document)) return
  for (const [family, url, weight, style, unicodeRange] of FACES) {
    const face = new FontFace(family, `url(${url}) format('woff2')`, { weight, style, unicodeRange, display: 'swap' })
    document.fonts.add(face)
    face.load().catch(() => { /* the fallback fonts stay in use */ })
  }
}
