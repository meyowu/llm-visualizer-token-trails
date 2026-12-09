// Turns the single-file build into Artifact page content: the Artifact host supplies
// <!doctype>, <html>, <head>, <body>, charset and viewport, and scans the first 8KB for <title>.
import { readFileSync, writeFileSync } from 'node:fs'

const file = 'dist-artifact/index.html'
let html = readFileSync(file, 'utf8')
const title = html.match(/<title>[\s\S]*?<\/title>/)?.[0] ?? '<title>Token Trails</title>'
html = html
  .replace(/<title>[\s\S]*?<\/title>/, '')
  .replace(/<!doctype html>/i, '')
  .replace(/<\/?html[^>]*>/gi, '')
  .replace(/<\/?head>/gi, '')
  .replace(/<\/?body[^>]*>/gi, '')
  .replace(/<meta charset[^>]*>/i, '')
  .replace(/<meta name="viewport"[^>]*>/i, '')
// Vite's preload marker must be gone: a single-file plugin that does not know the marker's current form leaves
// part of it behind, and the page's script then fails to parse (an empty page, with no build error).
const left = html.match(/__VITE_PRELOAD__\w*|void 0[\da-f]{16,}/)
if (left) throw new Error(`artifact page: Vite's preload marker was left in the script (${left[0]}); update vite-plugin-singlefile`)
writeFileSync(file, `${title}\n${html.trim()}\n`)
console.log(`artifact page: ${file} (${(html.length / 1024).toFixed(0)} KB)`)
