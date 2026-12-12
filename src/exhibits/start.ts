import { rich, toggle } from '../core/frame'
import { t } from '../core/i18n'
import { plainClick, routeHref } from '../core/link'
import { legendList } from '../core/legend'
import { lastPlace } from '../core/progress'
import { PROMPT_LABELS, nextDist, presets } from '../lib/gpt2/data'
import { pageName, type Nav } from './registry'

/** The route of each step of the tour, in teaching order. */
const PATH: [string, string][] = [
  ['foundations', 'Foundations'],
  ['anatomy', 'Forward pass'],
  ['anatomy/tokenizer', 'Tokenizer'],
  ['anatomy/embedding', 'Embedding'],
  ['anatomy/layernorm', 'LayerNorm & Residual'],
  ['anatomy/attention', 'Attention'],
  ['anatomy/mlp', 'MLP'],
  ['anatomy/unembed', 'Unembed & Sampling'],
  ['training/loss', 'Training'],
  ['lineage/transformer-2017', 'Architectures'],
  ['serving/kv-cache', 'Serving'],
  ['agents/in-context', 'Agents'],
]


/** The landing page: what the model does, a live next-token example, the path, and how to read the pictures. */
export function mountStart(root: HTMLElement, nav: Nav): () => void {
  root.classList.add('start')
  root.innerHTML = `
    <header class="head">
      <div>
        <p class="eyebrow">${t(`Start here`)}</p>
        <div class="titlebar"><h1>${t(`How does GPT-2 predict the next token?`)}</h1><p class="sub">${t(`GPT-2 small · 124M parameters`)}</p></div>
      </div>
    </header>
    <div class="start-body">
      <section class="st-demo" aria-labelledby="st-demo-h">
        <h2 id="st-demo-h">${t(`What comes next?`)}</h2>
        <div class="st-prompt"></div>
        <p class="st-text"></p>
        <ol class="st-bars" aria-label="${t(`Most likely next tokens`)}"></ol>
        <p class="st-note"></p>
      </section>
      <section class="st-what">
        <h2>${t(`What is a Transformer?`)}</h2>
        <p>${t(`<b>GPT-2 small</b> (OpenAI, 2019) is a Transformer. It splits text into tokens and gives each one a vector of 768 numbers. The vectors pass through 12 blocks. In each block, <b>attention</b> combines information from the current and earlier positions. An <b>MLP</b> then processes each position separately.`)}</p>
        <p>${t(`GPT-2 uses a <b>decoder-only</b> architecture with a causal mask, so each position can only see text up to that point. The final vector at the last position gives a probability for each possible next token. To keep writing, pick one, add it to the text and predict again.`)}</p>
      </section>
      <section class="st-scale">
        <h2>${t(`Where are the 124M parameters?`)}</h2>
        <div class="st-bar" role="img" aria-label="${t(`GPT-2 small parameters: MLPs 56.7 million, token embeddings 38.6 million, attention 28.3 million, positions 0.8 million, LayerNorms 0.04 million`)}"></div>
        <ul class="st-bar-key"></ul>
        <p>${t(`GPT-2 small uses roughly 2 floating-point operations per weight for each new token. That adds up to about 250M FLOPs. Attention also has to compare the new token with earlier ones, so longer prompts cost more.`)}</p>
      </section>
      <section class="st-path" aria-labelledby="st-path-h">
        <h2 id="st-path-h">${t(`The path`)}</h2>
        <ol></ol>
        <a class="st-go" href="${routeHref('anatomy')}">${t(`Start the tour →`)}</a>
      </section>
      <section class="st-read">
        <details class="st-read-d">
          <summary>${t(`How to read the pictures`)}</summary>
          ${legendList()}
          <p class="st-keys">${t(`<kbd>Space</kbd> plays or pauses. Use <kbd>←</kbd> and <kbd>→</kbd> to change steps. The animation pauses after each step unless you select <b>Auto</b>.`)}</p>
        </details>
      </section>
      <section class="st-train">
        <h2>${t(`Where do the numbers come from?`)}</h2>
        <p>${t(`Every weight in GPT-2 comes from <b>training</b> on about 40 GB of web text: the model predicts each next token, and after every batch the optimizer adjusts the weights to lower the loss shown on the Next-token loss page. The tokenizer learns its merge rules separately by counting adjacent pairs of symbols.`)}</p>
      </section>
      <section class="st-real">
        <h2>${t(`Which numbers come from GPT-2?`)}</h2>
        <p>${t(`Forward pass and Unembed show numbers recorded from GPT-2 small. The cell-by-cell matrix animations use a smaller example with 8 numbers per token instead of 768; look for <code>shown: toy</code> next to GPT-2’s dimensions.`)}</p>
      </section>
    </div>`

  const q = <T extends HTMLElement>(s: string) => root.querySelector(s) as T
  const PRESETS = presets()
  let k = 0
  function demo() {
    const p = PRESETS[k].passes[0], d = nextDist(p.next, 1, 5), max = d.rows[0].p
    q('.st-text').innerHTML = `${escape(PRESETS[k].text)}<span class="caret"></span>`
    q('.st-bars').innerHTML = d.rows.map((r) => `
      <li><span class="tok">${tokHtml(r.text)}</span><span class="bar"><i style="width:${((r.p / max) * 100).toFixed(1)}%"></i></span><span class="p">${(r.p * 100).toFixed(1)}%</span></li>`).join('')
    q('.st-note').innerHTML = rich(t(`The other ${d.restCount.toLocaleString('en-US')} tokens share the remaining ${(d.rest * 100).toFixed(0)}%. In GPT-2’s output, Ġ marks a leading space.`))
  }
  toggle(q('.st-prompt'), 'Prompt', PRESETS.map((p) => PROMPT_LABELS[p.key] ?? p.text), 0, (i) => { k = i; demo() })
  demo()

  const ol = q('.st-path ol')
  PATH.forEach(([route, name], i) => {
    const li = document.createElement('li')
    const n = route === 'foundations' ? 'prep' : route === 'anatomy' ? 'map' : route.startsWith('training') ? 'then' : route.startsWith('lineage') || route.startsWith('serving') || route.startsWith('agents') ? 'more' : String(i - 1).padStart(2, '0')
    li.innerHTML = `<a href="${routeHref(route)}"><span class="n">${/\d/.test(n) ? n : t(n)}</span><b></b></a>`
    li.querySelector('b')!.textContent = t(name)
    li.querySelector('a')!.addEventListener('click', (e) => { if (plainClick(e)) { e.preventDefault(); nav(route) } })
    ol.appendChild(li)
  })
  // GPT-2 small's parameters by part (exact counts, biases included)
  const PARTS: [string, number, string][] = [
    ['MLPs, 12 × 4.72M', 56_669_184, 'var(--t4)'], ['token embeddings W_E (also the output)', 38_597_376, 'var(--t0)'],
    ['attention, 12 × 2.36M', 28_348_416, 'var(--t2)'], ['positions W_P', 786_432, 'var(--t3)'], ['LayerNorms', 38_400, 'var(--t5)'],
  ]
  const total = PARTS.reduce((a, [, n]) => a + n, 0)
  q('.st-bar').innerHTML = PARTS.map(([, n, col]) => `<i style="flex:${n} 0 1px;background:${col}"></i>`).join('')
  q('.st-bar-key').innerHTML = PARTS.map(([name, n, col]) => `<li><i style="background:${col}"></i>${rich(t(name))} <b>${n >= 1e6 ? (n / 1e6).toFixed(1) + 'M' : (n / 1e3).toFixed(0) + 'K'}</b> <small>${((n / total) * 100).toFixed(n / total < 0.01 ? 2 : 0)}%</small></li>`).join('')
  q('.st-go').addEventListener('click', (e) => { if (plainClick(e)) { e.preventDefault(); nav('anatomy') } })
  // pick up where this browser left off
  const last = lastPlace()
  if (last && pageName(last.route) && last.route !== 'start') {
    const a = document.createElement('a')
    a.className = 'st-go st-resume'
    a.href = routeHref(last.route, `phase=${last.phase}`)
    const page = pageName(last.route) ?? last.route.split('/').pop()
    a.textContent = `${t('Resume')}: ${t(page ?? '')} ›`
    a.addEventListener('click', (e) => { if (plainClick(e)) { e.preventDefault(); nav(`${last.route}?phase=${last.phase}`) } })
    q('.st-go').after(a)
  }
  return () => {}
}

const escape = (s: string) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!)
/** A token as GPT-2 spells it: a leading space shows as a faint Ġ. */
const tokHtml = (t: string) => (t.startsWith(' ') ? `<i>Ġ</i>${escape(t.slice(1))}` : escape(t.replace(/\n/g, 'Ċ')))
