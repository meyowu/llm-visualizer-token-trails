import { t, tf } from '../core/i18n'
import { plainClick, routeHref } from '../core/link'
import { MODELS, families, fmtBytes, fmtParams, fmtTokens, kvBytes, modelById, type Model } from '../lib/models/data'
import { patternText } from './lineage/layers'
import type { Nav } from './registry'

/*
 * The model library: every model of src/data/models.json by family, each a link to its own page (/models/<id>/) with
 * the numbers read from its checkpoint (scripts/models-export.ts). A plain list, so every model page is one click from
 * here on any screen, and from the pages that link here (the tour, the start page, each model page).
 */

const esc = (s: string) => s.replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]!)

/** The attention in a word: what most of the model's attention layers are, and the other kinds beside them. */
function layersText(m: Model): string {
  const kinds = patternText(m).filter((s) => !/^\d+( : \d+)+$/.test(s))
  return kinds.map((s) => t(s)).join(' · ')
}

export function mountLibrary(root: HTMLElement, nav: Nav): () => void {
  root.classList.add('start')
  const row = (m: Model) => `<tr>
      <th scope="row"><a href="${routeHref('lineage/compare', `a=${m.id}`)}" data-go="lineage/compare?a=${esc(m.id)}">${esc(m.name)}</a> <small>${esc(m.org)} · ${esc(m.released)}</small></th>
      <td>${esc(fmtParams(m.params.total))}${m.moe ? ` <small>${esc(tf('{} active', fmtParams(m.params.active)))}</small>` : ''}</td>
      <td>${esc(layersText(m))}</td>
      <td>${esc(fmtTokens(m.context))}</td>
      <td>${esc(fmtBytes(kvBytes(m, m.context)))}</td>
    </tr>`
  const head = `<thead><tr><th scope="col">${t('model')}</th><th scope="col">${t('parameters')}</th><th scope="col">${t('layers')}</th><th scope="col">${t('context')}</th><th scope="col">${t('KV cache at full context')}</th></tr></thead>`
  root.innerHTML = `
    <header class="head"><div><p class="eyebrow">${t('Architectures')}</p><div class="titlebar"><h1>${t('The model library')}</h1><p class="sub">${esc(tf('{} open language models, {}–{}, read from their own checkpoints', MODELS.length, Math.min(...MODELS.map((m) => +m.released.slice(0, 4))), Math.max(...MODELS.map((m) => +m.released.slice(0, 4)))))}</p></div></div></header>
    <div class="start-body library">
      <p class="lib-lead">${t('Each model opens on a page of its own: its layers, attention heads, experts, where the parameters are and the KV cache as the context grows, alone or diffed with any other model here. Parameters are counted from the checkpoint’s tensor shapes; the cache is for one sequence in 16-bit.')}</p>
      ${families().map(([family, ms]) => `<section><h2>${esc(family)}</h2><div class="lib-scroll"><table>${head}<tbody>${ms.map(([id]) => row(modelById(id))).join('')}</tbody></table></div></section>`).join('')}
    </div>`
  root.querySelectorAll<HTMLAnchorElement>('a[data-go]').forEach((a) => a.addEventListener('click', (e) => {
    if (!plainClick(e)) return
    e.preventDefault(); nav(a.dataset.go!)
  }))
  return () => {}
}
