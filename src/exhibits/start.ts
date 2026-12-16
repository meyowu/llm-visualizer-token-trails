import { t, tf } from '../core/i18n'
import { getParams, setParams } from '../core/link'
import { nextDist, presets } from '../lib/gpt2/data'
import { escHTML } from '../ui/icons'
import { ref, href, resumeLink } from '../ui/links'
import { title } from '../ui/topics'

export function mountStart(root: HTMLElement) {
  const $ = (s: string) => root.querySelector<HTMLElement>(s)!
  const ps = presets()
  root.innerHTML = `<div class="crumbs">${ref('explore', t('Explore'), 'grid')}<i>/</i> GPT-2 small</div>
 <div class="titlerow"><h1>${title('start')}</h1>${ref('models', t('Model library'), 'cube', 'flat')}</div>
 <div class="predict">
 <div class="dist">
 <div class="promptRow">GPT-2 small <select aria-label="${t('Prompt')}">${ps.map((p, i) => '<option value="' + i + '">' + escHTML(p.text) + '</option>').join('')}</select></div>
 <div class="phrase"></div><div class="barHead">${t('Next token')} <span>${t('Probability')}</span></div>
 <ol></ol></div>
 <div class="explain"><h2>${t('Output distribution')}</h2><p id="distcaption"></p>
 <p>${t('GPT-2 assigns a probability to each of the 50,257 tokens in its vocabulary. The chart shows the top five. Choose a different prompt to compare predictions.')}</p>
 <details><summary>${t('Architecture')}</summary>${t('12 decoder blocks, 768 hidden dimensions, 12 attention heads.')}</details>
 <details><summary>${t('Parameter distribution')}</summary>${t('MLP 56.7M · Token embeddings 38.6M · Attention 28.3M · Position embeddings 0.79M · LayerNorm 0.04M')}</details>
 <div class="quick">${ref('anatomy', title('anatomy'), 'layers')}${ref('anatomy/unembed', title('anatomy/unembed'))}${ref('foundations', title('foundations'))}${resumeLink()}</div></div></div>`
  const set = () => {
    const p = ps[+select.value],
      d = nextDist(p.passes[0].next, 1, 5),
      best = d.rows[0]
    $('.phrase').innerHTML = escHTML(p.text) + ' <b>' + escHTML(best.text) + '</b>'
    $('.dist ol').innerHTML = d.rows
      .map(
        (r) =>
          `<li><span>${escHTML(r.text)}</span><div><i style="width:${(r.p / best.p) * 100}%"></i></div><span>${(100 * r.p).toFixed(1)}%</span></li>`,
      )
      .join('')
    const prob = (best.p * 100).toFixed(1) + '%'

    $('#distcaption').textContent = tf('GPT-2 ranks “{}” first, with a probability of {}.', best.text.trim(), prob)
    for (const a of root.querySelectorAll<HTMLAnchorElement>('.explain .quick a:not(.st-resume)')) {
      const route = a.dataset.route!.split('?')[0]
      if (route === 'anatomy' || route === 'anatomy/unembed') {
        a.dataset.route = route + '?prompt=' + p.key
        a.href = href(a.dataset.route)
      }
    }
  }
  const select = root.querySelector('select')!
  select.selectedIndex = Math.max(
    0,
    ps.findIndex((p) => p.key === getParams().get('prompt')),
  )
  select.onchange = () => {
    setParams({ prompt: ps[select.selectedIndex].key }, 'start')
    set()
  }
  set()
  return () => {}
}
