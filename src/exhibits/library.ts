import { ico, escHTML } from '../ui/icons'
import { changeModelURL, modelChoices, modelName, chooseModel, modelMatch } from '../ui/modelPicker'
import { t, tf } from '../core/i18n'
import { getParams, setParams, routeHref } from '../core/link'
import { MODELS, kindOf, families, fmtBytes, fmtParams, fmtTokens, kvBytes, modelById, type Model } from '../lib/models/data'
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

function allModels(root: HTMLElement) {
  const row = (m: Model) => `<tr>
      <th scope="row"><a href="${routeHref('lineage/compare', `a=${m.id}`)}" data-route="lineage/compare?a=${esc(m.id)}">${esc(m.name)}</a> <small>${esc(m.org)} · ${esc(m.released)}</small></th>
      <td>${esc(fmtParams(m.params.total))}${m.moe ? ` <small>${esc(tf('{} active', fmtParams(m.params.active)))}</small>` : ''}</td>
      <td>${esc(layersText(m))}</td>
      <td>${esc(fmtTokens(m.context))}</td>
      <td>${esc(fmtBytes(kvBytes(m, m.context)))}</td>
    </tr>`
  const head = `<thead><tr><th scope="col">${t('model')}</th><th scope="col">${t('parameters')}</th><th scope="col">${t('layers')}</th><th scope="col">${t('context')}</th><th scope="col">${t('KV cache at full context')}</th></tr></thead>`
  root.insertAdjacentHTML(
    'beforeend',
    `<details class="directory"><summary>${t('All models')}</summary><div class="start-body library">
      <p class="lib-lead">${t('Select a model to inspect its layers or compare it with another model. Parameter counts come from the shapes of the tensors in each checkpoint. The KV cache estimate assumes one sequence at 16-bit precision.')}</p>
      ${families()
        .map(
          ([family, ms]) =>
            `<section><h2>${esc(family)}</h2><div class="lib-scroll"><table>${head}<tbody>${ms.map(([id]) => row(modelById(id))).join('')}</tbody></table></div></section>`,
        )
        .join('')}
    </div></details>`,
  )
}
function libraryCompare(root: HTMLElement, nav: Nav) {
  const $ = (s: string, r: ParentNode = root) => r.querySelector<HTMLElement>(s)!
  const $$ = (s: string, r: ParentNode = root) => r.querySelectorAll<HTMLElement>(s)
  const tray = $('.selectionBar'),
    launch = $('.launchCompare')
  const picks = modelChoices
  function edit(k: number, keepChoosing = false) {
    chooseModel(k, picks, (id) => {
      picks[k] = id
      sync()
      if (keepChoosing && picks.length === 1) {
        edit(1, true)
        return
      }
      if (keepChoosing && picks.length === 2) {
        openPair()
        return
      }
      $('.doCompare')?.focus({ preventScroll: true })
    })
  }
  function openPair() {
    if (picks.length !== 2) {
      edit(picks.length, true)
      return
    }
    nav(changeModelURL(picks[0], picks[1]))
  }
  function sync() {
    tray.hidden = !picks.length
    launch.hidden = !!picks.length
    root.querySelectorAll<HTMLInputElement>('.chooseRow input').forEach((box) => {
      box.checked = picks.includes(box.value)
      box.disabled = !box.checked && picks.length === 2
      box.closest('.modelLine')!.classList.toggle('isPicked', box.checked)
    })
    if (!picks.length) {
      tray.replaceChildren()
      return
    }
    tray.innerHTML =
      '<div class="chosen">' +
      [0, 1]
        .map((k) => {
          const id = picks[k],
            name = id ? modelName(id) : t('Add model')
          return (
            '<div class="chosenItem"><button class="chooseAgain" aria-haspopup="dialog">' +
            (id ? '<i></i>' : ico('plus', 14)) +
            '<strong>' +
            escHTML(name) +
            '</strong></button>' +
            (id
              ? '<button data-drop="' + k + '" aria-label="' + t('Remove ') + escHTML(name) + '">' + ico('close', 14) + '</button>'
              : '') +
            '</div>'
          )
        })
        .join('') +
      '</div><div class="trayActions"><button class="clearPair">' +
      t('Clear') +
      '</button><button class="solid doCompare">' +
      ico('compare', 17) +
      t('Compare') +
      ' (' +
      picks.length +
      '/2)</button></div>'
    $$('.chooseAgain', tray).forEach((b, k) => (b.onclick = () => edit(k)))
    $$('[data-drop]', tray).forEach(
      (b) =>
        (b.onclick = () => {
          picks.splice(+b.dataset.drop!, 1)
          sync()
        }),
    )
    $('.clearPair', tray).onclick = () => {
      picks.length = 0
      sync()
      launch.focus({ preventScroll: true })
    }
    $('.doCompare', tray).onclick = openPair
  }
  launch.onclick = openPair
  $('.modelbody').onchange = (e) => {
    const el = e.target as HTMLInputElement
    if (el.type !== 'checkbox') return
    if (el.checked && picks.length < 2 && !picks.includes(el.value)) picks.push(el.value)
    if (!el.checked && picks.includes(el.value)) picks.splice(picks.indexOf(el.value), 1)
    sync()
  }
  return sync
}
const colors: Record<string, string> = { F: '#588ddf', L: '#279c91', M: '#976ad3', S: '#79cdb0', K: '#e99e53', C: '#d97d98' }
interface LibraryView {
  page: number
  sort: number
  direction: number
  text: string
  filters: number[]
}
let libraryView: LibraryView | undefined
export function mountLibrary(root: HTMLElement, nav: Nav) {
  const $ = (s: string) => root.querySelector<HTMLElement>(s)!
  const $$ = (s: string) => root.querySelectorAll<HTMLElement>(s)
  const filter = (s: string) => root.querySelector<HTMLSelectElement>(s)!

  const orgs = Array.from(new Set(MODELS.map((m) => m.org))).sort()
  const types = [t('Dense'), t('Mixture of experts')]
  const select = (id: string, name: string, opts: string[]) =>
    `<select aria-label="${name}" id="${id}"><option value="">${id === 'org' ? t('Org.') : id === 'context' ? t('Context') : name}</option>${opts.map((v) => '<option>' + escHTML(v) + '</option>').join('')}</select>`
  root.innerHTML = `<div class="pageHeading"><div><h1>${t('Model library')}</h1><span class="count"></span></div><button class="solid launchCompare">${ico('compare')}${t('Compare models')}</button></div>
 <div class="toolbar"><label>${ico('lens')}<input type="search" placeholder="${t('Find a model')}" aria-label="${t('Search models')}"></label>
 ${select('org', t('Organization'), orgs)}${select('arch', t('Architecture'), types)}${select('context', t('Context length'), ['≥ 32K', '≥ 128K', '≥ 256K', '≥ 1M'])}
 <button class="reset">${t('Reset')}</button></div>
 <div class="selectionBar" hidden></div>
 <div class="matrixTable"><div class="modelrow labels">${[t('Model'), t('Organization'), t('Layers'), t('Parameters'), t('Active / token'), t('Context'), t('Attention by layer'), t('Released')].map((s, j) => (j === 6 ? '<span>' + s + '</span>' : '<button data-sort="' + j + '">' + s + ico('chevs', 13) + '</button>')).join('')}</div><div class="modelbody"></div></div>
 <div class="tablefoot"><div class="mLegend">${Object.keys(colors)
   .map(
     (k, i) =>
       `<span><i style="background:${colors[k]}"></i>${t(['Full', 'Linear', 'Latent', 'Sliding window', 'Compressed', 'Chunked'][i])}</span>`,
   )
   .join('')}</div>
 <div class="pager"><button aria-label="${t('Previous page')}">${ico('prev', 16)}</button><span></span><button aria-label="${t('Next page')}">${ico('next', 16)}</button></div></div>`
  const ui: Partial<LibraryView> = libraryView || {}
  let page = ui.page || 0,
    sort = ui.sort ?? 7,
    direction = ui.direction || -1
  root.querySelector('input')!.value = ui.text || ''
  ;['org', 'arch', 'context'].forEach((key, k) => (filter('#' + key).selectedIndex = ui.filters?.[k] || 0))
  const sync = libraryCompare(root, nav)
  const val = (m: Model) => [m.name, m.org, m.layers, m.params.total, m.params.active, m.context, '', m.released]
  function update() {
    const text = root.querySelector('input')!.value.toLowerCase(),
      org = filter('#org').value,
      arch = filter('#arch').selectedIndex,
      context = [0, 32768, 131072, 262144, 1048576][filter('#context').selectedIndex]
    const arr = MODELS.filter(
      (m) => (!org || org === m.org) && (!arch || !!m.moe === (arch === 2)) && m.context >= context && modelMatch(m, text.trim()),
    )
    arr.sort((a, b) => {
      const u = val(a)[sort],
        v = val(b)[sort]
      return direction * (typeof u === 'number' ? u - Number(v) : u.localeCompare(String(v)))
    })
    page = Math.max(0, Math.min(page, Math.ceil(arr.length / 8) - 1))
    libraryView = {
      page,
      sort,
      direction,
      text: root.querySelector('input')!.value,
      filters: ['org', 'arch', 'context'].map((id) => filter('#' + id).selectedIndex),
    }
    $('.count').textContent = tf(arr.length === 1 ? '{} model' : '{} models', arr.length)
    $('.modelbody').innerHTML =
      arr
        .slice(page * 8, page * 8 + 8)
        .map(
          (m) =>
            `<div class="modelLine"><label class="chooseRow"><input type="checkbox" value="${m.id}" aria-label="${t('Compare ') + escHTML(m.name)}"></label><a class="modelrow" aria-label="${escHTML(m.name)}" data-route="lineage/compare?a=${m.id}" href="${routeHref('lineage/compare', 'a=' + m.id)}"><strong>${escHTML(m.name)}</strong><span>${escHTML(m.org)}</span><span>${m.layers}</span><span>${fmtParams(m.params.total)}</span><span>${fmtParams(m.params.active)}</span><span>${fmtTokens(m.context)}</span><span class="layerbars">${Array.from(
              m.attn.codes,
            )
              .map((s, i) => '<i style="background:' + colors[kindOf(m, s)] + '" title="' + (i + 1) + ' · ' + kindOf(m, s) + '"></i>')
              .join('')}</span><span>${m.released}</span></a></div>`,
        )
        .join('') || '<p>' + t('No matches') + '</p>'
    sync()
    $('.pager span').textContent = (arr.length ? page + 1 : 0) + ' / ' + Math.ceil(arr.length / 8)
    root.querySelector<HTMLButtonElement>('.pager button')!.disabled = page === 0
    root.querySelector<HTMLButtonElement>('.pager button:last-child')!.disabled = (page + 1) * 8 >= arr.length
    $$('[data-sort]').forEach((el) => el.classList.toggle('sorted', Number(el.dataset.sort) === sort))
  }
  root.querySelectorAll<HTMLInputElement | HTMLSelectElement>('.toolbar select,.toolbar input').forEach(
    (el) =>
      (el.oninput = () => {
        page = 0
        update()
      }),
  )
  $('.reset').onclick = () => {
    root.querySelectorAll<HTMLInputElement | HTMLSelectElement>('.toolbar select,.toolbar input').forEach((el) => (el.value = ''))
    page = 0
    sort = 7
    direction = -1
    update()
  }
  $$('[data-sort]').forEach(
    (el) =>
      (el.onclick = () => {
        const j = +el.dataset.sort!
        direction = sort === j ? -direction : j < 2 ? 1 : -1
        sort = j
        page = 0
        update()
      }),
  )
  root.querySelectorAll<HTMLButtonElement>('.pager button').forEach(
    (b, j) =>
      (b.onclick = () => {
        page += j ? 1 : -1
        update()
        if (innerWidth <= 750) $('.matrixTable').scrollIntoView({ block: 'start' })
      }),
  )
  update()
  if (getParams().get('compare') === '1') {
    setParams({ compare: null }, 'models')
    queueMicrotask(() => {
      if (root.isConnected && !modelChoices.length) $('.launchCompare')?.click()
    })
  }

  allModels(root)
  return () => {}
}
