import { t, tf } from '../core/i18n'
import { activePlayer } from '../core/player'
import { fmtParams, fmtTokens, modelById, MODELS, type Model } from '../lib/models/data'
import { ico, escHTML } from './icons'

export const modelChoices: string[] = []
const $ = (s: string, root: ParentNode) => root.querySelector<HTMLElement>(s)!
const $$ = (s: string, root: ParentNode) => root.querySelectorAll<HTMLElement>(s)

export const modelName = (id: string) => modelById(id).name
export const changeModelURL = (a: string, b: string) => 'lineage/compare?' + new URLSearchParams({ a, b, phase: 'layers' }).toString()
const normalizeModel = (text: string) => text.toLowerCase().replace(/[\s.\-_/]+/g, '')
export const modelMatch = (m: Model, q: string) =>
  !q || [m.name, m.id, m.org, m.family, m.org + ' ' + m.name].some((v) => normalizeModel(v || '').includes(normalizeModel(q)))

export function chooseModel(slot: number, values: string[], accept: (id: string) => void) {
  const dialog = document.querySelector<HTMLDialogElement>('#modelPicker')!,
    other = values[1 - slot],
    active = values[slot]
  const title = t('Select model ') + (slot ? 'B' : 'A')
  const player = activePlayer,
    playing = player?.playing
  if (player && playing) player.setPlaying(false)
  const restore = () => {
    if (player && playing && player === activePlayer) player.setPlaying(true)
  }
  const searchLabel = t('Search by model or organization')
  dialog.innerHTML =
    '<div class="chooserTop"><h2 id="pickTitle">' +
    title +
    '</h2><button aria-label="' +
    t('Close') +
    '">' +
    ico('close') +
    '</button></div>' +
    (other ? '<div class="pickOther">' + t('Comparing with ') + escHTML(modelName(other)) + '</div>' : '') +
    '<div class="pickSearch">' +
    ico('lens', 18) +
    '<input autocomplete="off" autofocus type="search" role="combobox" aria-controls="modelCandidates" aria-expanded="true" aria-autocomplete="list" aria-label="' +
    searchLabel +
    '" placeholder="' +
    t('Model or organization') +
    '"></div><div class="pickList" id="modelCandidates" role="listbox" aria-label="' +
    title +
    '"></div><span class="sr-only pickCount" role="status"></span>'
  const box = dialog.querySelector('input')!,
    list = $('.pickList', dialog),
    close = $('.chooserTop button', dialog)
  let options: Model[] = [],
    pos = 0,
    done = false
  function size() {
    dialog.style.setProperty('--space', Math.max(190, Math.floor(window.visualViewport?.height || innerHeight) - 28) + 'px')
  }
  const life = new AbortController()
  window.visualViewport?.addEventListener('resize', size, { signal: life.signal })
  function finish(id?: string) {
    if (done) return
    done = true
    life.abort()
    dialog.close()
    if (id) accept(id)
    restore()
  }
  function indicate(idx: number, scroll: boolean) {
    if (!options.length) return
    list.children[pos]?.classList.remove('active')
    pos = (idx + options.length) % options.length
    const hit = list.children[pos]
    hit.classList.add('active')
    box.setAttribute('aria-activedescendant', hit.id)
    if (scroll) hit.scrollIntoView({ block: 'nearest' })
  }
  function paint() {
    const q = box.value.trim(),
      key = normalizeModel(q)
    const rank = (m: Model) =>
      key ? (normalizeModel(m.name) === key ? 3 : normalizeModel(m.name).startsWith(key) ? 2 : 1) : m.id === active ? 2 : 1
    options = MODELS.filter((m) => m.id !== other && modelMatch(m, q)).sort(
      (a, b) =>
        rank(b) - rank(a) || a.org.localeCompare(b.org) || b.released.localeCompare(a.released) || a.name.localeCompare(b.name),
    )
    list.innerHTML =
      options
        .map(
          (m, k) =>
            '<div class="pickOption" id="candidate-' +
            k +
            '" data-pos="' +
            k +
            '" role="option" aria-selected="' +
            (active === m.id) +
            '"><div><strong>' +
            escHTML(m.name) +
            '</strong><small>' +
            escHTML(m.org) +
            ' · ' +
            fmtParams(m.params.total) +
            ' · ' +
            fmtTokens(m.context) +
            '</small></div>' +
            (m.id === active ? ico('check') : ico('next', 16)) +
            '</div>',
        )
        .join('') || '<p>' + t('No matching models') + '</p>'
    $('.pickCount', dialog).textContent = tf('{} models', options.length)
    list.scrollTop = 0
    box.removeAttribute('aria-activedescendant')
    indicate(0, false)
  }
  box.oninput = paint
  box.onkeydown = (e) => {
    if (e.isComposing || !options.length) return
    if (e.key === 'Enter') {
      e.preventDefault()
      finish(options[pos].id)
      return
    }
    if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
      e.preventDefault()
      indicate(pos + (e.key === 'ArrowUp' ? -1 : 1), true)
    }
  }
  list.onpointermove = (e) => {
    const item = (e.target as Element).closest<HTMLElement>('[data-pos]')
    if (item && e.pointerType === 'mouse') indicate(+item.dataset.pos!, false)
  }
  list.onclick = (e) => {
    const item = (e.target as Element).closest<HTMLElement>('[data-pos]')
    if (item) finish(options[+item.dataset.pos!]?.id)
  }
  close.onclick = () => finish()
  dialog.oncancel = (e) => {
    e.preventDefault()
    finish()
  }
  dialog.onclick = (e) => {
    if (e.target === dialog) {
      const r = dialog.getBoundingClientRect()
      if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) finish()
    }
  }
  dialog.onclose = () => {
    if (dialog.open) return // a second selection may already be in progress
    life.abort()
    dialog.replaceChildren()
    dialog.onclose = null
    dialog.oncancel = null
    dialog.onclick = null
  }
  size()
  paint()
  dialog.showModal()
  box.focus({ preventScroll: true })
}
export function renderPair(host: HTMLElement, pair: string[], change: (a: string, b: string) => void) {
  const update = (values: string[], focus: string) => {
    const [a, b] = values
    if (!a || a === b) return
    change(a, b)
    if (modelChoices.length) modelChoices.splice(0, 2, ...values.filter(Boolean))
    $(focus, host)?.focus({ preventScroll: true })
  }
  const slot = (k: number) => {
    const id = pair[k],
      which = k ? 'B' : 'A',
      text = id ? modelName(id) : t('Compare with…')
    return (
      '<button class="modelSlot slot' +
      which +
      (id ? '' : ' placeholder') +
      '" aria-label="' +
      t('Model ') +
      which +
      ' · ' +
      escHTML(text) +
      '" aria-haspopup="dialog">' +
      (id ? '<i aria-hidden="true"></i>' : ico('plus', 18)) +
      '<strong>' +
      escHTML(text) +
      '</strong>' +
      (id ? ico('down', 17) : '') +
      '</button>'
    )
  }
  host.innerHTML =
    slot(0) +
    (pair[1]
      ? '<button class="swapPair" aria-label="' +
        t('Swap models') +
        '" title="' +
        t('Swap models') +
        '">' +
        ico('compare', 20) +
        '</button>'
      : '') +
    '<div class="slotWrap">' +
    slot(1) +
    (pair[1]
      ? '<button class="removePair" title="' +
        t('Remove model B') +
        '" aria-label="' +
        t('Remove model B') +
        '">' +
        ico('close', 16) +
        '</button>'
      : '') +
    '</div>'
  $$('.modelSlot', host).forEach(
    (button, k) =>
      (button.onclick = () =>
        chooseModel(k, pair, (id) => {
          const vals = pair.slice()
          vals[k] = id
          update(vals, k ? '.slotB' : '.slotA')
        })),
  )
  if (pair[1]) {
    $('.swapPair', host).onclick = () => update([pair[1], pair[0]], '.swapPair')
    $('.removePair', host).onclick = () => update([pair[0], ''], '.slotB')
  }
}
