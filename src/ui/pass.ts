import { t, tf } from '../core/i18n'
import { readAddress } from '../core/link'
import { escHTML, ico } from './icons'
import { href } from './links'
// The six detail pages are distinct from the seven timed phases of the overview.
export const passRoutes = [
  'anatomy',
  ...['tokenizer', 'embedding', 'layernorm', 'attention', 'mlp', 'unembed'].map((v) => 'anatomy/' + v),
]
const passLabels = () => [t('Overview'), t('Tokenizer'), t('Embedding'), 'LayerNorm', t('Attention'), 'MLP', t('Unembed & sampling')]
export function passTarget(idx: number) {
  const route = passRoutes[idx]
  if (idx !== 0) return route
  const active = passRoutes.indexOf(readAddress().route)
  if (sessionOverview) return 'anatomy?' + sessionOverview
  const phase = [null, 'tokenize', 'embed', 'attn', 'attn', 'mlp', 'unembed'][active]
  return phase ? route + '?phase=' + phase : route
}
export function passNavigation(idx: number) {
  const labels = passLabels(),
    last = idx === labels.length - 1
  const locate = (n: number) =>
    'href="' + href(passTarget(n)) + '" data-route="' + escHTML(passTarget(n)) + '" title="' + escHTML(labels[n]) + '"'
  const back = ico('prev', 16) + t('Previous')
  const prior =
    idx === 0
      ? '<span class="runEdge off" aria-disabled="true">' + back + '</span>'
      : '<a class="runEdge previous" rel="prev" ' + locate(idx - 1) + '>' + back + '</a>'
  const next =
    '<a class="runEdge following" ' +
    (last ? '' : 'rel="next" ') +
    locate(last ? 0 : idx + 1) +
    '>' +
    (last ? t('Overview') : t('Next')) +
    ico(last ? 'layers' : 'next', 16) +
    '</a>'
  const steps = labels
    .map((s, n) => (n === idx ? '<span aria-current="page">' + escHTML(s) + '</span>' : '<a ' + locate(n) + '>' + escHTML(s) + '</a>'))
    .join('')
  const compact =
    '<label class="runMenu">' +
    ico('list', 16) +
    '<span>' +
    (idx ? t('Steps') + ' ' + idx + '/6' : t('All steps')) +
    '</span>' +
    ico('down', 14) +
    '<select aria-label="' +
    t('Jump to a forward pass step') +
    '">' +
    labels
      .map(
        (s, n) => '<option value="' + n + '" ' + (n === idx ? 'selected' : '') + '>' + (n ? n + ' · ' : '') + escHTML(s) + '</option>',
      )
      .join('') +
    '</select></label>'
  return (
    '<nav class="runBar" aria-label="' +
    t('Forward pass steps') +
    '">' +
    prior +
    '<div class="runSteps">' +
    steps +
    '</div>' +
    compact +
    next +
    '</nav>'
  )
}
export function passDrilldown(phase: string) {
  const list =
    ({ tokenize: [1], embed: [2], attn: [4], mlp: [5], stack: [3, 4, 5], unembed: [6], pick: [6] } as Record<string, number[]>)[
      phase
    ] || []
  return list
    .map((i) => {
      const name = phase === 'pick' ? t('Sampling') : passLabels()[i]
      const link = passRoutes[i] + (phase === 'pick' ? '?phase=sample' : phase === 'unembed' ? '?phase=logits' : '')
      return (
        '<a href="' +
        href(link) +
        '" data-route="' +
        link +
        '">' +
        (list.length > 1 ? escHTML(name) : tf('View {}', escHTML(name))) +
        ico('arrow', 15) +
        '</a>'
      )
    })
    .join('')
}

// A copied Overview link includes the last pass the reader saw during this visit.
let sessionOverview = ''
export function rememberOverview(params: Record<string, string>) {
  sessionOverview = new URLSearchParams(params).toString()
}
