import { TERMS } from '../core/glossary'
import { t, termText } from '../core/i18n'
import { MODELS } from '../lib/models/data'
import { CATEGORIES, exhibitsOf, HOME, START, EXPLORE, FOUNDATIONS, GLOSSARY } from '../exhibits/registry'
import { escHTML, ico } from './icons'
import { href } from './links'
import { groupName, groupOf } from './topics'

export function showSearch() {
  if (document.querySelector('dialog[open]')) return
  const search = document.querySelector<HTMLDialogElement>('#search')!
  const items: [string, string, string, string, string[]][] = []

  for (const e of [HOME, EXPLORE, START, FOUNDATIONS, GLOSSARY, ...CATEGORIES.flatMap(exhibitsOf)]) {
    if (!e.route || e.hidden) continue
    const name = t(e.name)
    items.push([e.route, name, groupName(groupOf(e.route)), [e.route, e.name, name, e.tag, t(e.tag)].join(' '), [e.name, name]])
  }
  for (const m of MODELS)
    items.push(['lineage/compare?a=' + m.id, m.name, m.org, [m.org, m.name, m.id, m.family].join(' '), [m.name, m.id]])
  for (const e of TERMS) {
    const z = termText(e.term, e.def, e.match)
    items.push([
      'glossary?term=' + encodeURIComponent(e.term),
      z.term,
      t('Glossary'),
      [z.term, e.term, ...z.match].join(' '),
      [z.term, e.term],
    ])
  }
  search.innerHTML = `<div class="searchfield">${ico('lens', 21)}<input id="q" autofocus autocomplete="off" aria-label="${t('Search')}" placeholder="${t('Search topics, terms, models')}"><button aria-label="${t('Close')}">${ico('close')}</button></div><div class="results"></div>`
  const box = search.querySelector('input')!,
    out = search.querySelector<HTMLElement>('.results')!
  let pos = 0
  function list() {
    const q = box.value.trim().toLowerCase()
    pos = 0
    const score = (a: (typeof items)[number]) =>
      Math.max(
        ...a[4].map((name) => {
          const v = name.toLowerCase()
          return v === q ? 3 : v.startsWith(q) ? 2 : v.includes(q) ? 1 : 0
        }),
      )
    const arr = q
      ? items
          .filter((a) => a[3].toLowerCase().includes(q))
          .sort((a, b) => score(b) - score(a))
          .slice(0, 80)
      : ['anatomy/attention', 'anatomy', 'serving/kv-cache', 'serving/continuous-batching', 'agents/react', 'models', 'glossary'].map(
          (r) => items.find((i) => i[0] === r)!,
        )
    out.innerHTML =
      arr
        .map(
          ([url, title, cat]) =>
            `<a data-route="${escHTML(url)}" href="${href(url)}"><span>${escHTML(title)}</span><small>${escHTML(cat)}</small></a>`,
        )
        .join('') || '<p>' + t('No matches') + '</p>'
    out.querySelector('a')?.classList.add('focus')
    out.scrollTop = 0
  }
  box.oninput = list
  box.onkeydown = (e) => {
    if (e.isComposing) return
    const a = out.querySelectorAll('a')
    if (!a.length) return
    if (e.key === 'Enter') {
      a[pos].click()
      return
    }
    if (['ArrowUp', 'ArrowDown'].includes(e.key)) {
      e.preventDefault()
      a[pos].classList.remove('focus')
      pos = (pos + a.length + (e.key === 'ArrowUp' ? -1 : 1)) % a.length
      a[pos].classList.add('focus')
      a[pos].scrollIntoView({ block: 'nearest' })
    }
  }
  search.querySelector('button')!.onclick = () => search.close()

  search.onclick = (e) => {
    if (e.target === search) search.close()
  }
  list()
  search.showModal()
  box.focus()
}
