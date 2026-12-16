import { t } from '../core/i18n'
import { getParams } from '../core/link'
import { ico, escHTML } from '../ui/icons'
import { ref, href } from '../ui/links'
import { groups, groupName, title, tiles, tile } from '../ui/topics'
import { CATEGORIES, exhibitsOf, START, FOUNDATIONS } from './registry'

export function mountExplore(root: HTMLElement) {
  const key = getParams().get('g'),
    i = key && /^[0-5]$/.test(key) ? Number(key) : -1
  const lists = [
    ...CATEGORIES.map((c) => exhibitsOf(c).filter((e) => e.route && !e.hidden && e.route !== 'models')),
    [START, FOUNDATIONS],
  ]
  const heading = i < 0 ? t('Explore') : groupName(i)
  const filters = [t('All'), ...lists.map((_, j) => groupName(j))]
  root.innerHTML = `<div class="pageHeading"><h1>${heading}</h1><button class="flat" data-search>${ico('lens')}${t('Search')}</button></div>
 <div class="filters">${filters.map((n, j) => ref('explore' + (j ? '?g=' + (j - 1) : ''), n, '', i === j - 1 ? 'sel' : '')).join('')}</div>
 ${
   i < 0
     ? '<div class="collection">' +
       groups
         .map(
           (_, j) =>
             '<section>' +
             tile(j) +
             '<div class="sublist">' +
             lists[j].map((e) => ref(e.route!, title(e.route!))).join('') +
             '</div></section>',
         )
         .join('') +
       '</div><div class="quick">' +
       lists[5].map((e) => ref(e.route!, title(e.route!))).join('') +
       '</div>'
     : '<div class="resultsGrid">' +
       lists[i]
         .map(
           (e) =>
             `<a data-route="${e.route}" href="${href(e.route!)}"><strong>${escHTML(title(e.route!))}</strong><span>${escHTML(t(e.tag))}</span></a>`,
         )
         .join('') +
       '</div>'
 }`
  tiles(root)
  return () => {}
}
