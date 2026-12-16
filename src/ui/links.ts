import { routeHref } from '../core/link'
import { t } from '../core/i18n'
import { lastPlace } from '../core/progress'
import { pageName } from '../exhibits/registry'
import { escHTML, ico } from './icons'

export function href(target: string) {
  const [route, qs] = target.split('?')
  return escHTML(routeHref(route, qs))
}

export function ref(target: string, name: string, icon = '', cl = '') {
  return `<a class="${cl}" href="${href(target)}" data-route="${escHTML(target)}">${icon ? ico(icon) : ''}${escHTML(name)}</a>`
}

export function resumeLink() {
  const last = lastPlace()
  const name = last && pageName(last.route)
  return last && name && last.route !== 'start'
    ? ref(last.route + '?' + last.qs, t('Resume') + ' · ' + t(name), 'play', 'st-resume home-resume')
    : ''
}
