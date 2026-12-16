import { ico } from '../ui/icons'
import { ref } from '../ui/links'
import { copyText } from '../ui/copy'
import { compactLabel, groupOf, groupName, title as pageTitle } from '../ui/topics'
import { passRoutes, passTarget, passNavigation } from '../ui/pass'
import { readAddress } from './link'
import { pageName } from '../exhibits/registry'
import { withTerms } from './glossary'
import { t, lang } from './i18n'
import { legendList, type LegendId } from './legend'
import { pref } from './prefs'
import { C, type RGB } from './theme'

/** The shared page frame of an exhibit: header, stage, formula strip, caption line and control bar. */
export interface Spec {
  label: string
  value: string
  /** The real model's value, shown faintly after the drawn one, as "GPT-2 768". */
  real?: string
  /** What `real` refers to; defaults to GPT-2, '' for a plain note. */
  realLabel?: string
}

export interface FrameOptions {
  eyebrow: string
  title: string
  subtitle: string
  specs: Spec[]
  back?: { label: string; onClick: () => void }
  /** Reserve a strip under the stage for the focused cell's formula and note (detail views). */
  formula?: boolean
  /** How to inspect this view, shown faintly in the formula strip. */
  formulaHint?: string
  /** Which visual-language entries appear on this page (omit for the full site legend). */
  legend?: LegendId[]
  /** Show the colour-blind palette switch inside the legend (defaults to true). */
  legendPalette?: boolean
  /** Header numbers note: 'toy' (drawn vs real GPT-2), 'compare' (model vs GPT-2), or false (auto-inferred from specs if omitted). */
  legendNote?: 'toy' | 'compare' | false
}

/** One run of the formula line: text, its colour (C.ink / C.ink2 / C.mute or a token hue), optional alpha. */
export type FormulaSeg = [string, RGB, number?]

export interface Frame {
  stageHost: HTMLElement
  controls: HTMLElement
  /** title: phase name; sub: optional short form (hidden when equal to title). */
  setCaption(title: string, sub: string, text: string, shape: string): void
  setSubtitle(s: string): void
  /** Replace the page's heading (a page about one of several things names the one on screen). Not translated. */
  setTitle(s: string): void
  /** Replace the header's specs (pages whose subject changes, like the architecture diff). */
  setSpecs(specs: Spec[]): void
  /** Show a formula line and note under the stage (null clears it); `announce` also reads it to screen readers. */
  setFormula(segs: FormulaSeg[] | null, note?: string, announce?: boolean): void
  /** Replace the hint under the formula strip ('' hides it), e.g. per phase. */
  setHint(s: string): void
}

const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!)
/**
 * Escape text and render identifiers like W_Q, d_model or x_{t−1} with a real subscript. Greek letters and
 * math signs are wrapped too, so uppercase labels (timeline, specs) never turn σ into Σ.
 */
export const rich = (s: string) =>
  esc(s)
    .replace(
      /(?<![|_A-Za-z\u0391-\u03c9\u1f00-\u1fff\u0300-\u036f])((?:[A-Za-z\u0391-\u03c9\u1f00-\u1fff][\u0300-\u036f]*){1,2})_(?:\{([^}]+)\}|([A-Za-z0-9\u2205]+))/g,
      (_, b: string, br?: string, sub?: string) => `<span class="m">${b}<sub>${br ?? sub}</sub></span>`,
    )
    .replace(/(?:[A-Za-z]\u0302|[\u0370-\u03ff\u221a\u2211\u1d40])[A-Za-z0-9\u0302\u0370-\u03ff\u1d40]*/g, '<span class="m">$&</span>')

const specsHtml = (specs: Spec[]) =>
  specs
    .map(
      (s) =>
        `<div><dt>${rich(t(s.label))}</dt><dd>${rich(t(s.value))}${s.real ? `<small>${rich([t(s.realLabel ?? 'GPT-2'), t(s.real)].filter(Boolean).join(' '))}</small>` : ''}</dd></div>`,
    )
    .join('')

function inferLegendNote(specs: Spec[]): 'toy' | 'compare' | false {
  const hasGpt2 = specs.some((s) => s.real && (s.realLabel ?? 'GPT-2') === 'GPT-2')
  if (!hasGpt2) return false
  if (specs.some((s) => s.realLabel === 'vs' || s.realLabel === 'trained on')) return 'compare'
  return 'toy'
}

const ROLE = (c: RGB) => (c === C.ink ? 'f-ink' : c === C.ink2 ? 'f-ink2' : c === C.mute ? 'f-mute' : '')

export function createFrame(root: HTMLElement, o: FrameOptions): Frame {
  const q = <E extends HTMLElement = HTMLElement>(s: string) => root.querySelector<E>(s)!
  const route = readAddress().route,
    model = route === 'lineage/compare',
    id = groupOf(route)
  const subject = model ? o.title : pageTitle(route),
    en = pageName(route)
  const secondary = !model && lang === 'zh' && en && en !== subject && !/[a-z]{3}/i.test(subject) ? '<em>' + esc(en) + '</em>' : ''
  const txt = model ? o.title : compactLabel(route, o.specs[0]?.value)
  const links = model
    ? ref('models', t('Model library'), 'cube')
    : ref('explore', t('Explore'), 'grid') + '<i>/</i>' + ref('explore?g=' + (id < 0 ? 5 : id), groupName(id))
  const pathID = passRoutes.indexOf(route)
  const pathCrumb = pathID > 0 ? '<i>/</i>' + ref(passTarget(0), pageTitle('anatomy'), '', 'overviewLink') : ''
  const fmt = o.formula ? '<div class="f-line"></div><div class="f-note"></div>' : ''
  const iconTune = t('Parameters')
  root.innerHTML = `<div class="crumbs">${links}${pathCrumb}</div>
 <div class="titlerow ${model ? 'compareTitle' : ''}"><div><h1>${esc(subject)}</h1>${secondary}${model ? '<div class="pairTools"></div>' : ''}</div><div class="actions">
 <button class="flat copyLink" aria-label="${t('Copy link')}">${ico('link')}<span>${t('Copy link')}</span></button>
 </div></div>
 ${pathID >= 0 ? passNavigation(pathID) : ''}
 <div class="space">
  <section class="workbench"><div class="video">
   <div class="toolrow"><button class="subject">${ico('cube')}<span>${esc(txt)}</span>${ico('down', 13)}</button>
    <div class="toolend"><button class="tune">${ico('tune')}${iconTune}</button><button class="zoom" aria-label="${t('Zoom')}">${ico('lens', 17)}<span>＋</span></button></div></div>
   <div class="stage"></div><div class="transport"></div>
  </div>
  <details class="readout"><summary>${ico('act')}<span class="cap-shape"></span>${ico('down', 16)}</summary>
  <div class="readbody">${fmt}<div class="f-hint">${esc(t(o.formulaHint ?? ''))}</div></div></details>
  <div class="related"></div></section>
  <aside class="side">
   <div class="tabs">${[
     ['flow', t('Flow'), 'list'],
     ['code', t('Code'), 'code'],
     ['refs', t('Sources'), 'book'],
   ]
     .map(([tab, name, path]) => ' <button data-tab="' + tab + '">' + ico(path, 17) + name + '</button>')
     .join('')}</div>
   <div class="flowPane panel"><div class="sequence"></div><div class="caption" aria-live="polite" aria-atomic="true"><div class="cap-text"></div><button class="readmore"></button>${pathID === 0 ? '<div class="openDetail"></div>' : ''}</div></div>
   <div class="codePane panel" hidden>${t('No code for this view.')}</div><div class="refsPane panel" hidden>${t('No external references.')}</div>
   <div class="settings panel" hidden><div class="settings-title">${ico('tune')}${iconTune}<button class="close" aria-label="${t('Close')}">${ico('close')}</button></div>
     <div class="sub">${rich(t(o.subtitle))}</div><div class="controls"><dl class="specs">${specsHtml(o.specs)}</dl></div>
   </div>
  </aside>
 </div>`

  if (pathID >= 0) {
    const select = q<HTMLSelectElement>('.runMenu select')
    select.onchange = () => {
      const target = passTarget(Number(select.value))
      Array.from(root.querySelectorAll<HTMLAnchorElement>('.runSteps a'))
        .find((a) => a.dataset.route === target)
        ?.click()
    }
  }
  if (pathID === 0) q('.related').innerHTML = ref('serving/kv-cache', 'KV Cache', 'arrow')
  if (o.back && pathID < 0) {
    const back = document.createElement('button')
    back.className = 'back'
    back.textContent = '← ' + t(o.back.label)
    back.onclick = o.back.onClick
    q('.related').append(back)
  }
  const tabs = root.querySelectorAll<HTMLButtonElement>('[data-tab]')
  let prev = 'flow'
  function tab(v: string) {
    if (v !== 'params') prev = v
    tabs.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.tab === v)))
    q('.tabs').hidden = v === 'params'
    q('.settings').hidden = v !== 'params'
    q('.tune').setAttribute('aria-pressed', String(v === 'params'))
    for (const k of ['flow', 'refs', 'code']) q('.' + k + 'Pane').hidden = k !== v
  }
  tabs.forEach((b) => (b.onclick = () => tab(b.dataset.tab!)))
  let opener: HTMLElement
  q('.close').onclick = () => {
    tab(prev)
    opener?.focus({ preventScroll: true })
  }
  for (const b of [q('.subject'), q('.tune')])
    b.onclick = () => {
      opener = b
      tab(q('.settings').hidden ? 'params' : prev)
      if (innerWidth < 930) q('.side').scrollIntoView({ block: 'nearest' })
    }
  tab('flow')
  q('.copyLink').onclick = () => copyText(location.protocol === 'file:' ? location.hash : location.href)
  // how to read the pictures, under the controls; collapsed by default
  const legend = document.createElement('details')
  legend.className = 'legend legend-d'
  const showPalette = o.legendPalette !== false
  const noteKind = o.legendNote !== undefined ? o.legendNote : inferLegendNote(o.specs)
  const noteText =
    noteKind === 'toy'
      ? 'In the header, a plain number is what the drawing uses and the fainter “GPT-2” figure is the real model’s size.'
      : noteKind === 'compare'
        ? 'In the header, the plain number is this model’s size and the fainter “GPT-2” figure is GPT-2 small for comparison.'
        : ''
  legend.innerHTML =
    `<summary>${t('How to read the pictures')}</summary>` +
    legendList(o.legend) +
    (showPalette ? `<label class="legend-opts"><input type="checkbox"> ${t('Colour-blind-safe colours')}</label>` : '') +
    (noteText ? `<p class="legend-note">${t(noteText)}</p>` : '')
  q('.settings').append(legend)
  const cvd = legend.querySelector<HTMLInputElement>('input')
  if (cvd) {
    cvd.checked = document.documentElement.dataset.palette === 'cvd'
    cvd.addEventListener('change', () => {
      if (cvd.checked) document.documentElement.dataset.palette = 'cvd'
      else delete document.documentElement.dataset.palette
      pref.set('palette', cvd.checked ? 'cvd' : '')
    })
  }
  // what a keyboard or touch inspection finds, read out to screen readers
  const live = document.createElement('p')
  live.className = 'sr-live'
  live.setAttribute('aria-live', 'polite')
  root.appendChild(live)

  const text = q('.cap-text'),
    shape = q('.cap-shape'),
    sub = q('.sub'),
    more = q('.readmore')
  let full = false
  const shrink = () => {
    text.classList.toggle('clamp', !full)
    more.innerHTML = t(full ? 'Less' : 'Read more') + ico(full ? 'up' : 'down', 14)
    more.setAttribute('aria-expanded', String(full))
  }
  const measure = () => {
    if (!full && text.clientHeight) more.hidden = text.scrollHeight <= text.clientHeight + 1
  }
  const observer = new ResizeObserver(measure)
  observer.observe(text)
  root.addEventListener('tt-dispose', () => observer.disconnect(), { once: true })
  more.onclick = () => {
    full = !full
    shrink()
    measure()
  }
  const fLine = root.querySelector('.f-line'),
    fNote = root.querySelector('.f-note'),
    fHint = root.querySelector<HTMLElement>('.f-hint')
  let last = '',
    lastF = '',
    lastFAt = 0
  let pendingF: (() => void) | null = null
  return {
    stageHost: q('.stage'),
    controls: q('.controls'),
    setCaption(a, b, c, d) {
      a = t(a)
      b = t(b)
      c = t(c)
      d = t(d)
      const key = a + b + c + d
      if (key === last) return
      last = key
      text.innerHTML = withTerms(
        rich(
          c
            .replaceAll('controls below', 'controls in Parameters')
            .replaceAll('arrows below', 'arrows in Parameters')
            .replaceAll('在下方切换', '在参数面板切换'),
        ),
      )
      shape.innerHTML = rich(d || b || t(o.subtitle))
      full = false
      shrink()
      more.hidden = false
      measure()
    },
    setHint(s) {
      s = t(s)
      if (!fHint || (fHint.textContent === s && fHint.hidden === !s)) return
      fHint.textContent = s
      fHint.hidden = !s
    },
    setSpecs(specs) {
      const html = specsHtml(specs),
        dl = q('.specs')
      if (dl.innerHTML !== html) dl.innerHTML = html
    },
    setTitle(s) {
      q('h1').textContent = s
      q('.subject span').textContent = s
    },
    setSubtitle(s) {
      const html = rich(t(s))
      if (sub.innerHTML !== html) sub.innerHTML = html
    },
    setFormula(segs, note = '', announce = false) {
      segs = segs && segs.map(([x, c, a]) => [t(x), c, a] as FormulaSeg)
      note = t(note)
      if (announce && segs) live.textContent = segs.map((g) => g[0]).join('') + '. ' + note
      if (!fLine || !fNote) return
      const line = (segs ?? [])
        .map(([t, c, a]) => {
          // a short part (a value with its unit, a name) never breaks across lines; the line breaks between parts
          const role = ROLE(c),
            op = a !== undefined && a < 1 ? `opacity:${a.toFixed(2)};` : ''
          const cls = [role, t.trim().length <= 40 ? 'nw' : ''].filter(Boolean).join(' ')
          return `<span${cls ? ` class="${cls}"` : ''}${role && !op ? '' : ` style="${role ? '' : `color:rgb(${c.map((v) => v | 0).join(',')});`}${op}"`}>${rich(t)}</span>`
        })
        .join('<wbr>')
      const key = line + '|' + note
      if (key === lastF) {
        pendingF = null
        return
      }
      // during fast sweeps the focused cell changes every frame: show at most ~6 formulas a second
      const now = performance.now(),
        apply = () => {
          lastF = key
          lastFAt = performance.now()
          pendingF = null
          fLine.innerHTML = line
          fNote.innerHTML = segs ? rich(note) : ''
        }
      if (announce || now - lastFAt > 160) {
        apply()
        return
      }
      if (!pendingF) setTimeout(() => pendingF?.(), 170)
      pendingF = apply
    },
  }
}

/** A small segmented toggle placed in the player's meta slot. */
export function toggle(parent: HTMLElement, label: string, options: string[], value: number, onChange: (i: number) => void) {
  const el = document.createElement('div')
  el.className = 'toggle'
  el.setAttribute('role', 'group')
  el.setAttribute('aria-label', t(label))
  const buttons = options.map((o, i) => {
    const b = document.createElement('button')
    b.textContent = t(o)
    b.setAttribute('aria-pressed', String(i === value))
    b.addEventListener('click', () => set(i, true))
    el.appendChild(b)
    return b
  })
  function set(i: number, notify: boolean) {
    buttons.forEach((b, k) => b.setAttribute('aria-pressed', String(k === i)))
    if (notify) onChange(i)
  }
  parent.prepend(el)
  return { set: (i: number) => set(i, false) }
}

/** A labelled dropdown placed in the player's meta slot, its options in groups: [group, [[value, text], …]]. */
export function select(
  parent: HTMLElement,
  label: string,
  groups: [string, [string, string][]][],
  value: string,
  onChange: (v: string) => void,
) {
  const el = document.createElement('label')
  el.className = 'pick'
  el.innerHTML = `<span>${esc(t(label))}</span><select>${groups.map(([g, opts]) => `<optgroup label="${esc(g)}">${opts.map(([v, s]) => `<option value="${esc(v)}">${esc(s)}</option>`).join('')}</optgroup>`).join('')}</select>`
  const sel = el.querySelector('select')!
  sel.value = value
  sel.addEventListener('change', () => onChange(sel.value))
  parent.prepend(el)
  return {
    set: (v: string) => {
      sel.value = v
    },
  }
}

/** A ‹ label n › stepper placed in the player's meta slot; wraps around at both ends. */
export function stepper(parent: HTMLElement, label: string, count: number, value: number, onChange: (i: number) => void) {
  const el = document.createElement('div')
  el.className = 'stepper'
  el.setAttribute('role', 'group')
  el.setAttribute('aria-label', t(label))
  el.innerHTML = `<button type="button" aria-label="${esc(t(`Previous ${label}`))}">‹</button><output></output><button type="button" aria-label="${esc(t(`Next ${label}`))}">›</button>`
  const [prev, next] = el.querySelectorAll('button'),
    out = el.querySelector('output')!
  let v = value
  function set(i: number, notify: boolean) {
    v = (i + count) % count
    out.textContent = t(`${label} ${v + 1}`)
    if (notify) onChange(v)
  }
  prev.addEventListener('click', () => set(v - 1, true))
  next.addEventListener('click', () => set(v + 1, true))
  set(value, false)
  parent.prepend(el)
  return { set: (i: number) => set(i, false) }
}
