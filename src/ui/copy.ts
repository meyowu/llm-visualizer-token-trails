import { t } from '../core/i18n'
let toastTimeout: number
function toast(s: string) {
  const el = document.querySelector<HTMLElement>('.toast')!
  el.hidden = false
  el.textContent = s
  clearTimeout(toastTimeout)
  toastTimeout = setTimeout(() => (el.hidden = true), 2300)
}
export async function copyText(s: string) {
  try {
    await navigator.clipboard.writeText(s)
  } catch {
    const el = document.createElement('textarea')
    el.value = s
    el.style.cssText = 'position:fixed;left:0;bottom:0'
    document.body.append(el)
    el.focus()
    el.select()
    let ok = false
    try {
      ok = document.execCommand('copy')
    } catch {}
    el.remove()
    if (!ok) {
      prompt(t('Copy'), s)
      return
    }
  }
  toast(t('Copied'))
}
