// Run the real router and controls against local Vite modules. No web analytics or user profile.
import { after, before, test } from 'node:test'
import assert from 'node:assert/strict'
import { createServer } from 'vite'
import { launch } from '../scripts/chrome.mjs'

let server, chrome, base, intercept
before(async () => {
  server = await createServer({
    logLevel: 'silent',
    server: { host: '127.0.0.1', port: 0, hmr: false, watch: null },
    plugins: [{ name: 'test-chunks', configureServer(vite) {
      vite.middlewares.use((req, res, next) => {
        if (intercept?.(req.url, res, next)) return
        next()
      })
    } }],
  })
  await server.listen()
  base = 'http://127.0.0.1:' + server.httpServer.address().port
  chrome = await launch({ block: ['https://*'] })
})
after(async () => { await chrome?.close(); await server?.close() })

async function open(t, path, { motion = false, init = '' } = {}) {
  const page = await chrome.newPage({ media: [{ name: 'prefers-reduced-motion', value: motion ? 'no-preference' : 'reduce' }] })
  t.after(async () => { intercept = undefined; await page.close() })
  await page.send('Page.addScriptToEvaluateOnNewDocument', { source: [
    'if (!sessionStorage.getItem("fixture")) { localStorage.clear(); localStorage.setItem("tt-lang","en"); sessionStorage.setItem("fixture","1") }',
    'sessionStorage.documents = String(Number(sessionStorage.documents ?? 0) + 1)',
    'window.rejections = []; addEventListener("unhandledrejection", e => window.rejections.push(String(e.reason)))',
    init,
  ].join('\n') })
  await page.goto(base + path)
  await waitFor(page, () => !!document.querySelector('.view h1'))
  await frames(page)
  return page
}
async function waitFor(page, ready) {
  for (let i = 0; i < 100; i++) {
    if (await page.evaluate(ready)) return
    await new Promise((resolve) => setTimeout(resolve, 25))
  }
  assert.fail('Timed out waiting for ' + ready + ' ' + page.errors.join('\n'))
}
const frames = (page) => page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve(true)))))
const click = (page, selector) => page.evaluate((s) => document.querySelector(s).click(), selector)
const phase = (page) => page.evaluate(() => window.__ttPlayer.cur().id)

test('old link, language switch and held seek keep the requested step', async (t) => {
  const p = await open(t, '/#/transformer/attention?phase=scale')
  assert.equal(await phase(p), 'scale')
  await click(p, '.lang-btn')
  await waitFor(p, () => location.pathname === '/zh/anatomy/attention/' && document.querySelector('.seg.on'))
  assert.equal(await phase(p), 'scale')
  const state = await p.evaluate(() => {
    const player = window.__ttPlayer
    player.setPlaying(true)
    player.seek(player.cur().end - 0.01)
    player.tick(0.02)
    const held = player.held
    document.querySelector('.seg').click()
    player.setPlaying(true)
    return [held, player.cur().id, player.held]
  })
  assert.deepEqual(state, [true, 'qkv', false])
  assert.deepEqual(p.errors, [])
})

test('Back restores the model, diff and phase, Forward restores the next model', async (t) => {
  const p = await open(t, '/models/gpt2/?b=kimi-k3&phase=kv')
  assert.equal(await phase(p), 'kv')
  await click(p, '.nav a[href="/models/gpt2-xl/"]')
  await frames(p)
  assert.equal(await phase(p), 'diff')
  await p.evaluate(() => history.back())
  await waitFor(p, () => location.pathname === '/models/gpt2/' && document.querySelector('.pick select')?.value === 'kimi-k3')
  await frames(p)
  assert.equal(await phase(p), 'kv')
  assert.equal(await p.evaluate(() => new URLSearchParams(location.search).get('phase')), 'kv')
  await p.evaluate(() => history.forward())
  await waitFor(p, () => location.pathname === '/models/gpt2-xl/' && document.querySelector('.pick select')?.value === '')
  assert.equal(await phase(p), 'diff')
  assert.deepEqual(p.errors, [])
})

for (const destination of ['home', 'start']) test(destination + ' Resume keeps the model and current diff', async (t) => {
  const p = await open(t, '/models/gpt2/?phase=kv')
  await p.evaluate(() => {
    const pick = document.querySelector('.pick select')
    pick.value = 'kimi-k3'
    pick.dispatchEvent(new Event('change'))
  })
  await frames(p)
  await click(p, destination === 'home' ? '.brand' : '.nav a[href="/start/"]')
  await waitFor(p, () => !!document.querySelector('.st-resume'))
  const href = new URL(await p.evaluate(() => document.querySelector('.st-resume').href))
  assert.equal(href.pathname, '/models/gpt2/')
  assert.equal(href.searchParams.get('b'), 'kimi-k3')
  await click(p, '.st-resume')
  await waitFor(p, () => !!document.querySelector('.pick select'))
  assert.equal(await phase(p), 'kv')
  assert.deepEqual(p.errors, [])
})

for (const fail of [true, false]) test('a stale ' + (fail ? 'rejection' : 'success') + ' cannot reload or replace the new view', async (t) => {
  const p = await open(t, '/foundations/')
  await p.evaluate(async () => {
    const { ROUTES } = await import('/src/exhibits/registry.ts')
    const load = ROUTES['anatomy/attention']
    ROUTES['anatomy/attention'] = () => new Promise((resolve, reject) => {
      window.finishOld = (fail) => fail ? reject(new Error('stale')) : resolve(load())
    })
    document.querySelector('.nav a[href="/anatomy/attention/"]').click()
    document.querySelector('.nav a[href="/anatomy/mlp/"]').click()
  })
  await waitFor(p, () => window.__ttPlayer?.phases.some((s) => s.id === 'gelu'))
  await p.evaluate((fail) => window.finishOld(fail), fail)
  await p.idle()
  assert.equal(await p.evaluate(() => sessionStorage.documents), '1')
  assert.equal(await p.evaluate(() => location.pathname), '/anatomy/mlp/')
  assert.ok(await p.evaluate(() => window.__ttPlayer.phases.some((s) => s.id === 'gelu')))
  assert.deepEqual(p.errors, [])
})

test('one Back while a chunk is pending returns to the visible view exactly once', async (t) => {
  const p = await open(t, '/start/')
  await click(p, '.nav a[href="/foundations/"]')
  await waitFor(p, () => !!document.querySelector('.seg.on'))
  await p.evaluate(async () => {
    const { ROUTES } = await import('/src/exhibits/registry.ts')
    const load = ROUTES['anatomy/attention']
    ROUTES['anatomy/attention'] = () => new Promise((resolve) => { window.release = () => resolve(load()) })
    window.pops = 0
    window.addEventListener('popstate', () => window.pops++)
    document.querySelector('.nav a[href="/anatomy/attention/"]').click()
    history.back()
  })
  await waitFor(p, () => window.pops > 0)
  await p.evaluate(() => window.release())
  await p.idle()
  assert.deepEqual(await p.evaluate(() => [window.pops, location.pathname]), [1, '/foundations/'])
  assert.deepEqual(p.errors, [])
})

test('a leaving player does not consume the active player’s first arrow key', async (t) => {
  const p = await open(t, '/foundations/', { motion: true })
  const result = await p.evaluate(() => new Promise((resolve) => {
    const old = window.__ttPlayer
    const obs = new MutationObserver(() => {
      if (window.__ttPlayer === old) return
      obs.disconnect()
      document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true, cancelable: true }))
      resolve([old.cur().id, window.__ttPlayer.cur().id])
    })
    obs.observe(document.querySelector('.main'), { childList: true })
    document.querySelector('.nav a[href="/anatomy/attention/"]').click()
  }))
  assert.deepEqual(result, ['dot', 'scores'])
  assert.deepEqual(p.errors, [])
})

for (const action of ['play', 'seek', 'previous', 'skip']) test('question card closes on ' + action, async (t) => {
  const p = await open(t, '/anatomy/attention/?phase=scale')
  const state = await p.evaluate((action) => {
    const player = window.__ttPlayer
    player.quiz = true
    player.seek(player.cur().end - 0.01)
    player.setPlaying(true)
    player.tick(0.02)
    const card = document.querySelector('.coach')
    const asked = !card.hidden && !player.playing && player.cur().id === 'mask'
    if (action === 'play') document.querySelector('.play').click()
    if (action === 'seek') document.querySelector('.seg').click()
    if (action === 'previous') player.step(-1)
    if (action === 'skip') document.querySelector('.coach-go button').click()
    return [asked, card.hidden, player.cur().id, player.playing]
  }, action)
  assert.deepEqual(state, [true, true, action === 'seek' ? 'qkv' : action === 'previous' ? 'scale' : 'mask', action !== 'seek'])
  assert.deepEqual(p.errors, [])
})

test('an unknown phase cannot make playback time non-finite', async (t) => {
  const p = await open(t, '/foundations/?phase=constructor')
  assert.ok(await p.evaluate(() => Number.isFinite(window.__ttPlayer.t)))
  assert.deepEqual(p.errors, [])
})

test('switching language on Home recovers like the rail after a failed chunk', async (t) => {
  let requests = 0
  intercept = (url, res) => {
    if (!url.includes('/locales/zh/index.ts')) return false
    if (++requests > 1) return false
    res.writeHead(503).end()
    return true
  }
  const p = await open(t, '/')
  await click(p, '.home-lang')
  await waitFor(p, () => window.rejections?.length || (document.documentElement.lang === 'zh-CN' && !!document.querySelector('.home-lang')))
  assert.deepEqual(await p.evaluate(() => window.rejections), [])
  assert.equal(await p.evaluate(() => document.documentElement.lang), 'zh-CN')
  assert.equal(requests, 2)
})

test('two clicks share a language load and keep the latest navigation', async (t) => {
  let requests = 0, release
  intercept = (url, _, next) => {
    if (!url.includes('/locales/zh/index.ts')) return false
    requests++
    release = next
    return true
  }
  const p = await open(t, '/foundations/')
  await click(p, '.lang-btn')
  await click(p, '.lang-btn')
  await click(p, '.nav a[href="/anatomy/attention/"]')
  await waitFor(p, () => window.__ttPlayer?.phases[0].id === 'qkv')
  assert.equal(requests, 1)
  release()
  await waitFor(p, () => location.pathname === '/zh/anatomy/attention/' && document.querySelector('.seg.on'))
  assert.equal(await phase(p), 'av')
  assert.deepEqual(p.errors, [])
})

const captureCanvas = [
  'window.drawn = []; const fill = CanvasRenderingContext2D.prototype.fillText',
  'CanvasRenderingContext2D.prototype.fillText = function (...args) { window.drawn.push(args.slice(0,3)); return fill.apply(this,args) }',
].join('\n')
test('clicking the attention matrix updates the address as well as the head control', async (t) => {
  const p = await open(t, '/anatomy/?head=1.1', { init: captureCanvas })
  const head = await p.evaluate(() => {
    const canvas = document.querySelector('.stage canvas')
    const r = canvas.getBoundingClientRect()
    const [, x, y] = window.drawn.find(([s]) => s === 'click for next head')
    const scale = r.width / canvas.width * devicePixelRatio
    canvas.dispatchEvent(new MouseEvent('click', { clientX: r.left + (x + 22) * scale, clientY: r.top + y * scale }))
    return [document.querySelector('[aria-label="head"] output').textContent, new URLSearchParams(location.search).get('head')]
  })
  assert.deepEqual(head, ['head 2', '1.2'])
  assert.deepEqual(p.errors, [])
})

test('a late tokenizer redraws the paused scaling page after the idle cutoff', async (t) => {
  let release
  intercept = (url, _, next) => {
    if (!url.includes('merges.txt')) return false
    release = next
    return true
  }
  const clock = [
    'const now = performance.now.bind(performance), raf = window.requestAnimationFrame.bind(window)',
    'window.offset = 0; performance.now = () => now() + offset',
    'window.requestAnimationFrame = cb => raf(t => cb(t + offset))',
  ].join('\n')
  const p = await open(t, '/training/scaling/?phase=tokens', { init: captureCanvas + '\n' + clock })
  assert.ok(await p.evaluate(() => drawn.some(([s]) => s.includes('loading the tokenizer'))))
  await p.evaluate(() => { window.offset = 1000 })
  await frames(p)
  await p.evaluate(() => { window.drawn = [] })
  release()
  await p.idle()
  await frames(p)
  assert.ok(await p.evaluate(() => drawn.length > 0 && !drawn.some(([s]) => s.includes('loading the tokenizer'))))
  assert.deepEqual(p.errors, [])
})

for (const path of ['/anatomy/tokenizer/', '/training/tokenizer/?phase=gpt2', '/training/scaling/?phase=tokens']) {
  test('failed merge rules leave an actionable message on ' + path, async (t) => {
    intercept = (url, res) => {
      if (!url.includes('merges.txt')) return false
      res.writeHead(503).end()
      return true
    }
    const p = await open(t, path, { init: captureCanvas })
    await p.idle()
    await frames(p)
    assert.deepEqual(await p.evaluate(() => window.rejections), [])
    assert.ok(await p.evaluate(() => drawn.some(([s]) => /reload/i.test(s))))
    assert.equal(p.errors.length, 1)
    assert.match(p.errors[0], /merges\.txt/)
  })
}

test('resizing a stage does not synchronously resize its observed host again', async (t) => {
  const p = await open(t, '/foundations/', { init: 'window.resizeErrors = []; addEventListener("error", e => { if (e.message.includes("ResizeObserver")) resizeErrors.push(e.message) })' })
  for (const width of [390, 1280]) {
    await p.send('Emulation.setDeviceMetricsOverride', { width, height: 800, deviceScaleFactor: 1, mobile: false })
    await frames(p)
  }
  assert.deepEqual(await p.evaluate(() => resizeErrors), [])
})

test('reduced motion keeps the first step across a language remount', async (t) => {
  const p = await open(t, '/anatomy/attention/?phase=qkv')
  assert.equal(await phase(p), 'qkv')
  await click(p, '.lang-btn')
  await waitFor(p, () => location.pathname === '/zh/anatomy/attention/' && document.querySelector('.seg.on'))
  assert.equal(await phase(p), 'qkv')
  assert.deepEqual(p.errors, [])
})

test('an explicit overview link takes precedence over a saved frame at the same phase', async (t) => {
  const p = await open(t, '/anatomy/?prompt=cat&phase=attn&head=1.1')
  await p.evaluate(() => { location.hash = '/anatomy?prompt=count&pass=2&phase=attn&head=6.6' })
  await waitFor(p, () => !location.hash)
  await frames(p)
  assert.deepEqual(await p.evaluate(() => [
    window.__ttPlayer.cur().id, document.querySelector('[aria-label="head"] output').textContent,
    document.querySelector('[aria-label="pass"] output').textContent, new URLSearchParams(location.search).get('prompt'),
  ]), ['attn', 'head 6', 'pass 2', 'count'])
  assert.deepEqual(p.errors, [])
})

test('invalid progress entries cannot stop the rail rendering', async (t) => {
  const p = await open(t, '/foundations/', { init: 'localStorage.setItem("tt-seen", JSON.stringify({foundations:{of:4}, anatomy:{of:7, steps:["attn"]}}))' })
  assert.ok(await p.evaluate(() => document.querySelector('.nav a[href="/anatomy/"] .part')?.textContent.startsWith('1/7')))
  assert.deepEqual(p.errors, [])
})

test('unknown route names use the start page even if inherited from Object', async (t) => {
  const p = await open(t, '/constructor/')
  assert.equal(await p.evaluate(() => location.pathname), '/start/')
  assert.ok(await p.evaluate(() => !!document.querySelector('.not-found')))
  assert.deepEqual(p.errors, [])
})

test('fallback to English does not reset a recent automatic reload', async (t) => {
  let requests = 0
  intercept = (url, res) => {
    if (!url.includes('/locales/zh/index.ts')) return false
    requests++
    res.writeHead(503).end()
    return true
  }
  const p = await open(t, '/zh/foundations/', { init: [
    'Date.now = () => 200000',
    'if (!sessionStorage.getItem("attempt")) { sessionStorage.setItem("attempt","1"); sessionStorage.setItem("tt-reloaded","140001") }',
  ].join('\n') })
  assert.equal(await p.evaluate(() => document.documentElement.lang), 'en')
  assert.equal(await p.evaluate(() => sessionStorage.getItem('tt-reloaded')), '140001')
  await click(p, '.lang-btn')
  await p.idle()
  // Chrome retries the module on click, but the document must stay in place.
  assert.equal(requests, 2)
  assert.equal(await p.evaluate(() => sessionStorage.documents), '1')
  assert.deepEqual(await p.evaluate(() => window.rejections), [])
})

for (const elapsed of [60000, 60001]) test('allow a fresh document after ' + elapsed + ' ms', async (t) => {
  let requests = 0
  intercept = (url, res) => {
    if (!url.includes('/locales/zh/index.ts') || ++requests > 1) return false
    res.writeHead(503).end()
    return true
  }
  const p = await open(t, '/foundations/', { init: 'Date.now = () => 200000' })
  await p.evaluate((ms) => sessionStorage.setItem('tt-reloaded', String(Date.now() - ms)), elapsed)
  await click(p, '.lang-btn')
  await waitFor(p, () => document.documentElement.lang === 'zh-CN' && !!document.querySelector('.seg.on'))
  assert.deepEqual(await p.evaluate(() => [sessionStorage.documents, location.pathname, new URLSearchParams(location.search).has('_r')]), ['2', '/zh/foundations/', false])
  assert.equal(requests, 2)
  assert.deepEqual(p.errors, [])
})

test('storage restrictions leave a working player', async (t) => {
  const p = await open(t, '/foundations/?phase=softmax', { init: [
    'Storage.prototype.getItem = Storage.prototype.setItem = () => { throw new Error("storage denied") }',
  ].join('\n') })
  assert.equal(await phase(p), 'softmax')
  await click(p, '.transport .skip-fwd')
  assert.equal(await phase(p), 'onehot')
  assert.deepEqual(p.errors, [])
})

test('choosing a sibling model supersedes an unfinished departure from its page', async (t) => {
  const p = await open(t, '/models/gpt2/?phase=kv')
  await p.evaluate(async () => {
    const { ROUTES } = await import('/src/exhibits/registry.ts')
    ROUTES['anatomy/attention'] = () => new Promise(() => {})
    document.querySelector('.nav a[href="/anatomy/attention/"]').click()
    document.querySelector('.nav a[href="/models/gpt2-xl/"]').click()
  })
  await p.idle()
  assert.deepEqual(await p.evaluate(() => [location.pathname, document.querySelector('.view h1').textContent]), ['/models/gpt2-xl/', 'GPT-2 XL'])
  await p.evaluate(() => history.back())
  await waitFor(p, () => location.pathname === '/models/gpt2/' && window.__ttPlayer?.cur().id === 'kv')
  assert.deepEqual(p.errors, [])
})

test('returning to the visible route cancels both superseded loads', async (t) => {
  const p = await open(t, '/foundations/')
  await p.evaluate(async () => {
    const { ROUTES } = await import('/src/exhibits/registry.ts')
    ROUTES['anatomy/attention'] = ROUTES['anatomy/mlp'] = () => new Promise(() => {})
    for (const target of ['/anatomy/attention/', '/anatomy/mlp/', '/foundations/']) {
      document.querySelector('.nav a[href="' + target + '"]').click()
    }
  })
  await p.idle()
  assert.equal(await p.evaluate(() => location.pathname), '/foundations/')
  assert.deepEqual(p.errors, [])
})

test('an unscaled head keeps its formula and settings through a language switch', async (t) => {
  const p = await open(t, '/anatomy/attention/?phase=scale')
  await click(p, '.tune')
  await click(p, '.toggle[aria-label="Attention head"] button:nth-child(2)')
  await click(p, '.toggle[aria-label="Variants"] button:nth-child(2)')
  await waitFor(p, () => document.querySelector('.f-line')?.textContent === 'S′ = S')
  // The old player can still paint one frame after the language changes and before remount.
  await p.evaluate(() => { window.beforeSwitch = document.querySelector('.view') })
  await click(p, '.locale')
  await waitFor(p, () => !window.beforeSwitch.isConnected && document.documentElement.lang === 'zh-CN'
    && document.querySelector('.f-note')?.textContent.includes('关闭缩放'))
  assert.deepEqual(await p.evaluate(() => [
    new URLSearchParams(location.search).get('variant'), new URLSearchParams(location.search).get('head'),
    document.querySelector('.settings').hidden, document.querySelector('.f-line').textContent,
  ]), ['unscaled', '2', false, 'S′ = S'])
  assert.deepEqual(p.errors, [])
})

test('a sampling link restores the prompt and cutoff independently of saved preferences', async (t) => {
  const p = await open(t, '/anatomy/unembed/?phase=sample')
  await click(p, '.toggle[aria-label="Prompt"] button:last-child')
  await click(p, '.toggle[aria-label="Sampling strategy"] button:nth-child(3)')
  const path = await p.evaluate(() => {
    const k = document.querySelector('.temp input:not(#un-temp)')
    k.value = '20'
    k.dispatchEvent(new Event('input'))
    localStorage.clear()
    return location.pathname + location.search
  })
  const fresh = await open(t, path)
  assert.deepEqual(await fresh.evaluate(() => [
    new URLSearchParams(location.search).get('prompt'),
    document.querySelector('.toggle[aria-label="Prompt"] button:last-child').getAttribute('aria-pressed'),
    document.querySelector('.toggle[aria-label="Sampling strategy"] [aria-pressed=true]').textContent,
    document.querySelector('.temp input:not(#un-temp)').value,
  ]), ['count', 'true', 'top-k', '20'])
  assert.deepEqual([...p.errors, ...fresh.errors], [])
})

test('one swap updates the visible pair just once after switching languages', async (t) => {
  const p = await open(t, '/models/gpt2/?b=kimi-k3&phase=kv')
  for (let i = 0; i < 3; i++) {
    await p.evaluate(() => { window.previousPair = document.querySelector('.pairTools') })
    await click(p, '.locale')
    await waitFor(p, () => !window.previousPair.isConnected && document.querySelector('.swapPair'))
    assert.deepEqual(await p.evaluate(() => {
      const observer = new MutationObserver(() => {})
      observer.observe(document.querySelector('.pairTools'), { childList: true })
      const [first, second] = [...document.querySelectorAll('.modelSlot strong')].map(el => el.textContent)
      document.querySelector('.swapPair').click()
      const writes = observer.takeRecords().length
      observer.disconnect()
      return [writes, document.querySelector('.slotA strong').textContent === second,
        document.querySelector('.slotB strong').textContent === first, new URLSearchParams(location.search).get('phase')]
    }), [1, true, true, 'kv'])
  }
  assert.deepEqual(p.errors, [])
})

test('the play button follows the scrubber at the end and back one phase', async (t) => {
  const p = await open(t, '/anatomy/attention/?phase=mask')
  assert.deepEqual(await p.evaluate(() => {
    const slider = document.querySelector('.scrub'), play = document.querySelector('.play')
    slider.value = slider.max
    slider.dispatchEvent(new Event('input'))
    const atEnd = play.title
    document.querySelector('.skip-back').click()
    return [atEnd, play.title, play.getAttribute('aria-label'), window.__ttPlayer.cur().id]
  }), ['Replay', 'Play', 'Play', 'av'])
  assert.deepEqual(p.errors, [])
})

test('topic filters use their own history entries and glossary links open the selected term', async (t) => {
  const p = await open(t, '/explore/')
  await click(p, '.filters a[data-route="explore?g=2"]')
  await waitFor(p, () => !!document.querySelector('.resultsGrid a[href="/training/loss/"]'))
  await click(p, '.filters a[data-route="explore?g=4"]')
  await waitFor(p, () => !!document.querySelector('.resultsGrid a[href="/agents/react/"]'))
  await p.evaluate(() => history.back())
  await waitFor(p, () => !!document.querySelector('.resultsGrid a[href="/training/loss/"]'))
  await click(p, '.find')
  await p.evaluate(() => {
    const input = document.querySelector('#q')
    input.value = 'Causal mask'
    input.dispatchEvent(new Event('input'))
    input.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter' }))
  })
  await waitFor(p, () => !!document.querySelector('.glossDemo img')?.naturalWidth)
  assert.deepEqual(await p.evaluate(() => [
    document.querySelector('.definition h2').textContent.trim(), document.querySelector('.glossDemo').pathname,
    document.querySelector('#search').open,
  ]), ['Causal mask', '/anatomy/attention/', false])
  assert.deepEqual(p.errors, [])
})

test('glossary lookup ranks a complete term ahead of a longer term that contains it', async (t) => {
  const p = await open(t, '/glossary/')
  for (const term of ['Online softmax', 'Softmax', 'Token']) {
    const shown = await p.evaluate((name) => {
      const input = document.querySelector('.glosshead input')
      input.value = name
      input.dispatchEvent(new Event('input'))
      return [new URLSearchParams(location.search).get('term'), document.querySelector('.definition h2').textContent.trim(),
        document.querySelector('.termlist button').textContent.trim()]
    }, term)
    assert.deepEqual(shown, [term, term, term])
  }
  assert.deepEqual(p.errors, [])
})

test('the bilingual glossary has matching entries and specific terms take precedence', async (t) => {
  const p = await open(t, '/glossary/')
  const inspect = () => p.evaluate(async () => {
    const { TERMS, withTerms } = await import('/src/core/glossary.ts')
    const { terms } = await import('/src/locales/zh/terms.ts')
    const { lang } = await import('/src/core/i18n.ts')
    const marked = document.createElement('div')
    const phrase = lang === 'en' ? 'online softmax' : terms['Online softmax'][0]
    marked.innerHTML = withTerms(`<b>${phrase}</b> and softmax. A linear layer. Adam and AdamW.`)
    const matches = [...marked.querySelectorAll('abbr')].map((el) => [el.textContent, el.title])
    const names = TERMS.map((entry) => entry.term)
    const definition = (name) => lang === 'en' ? TERMS.find((entry) => entry.term === name).def : terms[name][1]
    return {
      aligned: JSON.stringify(names.sort()) === JSON.stringify(Object.keys(terms).sort()),
      missing: Object.entries(terms).filter(([, [name, def]]) => !name || !/\p{Script=Han}/u.test(def)).map(([k]) => k),
      matches, expected: [[phrase, definition('Online softmax')], ['softmax', definition('Softmax')], ['Adam', definition('Adam')]],
    }
  })
  for (const locale of ['en', 'zh-CN']) {
    if (locale === 'zh-CN') {
      await click(p, '.lang-btn')
      await waitFor(p, () => document.documentElement.lang === 'zh-CN' && !!document.querySelector('.glosshead input'))
    }
    const result = await inspect()
    assert.ok(result.aligned)
    assert.deepEqual(result.missing, [])
    assert.deepEqual(result.matches, result.expected)
  }
  assert.deepEqual(p.errors, [])
})

test('questions, choices, explanations and recaps have Chinese entries', async (t) => {
  const p = await open(t, '/zh/')
  const missing = await p.evaluate(async () => {
    const { norm } = await import('/src/core/i18n.ts')
    const { ZH } = await import('/src/locales/zh/index.ts')
    const { learnTexts } = await import('/src/exhibits/learn.ts')
    const keys = new Set(Object.keys(ZH).map((key) => key.toLowerCase()))
    return Object.entries(learnTexts()).flatMap(([page, texts]) =>
      texts.filter((s) => /[a-z]/i.test(s) && !keys.has(norm(s.trim()).key.toLowerCase())).map((s) => [page, s]))
  })
  assert.deepEqual(missing, [])
  assert.deepEqual(p.errors, [])
})

test('the Chinese tokenizer preserves input and explains repeated IDs for arbitrary text', async (t) => {
  const p = await open(t, '/zh/anatomy/tokenizer/?phase=decode', { init: `
    const fill = CanvasRenderingContext2D.prototype.fillText
    window.labels = []
    CanvasRenderingContext2D.prototype.fillText = function (text, ...args) {
      if (text === 'Training' || text === '训练') window.labels.push(text)
      return fill.call(this, text, ...args)
    }
  ` })
  await waitFor(p, () => document.documentElement.lang === 'zh-CN' && !!document.querySelector('.f-note')?.textContent)
  const show = (id, text) => p.evaluate(([id, text]) => {
    const input = document.querySelector('.textin input')
    const player = window.__ttPlayer
    player.setPlaying(false)
    window.labels.length = 0
    input.value = text
    input.dispatchEvent(new Event('input', { bubbles: true }))
    const step = player.phases.find((s) => s.id === id)
    player.seek(step.start + 0.93 * step.dur)
  }, [id, text])
  for (const phase of ['split', 'decode']) {
    await show(phase, 'Training')
    await waitFor(p, () => window.labels.length > 0)
    assert.deepEqual(await p.evaluate(() => [...new Set(window.labels)]), ['Training'])
  }
  await show('ids', 'the cat the cat the cat')
  await waitFor(p, () => document.querySelector('.f-note').textContent.includes('3797'))
  const note = await p.evaluate(() => document.querySelector('.f-note').textContent)
  assert.match(note, /Ġcat/)
  assert.match(note, /位置/)
  assert.doesNotMatch(note, /twice|两次|\{\d*\}/)
  assert.deepEqual(p.errors, [])
})

test('dynamic captions switch languages in both directions without reloading a module', async (t) => {
  const p = await open(t, '/training/tokenizer/?phase=count')
  const read = () => p.evaluate(() => ({
    caption: document.querySelector('.view .cap-text').textContent,
    step: document.querySelectorAll('.view details.steps li > p')[1].textContent,
    phase: window.__ttPlayer.cur().id,
  }))
  const initial = await read()
  assert.equal(initial.phase, 'count')
  assert.match(initial.caption, /\d+/)
  assert.equal(initial.step, initial.caption)
  for (const locale of ['zh-CN', 'en']) {
    await p.evaluate(() => { window.previousView = document.querySelector('.view') })
    await click(p, '.lang-btn')
    await waitFor(p, () => !window.previousView.isConnected && !!document.querySelector('.view .cap-text')?.textContent)
    const current = await read()
    assert.equal(current.phase, 'count')
    assert.equal(current.caption, current.step)
    assert.equal(/\p{Script=Han}/u.test(current.caption), locale === 'zh-CN')
    assert.doesNotMatch(current.caption, /\{\d*\}|undefined/)
    assert.deepEqual(current.caption.match(/\d+/g), initial.caption.match(/\d+/g))
    if (locale === 'en') assert.deepEqual(current, initial)
  }
  assert.deepEqual(p.errors, [])
})
