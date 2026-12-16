import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { done, feed, START } from '../src/lib/json/schema.ts'
import { Gpt2Bpe } from '../src/lib/gpt2/bpe.ts'

test('schema counts a supplementary character once, including across tokens', () => {
  const name = '🪶'.repeat(20) + 'A'.repeat(20)
  const finish = (prefix) => done(feed(prefix, '","layers":0,"attention":"GQA"}'))
  const partial = feed(START, '{"name":"' + name.slice(0, 40))
  assert.ok(finish(feed(partial, name.slice(40))))
  assert.ok(!finish(feed(partial, name.slice(40) + 'B')))
})

test('schema boundaries and the two stored constrained runs', () => {
  const accepts = (s) => done(feed(START, s))
  const valid = '{"name":"A","layers":999999,"attention":"MLA"}'
  assert.ok(accepts(valid))
  for (const s of ['1000000', '01', '-1', '']) assert.ok(!accepts(valid.replace('999999', s)))
  for (const n of [0, 39, 40, 41]) assert.equal(accepts(valid.replace('"A"', '"' + 'a'.repeat(n) + '"')), n > 0 && n <= 40)
  assert.ok(!accepts(valid.replace('MLA', 'ABC')))
  assert.ok(!accepts(valid + ' '))
  const data = JSON.parse(readFileSync(new URL('../src/data/json.json', import.meta.url)))
  for (const { masked } of [data.gpt2, data.qwen]) {
    let state = START
    for (const { text } of masked.steps) {
      if (text !== '<end>') state = feed(state, text)
      assert.ok(state)
    }
    assert.ok(done(state))
  }
})

test('BPE round trip and repeated merges', () => {
  const bpe = new Gpt2Bpe(readFileSync(new URL('../src/lib/gpt2/merges.txt', import.meta.url), 'utf8'))
  assert.equal(bpe.merges.length, 50000)
  for (const text of ['', '    ababab', 'Token Trails!\n', '茶🪶']) assert.equal(bpe.decode(bpe.encode(text)), text)
  assert.deepEqual(bpe.encode(' the'), [262])
})

// The exporter caches under HOME. Use a fixture and replace fetch before invoking it.
test('metadata cache recovers after a malformed response or interrupted write', async (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'tt-models-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const home = process.env.HOME
  process.env.HOME = dir
  let repoJson
  try { ({ repoJson } = await import('../scripts/models-lib.ts')) }
  finally { process.env.HOME = home }
  let calls = 0
  const fetch = t.mock.method(globalThis, 'fetch', async () => new Response(++calls === 1 ? '{' : '{"layers":12}'))
  const read = () => repoJson('fixture/model', 'config.json')
  await assert.rejects(read(), SyntaxError)
  assert.deepEqual(await read(), { layers: 12 })
  assert.deepEqual(await read(), { layers: 12 })
  assert.equal(calls, 2)
  writeFileSync(join(dir, '.cache/token-trails/models/fixture__model/config.json'), '{')
  assert.deepEqual(await read(), { layers: 12 })
  assert.equal(calls, 3)
  fetch.mock.mockImplementation(async () => new Response(null, { status: 404 }))
  const missing = () => repoJson('fixture/model', 'index.json')
  assert.equal(await missing(), null)
  assert.equal(await missing(), null)
  assert.equal(fetch.mock.callCount(), 4)

  const delays = []
  t.mock.method(globalThis, 'setTimeout', (resume, ms) => { delays.push(ms); resume() })
  fetch.mock.mockImplementation(async () => new Response(null, { status: 429 }))
  await assert.rejects(repoJson('fixture/busy', 'config.json'), /429/)
  assert.equal(fetch.mock.callCount(), 9)
  assert.deepEqual(delays, [1000, 2000, 4000, 8000])
})
