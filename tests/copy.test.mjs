import { test } from 'node:test'
import assert from 'node:assert/strict'
import { interfaceText } from '../src/locales/zh/interface.ts'
import { ui } from '../src/locales/zh/ui.ts'
import { pages } from '../src/locales/zh/pages.ts'
import { anatomy } from '../src/locales/zh/anatomy.ts'
import { training } from '../src/locales/zh/training.ts'
import { lineage } from '../src/locales/zh/lineage.ts'
import { serving } from '../src/locales/zh/serving.ts'
import { agents } from '../src/locales/zh/agents.ts'

test('each Chinese translation has one owner and preserves its arguments', () => {
  const owners = new Map()
  for (const [section, messages] of Object.entries({ interfaceText, ui, pages, anatomy, training, lineage, serving, agents })) {
    for (const [key, value] of Object.entries(messages)) {
      assert.ok(!owners.has(key), `${key} occurs in ${section} and ${owners.get(key)}`)
      owners.set(key, section)
      assert.ok(value.trim(), `Missing text in ${section}: ${key}`)
      const count = key.split('{}').length - 1
      const expected = new Set(Array.from({ length: count }, (_, i) => i))
      const used = new Set(Array.from(value.matchAll(/\{(\d+)\}/g), (m) => Number(m[1])))
      assert.deepEqual(used, expected, `${section}: ${key} → ${value}`)
      assert.ok(!value.includes('{}'), `Unnumbered argument in ${section}: ${key}`)
    }
  }
})
