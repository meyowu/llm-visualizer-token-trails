import { F, ctx, rr } from '../../core/draw'
import { raw, t, tf } from '../../core/i18n'
import { C, rgba } from '../../core/theme'
import { clamp, eout } from '../../core/util'
import { mcp as M, type Run } from '../../lib/mcp/data'
import { mountExhibit, words, type Env } from '../kit'
import type { Nav } from '../registry'
import { bars, distRows, runs, whoBar, wrap, type Who } from './common'

/*
 * MCP and Skills: how an agent's tools arrive from separate servers (the Model Context Protocol), what they cost in
 * the context on every call, whether the model still picks the right one as they pile up, and Skills, which keep only
 * a line per skill in the context until one is needed. Qwen3-1.7B's tool calls, probabilities, token counts and
 * answers are real (scripts/mcp-export.ts); the servers and skills are written for the run, and the JSON-RPC
 * messages are the protocol's format.
 */

const PHASES = [
  { id: 'protocol', name: 'One protocol for every tool', short: 'Protocol', dur: 11 },
  { id: 'schema', name: 'From tools/list to the prompt', short: 'Schema', dur: 10 },
  { id: 'cost', name: 'Tokens on every call', short: 'Cost', dur: 10 },
  { id: 'choice', name: 'Picking from more tools', short: 'Choice', dur: 11 },
  { id: 'skills', name: 'Skills load when needed', short: 'Skills', dur: 11 },
  { id: 'follow', name: 'What the skill changed', short: 'Answer', dur: 11 },
]

const S = M.servers, SEL = M.selection, K = M.skills
const nf = (n: number) => Math.round(n).toLocaleString('en-US')
const mean = (rs: Run[]) => rs.reduce((a, r) => a + r.context, 0) / rs.length
const ALL = SEL[SEL.length - 1], toolsAll = ALL.runs[0].tools
/** A server's tools in the prompt: the tokens of their schemas as the template writes them, without its lines about tools that come once. */
const schemaOf = (s: (typeof S)[number]) => s.tools.reduce((a, t) => a + t.tokens, 0)
const schemaAll = S.reduce((a, s) => a + schemaOf(s), 0)
const right = SEL.flatMap((s) => s.runs).filter((r) => r.ok).length, total = SEL.flatMap((s) => s.runs).length
/** The least sure choice of the run. */
const unsure = SEL.flatMap((s, i) => s.runs.map((r, j) => ({ r, i, j }))).sort((a, b) => a.r.p - b.r.p)[0]
/** A probability for the page; a name whose every token rounded to 1 (≥ 0.9995) is “≈100%”, which is all the export can say. */
const pctOf = (p: number) => (p >= 0.9995 ? '≈100%' : p < 0.001 ? '<0.1%' : `${(p * 100).toFixed(1)}%`)
const range = (rs: Run[]) => { const lo = Math.min(...rs.map((r) => r.tools)), hi = Math.max(...rs.map((r) => r.tools)); return lo === hi ? `${lo}` : `${lo}–${hi}` }
/** The house rules of the commit-message skill, checked on an answer. */
const RULES: [string, (t: string) => boolean][] = [
  ['first line 50 characters or fewer', (t) => t.split('\n')[0].trim().length > 0 && t.split('\n')[0].length <= 50],
  ['first line says what changed (more than one word)', (t) => t.split('\n')[0].trim().split(/\s+/).length > 1],
  ['blank line after the first', (t) => t.split('\n')[1] === ''],
  ['a Refs line for the issue at the end', (t) => /Refs: #412\s*$/.test(t)],
]
/** JSON as Qwen's chat template writes a tool schema (Python's json.dumps: a space after every comma and colon). */
const pyJson = (v: unknown): string => Array.isArray(v) ? '[' + v.map(pyJson).join(', ') + ']' : v && typeof v === 'object' ? '{' + Object.entries(v).map(([k2, x]) => JSON.stringify(k2) + ': ' + pyJson(x)).join(', ') + '}' : JSON.stringify(v)

const COMPARE: Record<string, [string, string]> = {
  protocol: ['a tool call in the model’s own format', 'agents/tool-calling?phase=call'],
  schema: ['tool schemas in the system prompt', 'agents/tool-calling?phase=schema'],
  cost: ['prefix caching and the KV cache', 'serving/kv-cache?phase=size'],
  choice: ['the model choosing its next action', 'agents/react?phase=step'],
  skills: ['retrieving text into a prompt', 'agents/rag?phase=prompt'],
  follow: ['in-context learning', 'agents/in-context?phase=shots'],
}

const CAPS: Record<string, [string, string]> = {
  protocol: [`The Model Context Protocol (MCP) gives every tool provider the same plug. A server is a separate program; the host, the app the model runs in, connects to it, asks what tools it has (tools/list) and runs them for the model (tools/call). Here ${S.length} servers offer ${toolsAll} tools.`, `${S.length} servers · ${toolsAll} tools · JSON-RPC`],
  schema: ['The model never speaks MCP. The host turns each listed tool into a schema in the system prompt, in the model’s own format, and turns the model’s tool call back into tools/call.', `1 tool ≈ ${nf(S[1].tools[1].tokens)} tokens of schema`],
  cost: [`Every connected tool sits in the system prompt of every call, used or not. With all ${S.length} servers, ${nf(schemaAll)} tokens of schemas come before the user’s first word; a call reads ${nf(mean(ALL.runs))} tokens on average instead of ${nf(mean(SEL[0].runs))}.`, `${nf(mean(SEL[0].runs))} → ${nf(mean(ALL.runs))} tokens per call, on average`],
  choice: [`${M.model} called the right tool in ${right} of ${total} runs, with only the server it needed and with all ${S.length}. The one doubt: ${unsure.r.called} at ${pctOf(unsure.r.p)}, against ${unsure.r.prefix}${unsure.r.choice[1]?.[0] ?? ''}. With ${toolsAll} tools this holds; a host with hundreds of tools usually loads them on demand instead.`, `${right} / ${total} right`],
  skills: [`A skill is a folder of instructions. Only its name and a line of description sit in the context (${nf(K.listTokens)} tokens for ${K.list.length}); the full text is loaded with a tool call when a task needs it. Left to itself, ${M.model} ${K.free.loaded ? `loaded ${K.free.loaded}` : 'skipped the skill and wrote the message at once'}; required to call load_skill, it picked ${K.loaded} (${pctOf(K.choice.p)}).`, `${K.list.length} skills listed · 1 loaded`],
  follow: [`With the skill loaded, the answer ended with the Refs line the skill asks for, but its first line came out as the skill’s example verbs, “Add” and “Fix”. Loading puts instructions in front of the model; how well they are followed is still the model’s doing.`, 'with the skill · without it'],
}

export function mountMcp(root: HTMLElement, nav: Nav): () => void {
  return mountExhibit(root, nav, {
    frame: {
      legend: ['who'],
      legendPalette: false,
      formulaHint: `${M.model} called the tools and loaded the skill using servers and skills built for this example.`,
      eyebrow: 'Agents · Tools',
      title: 'MCP & Skills',
      subtitle: 'tools from servers, instructions on demand',
      specs: [
        { label: 'model', value: M.model, real: 'thinking off', realLabel: '' },
        { label: 'servers', value: `${S.length} · ${toolsAll} tools` },
        { label: 'right tool', value: `${right} / ${total}` },
      ],
    },
    size: [1040, 480],
    aria: 'MCP and Skills: a host connects to four MCP servers and turns their tools into schemas in the model’s prompt; the schemas cost tokens on every call; the model picks the right tool with one, two or four servers; skills are listed by one line each and loaded with a tool call when a task needs one; the answer with and without the skill.',
    phases: PHASES, learn: 'mcp', tokens: words(['host', 'server', 'tool', 'skill']), compare: COMPARE, compareLabel: 'Related', caps: CAPS,
    still: ['choice', 9],
    hints: {
      choice: 'Hover a cell to see the model’s choices where the names part.',
    },
    scenes,
  })
}

function scenes({ stage, mk, k }: Env) {
  const { title, caption, arrow } = k
  const pad = 36, top = 50, f11 = F.mono(11), rowH = 17
  function box(x: number, y: number, w: number, h: number, name: string, sub: string, a: number, on = false) {
    if (a <= 0) return
    rr(x, y, w, h, 8); ctx.fillStyle = rgba(C.ink, (on ? 0.07 : 0.03) * a); ctx.fill()
    ctx.strokeStyle = rgba(C.ink, (on ? 0.7 : 0.3) * a); ctx.lineWidth = 1; ctx.stroke()
    ctx.font = F.mono(11, 600); ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic'; ctx.fillStyle = rgba(C.ink, a); ctx.fillText(name, x + 10, y + 17)
    if (sub) { ctx.font = F.small; ctx.textAlign = 'right'; ctx.fillStyle = rgba(C.mute, a); ctx.fillText(sub, x + w - 10, y + 17) }
  }
  function block(text: string, who: Who, x: number, y: number, w: number, a: number, maxLines = 99, font = f11, col = C.ink2) {
    const y0 = y
    let n = 0
    for (const para of text.split('\n')) for (const l of para ? wrap(para, w - 16, font) : ['']) {
      if (n++ >= maxLines) break
      if (l) runs([[l, col]], x + 12, y + rowH / 2, a, font)
      y += rowH
    }
    if (y > y0) whoBar(who, x, y0 + 3, y - 3, a)
    return y
  }
  /** Lines of text that may have no spaces (JSON), broken wherever the width runs out. */
  function hardWrap(text: string, w: number, font: string) {
    ctx.font = font
    const out: string[] = []
    let line = ''
    for (const ch of text) {
      if (ctx.measureText(line + ch).width > w && line) {
        // break after a space or punctuation when one is near the end, so words stay whole
        const at = Math.max(line.lastIndexOf(' '), line.lastIndexOf(','), line.lastIndexOf('{'))
        if (at > line.length / 2) { out.push(line.slice(0, at + 1)); line = line.slice(at + 1).replace(/^ /, '') } else { out.push(line); line = '' }
      }
      line += ch
    }
    return line ? [...out, line] : out
  }
  function codeBlock(text: string, who: Who, x: number, y: number, w: number, a: number, maxLines = 99, col = C.ink2) {
    const font = F.mono(10.5), lines = raw(() => hardWrap(text, w - 16, font)).slice(0, maxLines)
    lines.forEach((l, i) => runs([[l, col]], x + 12, y + i * rowH + rowH / 2, a, font))
    if (lines.length) whoBar(who, x, y + 3, y + lines.length * rowH - 3, a)
    return y + lines.length * rowH
  }
  const serverY = (i: number) => top + 14 + i * 96, sx = 760, sw = 244
  let mouse: [number, number] | null = null
  stage.canvas.addEventListener('pointermove', (e) => { mouse = stage.local(e) as [number, number] })
  stage.canvas.addEventListener('pointerleave', () => { mouse = null })

  /* ---------- 1: the protocol ---------- */
  function sceneProtocol(p: number) {
    const hx = pad, hy = top + 80, hw = 220, hh = 170
    box(hx, hy, hw, hh, 'host', 'the app', 1, true)
    runs([[M.model, C.ink]], hx + 14, hy + 52, 1, F.mono(11.5, 600))
    runs([[t('the model'), C.mute]], hx + 14, hy + 70, 1, F.small)
    rr(hx + 12, hy + 104, hw - 24, 48, 6); ctx.strokeStyle = rgba(C.ink, 0.45); ctx.stroke()
    runs([[t('MCP clients, one per server'), C.ink2]], hx + 24, hy + 128, 1, F.mono(11, 600))
    S.forEach((s, i) => {
      const a = eout(clamp((p - 0.04 - i * 0.04) / 0.1)), y = serverY(i)
      box(sx, y, sw, 82, `${s.name} server`, `${s.tools.length} tools`, a, i === 1)
      wrap(s.tools.map((t) => t.name).join(' · '), sw - 24, F.mono(10.5)).slice(0, 3).forEach((l, j) => runs([[l, C.mute]], sx + 12, y + 40 + j * 16, a, F.mono(10.5)))
      arrow([[sx - 24, y + 41], [sx - 6, y + 41]], a * 0.5)
    })
    // the exchange with the git server
    // one line from the client to a bus along the servers
    ctx.strokeStyle = rgba(C.ink, 0.35); ctx.lineWidth = 1; ctx.beginPath()
    ctx.moveTo(hx + hw - 12, hy + 128); ctx.lineTo(sx - 24, hy + 128); ctx.moveTo(sx - 24, serverY(0) + 41); ctx.lineTo(sx - 24, serverY(S.length - 1) + 41); ctx.stroke()
    const msgs: [string, string, number][] = [
      ['→', '{"method": "initialize"}', 0.22],
      ['←', '{"capabilities": {"tools": {}}}', 0.32],
      ['→', '{"method": "tools/list"}', 0.44],
      ['←', `{"tools": [${S[1].tools.slice(0, 2).map((t) => `{"name": "${t.name}", …}`).join(', ')}, …]}`, 0.54],
      ['→', '{"method": "tools/call", "params": {"name": "git_log", …}}', 0.68],
      ['←', '{"content": [{"type": "text", "text": "…"}]}', 0.78],
    ]
    const mx = hx + hw + 26
    title('json-rpc with the git server', mx, top + 32, eout(clamp((p - 0.18) / 0.1)))
    msgs.forEach(([dir, m, at], i) => {
      const a = eout(clamp((p - at) / 0.08))
      runs([[dir + ' ', dir === '→' ? C.ink : C.mute], [m, dir === '→' ? C.ink : C.ink2]], mx, top + 60 + i * 28, a, F.mono(10.5))
    })
    mk.formula = { segs: [['MCP', C.ink], ['  =  ', C.mute], ['JSON-RPC 2.0 over stdio or HTTP: initialize · tools/list · tools/call', C.ink2]], note: 'Servers can also offer resources (data to read) and prompts (templates); tools are the part an agent calls. The messages are the protocol’s, shortened.' }
  }

  /* ---------- 2: listed tool → schema in the prompt ---------- */
  function sceneSchema(p: number) {
    const lt = M.example.listed, x0 = pad, w0 = 400, y0 = top + 36
    title('tools/list · one tool', x0, y0 - 14, 1)
    codeBlock(pyJson(lt), 'tool', x0, y0, w0, 1, 12)
    const a = eout(clamp((p - 0.3) / 0.15)), x1 = 540, w1 = stage.W - pad - x1
    arrow([[x0 + w0 + 18, y0 + 40], [x1 - 18, y0 + 40]], a)
    caption('host', (x0 + w0 + x1) / 2, y0 + 28, a, C.mute, 'center')
    title(`in ${M.model}’s system prompt · ${nf(S[1].tools[1].tokens)} tokens`, x1, y0 - 14, a)
    codeBlock(pyJson(M.example.spec), 'prompt', x1, y0, w1, a, 12)
    // and back
    const b = eout(clamp((p - 0.62) / 0.12)), yb = top + 290
    title('and back', x1, yb - 14, b)
    ;([['model writes', '<tool_call>{"name": "git_log", …}</tool_call>', C.ink], ['host sends', '{"method": "tools/call", "params": {"name": "git_log", …}}', C.ink2], ['model reads', '<tool_response>…</tool_response>', C.ink2]] as const).forEach(([label, code, col], i) => {
      runs([[t(label), C.mute]], x1, yb + 8 + i * 22, b, F.mono(10.5))
      runs([[code, col]], x1 + 96, yb + 8 + i * 22, b, F.mono(10.5))
    })
    mk.formula = { segs: [['inputSchema', C.ink], ['  →  ', C.mute], ['parameters', C.ink], ['   both JSON Schema', C.ink2]], note: 'A tool’s name and description are all the model has to go on, so servers write them for the model, not for people.' }
  }

  /* ---------- 3: what the schemas cost ---------- */
  function sceneCost(p: number) {
    const x0 = pad + 150, y0 = top + 50, bw = stage.W - pad - x0 - 200, max = mean(ALL.runs)
    title('tokens a call reads before the model writes', x0, y0 - 22, 1)
    SEL.forEach((s, i) => {
      const a = eout(clamp((p - 0.05 - i * 0.14) / 0.12)), y = y0 + i * 70, v = mean(s.runs)
      if (a <= 0) return
      ctx.font = F.mono(11.5, 600); ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; ctx.fillStyle = rgba(C.ink, a); ctx.fillText(s.name, x0 - 16, y + 9)
      ctx.fillStyle = rgba(C.ink, 0.75 * a); ctx.fillRect(x0, y, (v / max) * bw * a, 18)
      caption(`${nf(v)} tokens · ${range(s.runs)} tools`, x0 + (v / max) * bw + 10, y + 9, a, C.ink, 'left')
    })
    // one four-server call, part by part, and the schemas per server
    const B = M.budget, rest = mean(ALL.runs) - B.system - B.template - B.schemas, yb = y0 + 250, b = eout(clamp((p - 0.5) / 0.15))
    title('one call with four servers', x0, yb - 18, b)
    const parts: [string, number, number][] = [['system prompt', B.system, 0.5], ['tool lines of the template', B.template, 0.3], ['schemas', B.schemas, 0.75], ['request', rest, 0.5]]
    const sc = ((v0: number) => bw / v0)(mean(ALL.runs))
    let x = x0
    parts.forEach(([name, v, f], i) => {
      ctx.fillStyle = rgba(C.ink, f * b); ctx.fillRect(x, yb, Math.max(1, v * sc - 2), 18)
      if (name === 'schemas') S.forEach((sv, j) => { const w = schemaOf(sv) * sc, xs = x + S.slice(0, j).reduce((q, s2) => q + schemaOf(s2) * sc, 0); caption(`${sv.name} ${nf(schemaOf(sv))}`, xs + 4, yb + 32, b, C.ink2, 'left'); if (j) { ctx.fillStyle = rgba(C.bg, b); ctx.fillRect(xs - 1, yb, 2, 18) } void w })
      else if (i === parts.length - 1) caption(`${t(name)} ${nf(v)}`, x + v * sc + 6, yb + 9, b, C.mute, 'left')
      x += v * sc
    })
    caption(tf('before the schemas: system prompt {} · the template’s lines about tools {}', nf(B.system), nf(B.template)), x0, yb + 54, b, C.mute, 'left')
    mk.formula = { segs: [[`${toolsAll} tools`, C.ink], ['  →  ', C.mute], [`${nf(schemaAll)} tokens`, C.ink], ['  on every call, before the request', C.ink2]], note: 'Prefix caching saves recomputing them, but they still take room in the context window and in the model’s attention.' }
  }

  /* ---------- 4: does the model still pick right ---------- */
  function sceneChoice(p: number) {
    const x0 = pad, y0 = top + 46, lw = 380, cw = (stage.W - pad - x0 - lw) / SEL.length, rh = 46
    SEL.forEach((s, i) => title(`${s.name} · ${range(s.runs)} tools`, x0 + lw + i * cw + 8, y0 - 16, 1))
    let hov: { r: Run; x: number; y: number } | null = null
    M.requests.forEach((q, j) => {
      const y = y0 + j * rh, a = eout(clamp((p - 0.02 - j * 0.05) / 0.1))
      block(q.text, 'prompt', x0, y + 2, lw - 16, a, 2, F.mono(10.5))
      SEL.forEach((s, i) => {
        const r = s.runs[j], x = x0 + lw + i * cw, ca = a * eout(clamp((p - 0.3 - i * 0.12) / 0.1))
        if (ca <= 0) return
        const h = !!mouse && mouse[0] >= x && mouse[0] < x + cw && mouse[1] >= y && mouse[1] < y + rh
        if (h || (!mouse && unsure.r === r && p > 0.7)) hov = { r, x, y }
        rr(x + 4, y, cw - 12, rh - 8, 5); ctx.fillStyle = rgba(C.ink, (h ? 0.1 : 0.04) * ca); ctx.fill()
        runs([[(r.ok ? '✓ ' : '× ') + r.called, r.ok ? C.ink : C.neg]], x + 12, y + 13, ca, F.mono(11, 600))
        runs([[pctOf(r.p), r.p < 0.99 ? C.ink : C.mute]], x + 12, y + 29, ca, F.small)
      })
    })
    if (hov) {
      const { r } = hov as { r: Run; x: number; y: number }
      const alts = r.choice.filter(([, q]) => q >= 0.001).slice(0, 3)
      mk.formula = { segs: [[tf('after {}', `{"name": "${r.prefix}`), C.mute], ['  →  ', C.mute], ...alts.flatMap(([tok, q], i) => [[`${i ? '   ' : ''}${tok} `, i ? C.ink2 : C.ink], [pctOf(q), C.mute]] as [string, typeof C.ink][])], note: tf('{}: the whole name at {}, its tokens’ probabilities multiplied.', r.called, pctOf(r.p)) }
    } else mk.formula = { segs: [['P(name)', C.ink], [' = ', C.mute], ['the product of its tokens’ probabilities, read where the model writes it', C.ink2]], note: 'Greedy decoding with thinking off; the reply was made to start with a tool call.' }
  }

  /* ---------- 5: skills ---------- */
  function sceneSkills(p: number) {
    const x0 = pad, w0 = 470, y0 = top + 36
    box(x0 - 8, y0 - 26, w0 + 16, 214, 'system prompt · skills listed', `${nf(K.listTokens)} tokens`, 1, true)
    let y = y0
    K.list.forEach((s, i) => {
      const a = eout(clamp((p - i * 0.04) / 0.1))
      y = block(`${s.name}: ${s.description}`, 'prompt', x0, y, w0, a, 2, F.mono(10.5), i === 0 && p > 0.5 ? C.ink : C.ink2) + 4
    })
    const a1 = eout(clamp((p - 0.25) / 0.1)), yr = y0 + 210
    block(K.request, 'prompt', x0, yr, w0, a1, 3, F.mono(10.5))
    // the choice and the loaded body
    const a2 = eout(clamp((p - 0.4) / 0.1)), x1 = x0 + w0 + 50, w1 = stage.W - pad - x1
    title('the model calls', x1, y0 - 14, a2)
    runs([['load_skill', C.ink], [`("${K.loaded}")`, C.ink2]], x1, y0 + 6, a2, F.mono(11.5, 600))
    distRows(bars(K.choice.options.slice(0, 3)), x1, y0 + 34, w1, a2, { rowH: 22, labelW: 110, mark: (_, i) => i === 0 })
    const a3 = eout(clamp((p - 0.6) / 0.12))
    box(x1 - 8, y0 + 110, w1 + 16, 220, `${K.loaded} · loaded`, `${nf(K.bodyTokens)} tokens`, a3)
    block(K.body, 'tool', x1, y0 + 136, w1, a3, 11, F.mono(10.5))
    mk.formula = { segs: [['context', C.ink2], [`  ${nf(K.context.listed)}`, C.ink], [' → ', C.mute], [`${nf(K.context.loaded)}`, C.ink], ['  after loading one skill', C.ink2], [`   ·   ${tf('five bodies this long inline: {}', nf(K.allInlineTokens))}`, C.mute]], note: 'The bars are the model’s choice of name with the call to load_skill required. Real skills often carry scripts and reference files too, read only when the instructions point to them.' }
  }

  /* ---------- 6: what the skill changed ---------- */
  function sceneFollow(p: number) {
    const cw = (stage.W - 2 * pad - 40) / 2, y0 = top + 36
    ;([['with the skill loaded', K.withSkill], ['without it', K.without]] as [string, string][]).forEach(([name, text], i) => {
      const x = pad + i * (cw + 40), a = eout(clamp((p - i * 0.12) / 0.12))
      title(name, x, y0 - 14, a)
      const yEnd = block(text, 'model', x, y0, cw, a, 8, F.mono(11), C.ink)
      RULES.forEach(([rule, f], r) => {
        const ra = a * eout(clamp((p - 0.35 - r * 0.06) / 0.08)), ok = f(text)
        runs([[ok ? '✓ ' : '× ', ok ? C.ink : C.mute], [t(rule), ok ? C.ink2 : C.mute]], x + 12, Math.max(yEnd, y0 + 120) + 20 + r * 20, ra, F.mono(10.5))
      })
    })
    mk.formula = { segs: [['skill', C.ink], [' = ', C.mute], ['text the model reads when it needs it', C.ink2]], note: 'The checks are computed on this page and cover the format only. A larger model usually follows such instructions more closely; the mechanism, a tool call that adds text to the context, is the same.' }
  }

  return { protocol: sceneProtocol, schema: sceneSchema, cost: sceneCost, choice: sceneChoice, skills: sceneSkills, follow: sceneFollow }
}
