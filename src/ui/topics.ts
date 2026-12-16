import { t, termText } from '../core/i18n'
import { CATEGORIES, exhibitsOf, pageName } from '../exhibits/registry'
import { escHTML } from './icons'
import { href } from './links'

export const groups = [
  ['Inside the model', '#275ecd', '#e4eefc', 'Tokenizer · Attention · MLP'],
  ['Architectures', '#7852bd', '#f1eafb', 'Llama · Mixtral · Mamba'],
  ['Training', '#bf6329', '#faebdc', 'Loss · Backprop · LoRA'],
  ['Serving', '#087565', '#dbf2e9', 'KV Cache · PagedAttention'],
  ['Agents', '#ae486c', '#fae7ef', 'ReAct · RAG · MCP'],
]
export const groupOf = (route: string) => CATEGORIES.findIndex((c) => exhibitsOf(c).some((e) => e.route === route))
export const groupName = (i: number) => t(groups[i]?.[0] ?? 'Overview')
/** Spell out technical abbreviations in translated page titles without widening the canvas labels. */
export function title(route: string) {
  const name = pageName(route) ?? 'Token Trails'
  if (name === 'MLP' || name === 'SFT' || name === 'LoRA') {
    const full = termText(name, '', []).term
    if (full !== name) return full + '（' + name + '）'
  }
  return t(name)
}

export function tile(i: number) {
  const [, , paper, detail] = groups[i]
  return `<a class="topic" data-route="explore?g=${i}" href="${href('explore?g=' + i)}"><div class="pic" style="background:${paper}"><canvas width="600" height="282" data-icon="${i}" aria-hidden="true"></canvas></div><div class="topicName"><strong>${escHTML(groupName(i))}</strong><small>${escHTML(t(detail))}</small></div></a>`
}

export function tiles(root: HTMLElement) {
  for (const el of root.querySelectorAll<HTMLCanvasElement>('canvas[data-icon]')) {
    const g = el.getContext('2d')!
    g.setTransform(3, 0, 0, 3, 0, 0)
    motif(g, Number(el.dataset.icon), 100, 47)
  }
}

function motif(g: CanvasRenderingContext2D, i: number, cx: number, cy: number, factor = 1) {
  const white = '#fff'
  function rc(x: number, y: number, w: number, h: number, r: number, c: string) {
    g.beginPath()
    g.roundRect(x, y, w, h, r)
    g.fillStyle = c
    g.fill()
  }
  function dot(x: number, y: number, r: number, c: string, b?: string, w = 1) {
    g.beginPath()
    g.arc(x, y, r, 0, Math.PI * 2)
    g.fillStyle = c
    g.fill()
    if (b) {
      g.strokeStyle = b
      g.lineWidth = w
      g.stroke()
    }
  }
  function ln(x: number, y: number, x2: number, y2: number, c: string, w = 1) {
    g.beginPath()
    g.moveTo(x, y)
    g.lineTo(x2, y2)
    g.strokeStyle = c
    g.lineWidth = w
    g.stroke()
  }

  let co = groups[i][1]
  g.save()
  g.translate(cx, cy)
  g.scale(factor, factor)
  g.lineCap = 'round'
  function curve(a: [number, number], b: [number, number], c: [number, number], d: [number, number]) {
    g.beginPath()
    g.moveTo(...a)
    g.bezierCurveTo(...b, ...c, ...d)
    g.strokeStyle = co
    g.lineWidth = 1.7
    g.stroke()
  }
  if (i === 0) {
    for (let j = 0; j < 4; j++) {
      const a = 18 * j - 27
      g.globalAlpha = 0.78
      curve([-79, a], [-17, a], [-15, -a], [72, -a])
      g.globalAlpha = 0.38
      curve([-79, a], [-31, a], [33, a], [72, a])
      g.globalAlpha = 1
      rc(-85, a - 4.5, 10, 9, 2.5, co)
      rc(75, a - 4.5, 10, 9, 2.5, co)
    }
    for (let j = 0; j < 5; j++) {
      let x = -35 + 17 * j
      const p = new Path2D('M' + x + ' -31l9 -6v68l-9 6Z')
      g.fillStyle = co + '29'
      g.fill(p)
      g.strokeStyle = co
      g.lineWidth = 1.25
      g.stroke(p)
    }
  }
  if (i === 1) {
    for (let p = 0; p < 4; p++) {
      let y = 17 - p * 12
      g.beginPath()
      g.moveTo(0, y - 19)
      g.lineTo(-61, y)
      g.lineTo(0, y + 22)
      g.lineTo(61, y)
      g.closePath()
      g.fillStyle = ['#9975cf', '#b79be4', '#d4bff4', '#ece0ff'][p]
      g.fill()
      g.strokeStyle = co
      g.lineWidth = 1.4
      g.stroke()
    }
    for (let j = 0; j < 4; j++) for (let k = 0; k < 4; k++) dot((j - k) * 13, -31 + (j + k) * 4.3, 2.1, co)
  }
  if (i === 2) {
    for (let j = -2; j <= 2; j++) {
      g.globalAlpha = 0.26
      ln(-76, j * 14, 76, j * 14, co)
    }
    for (let k = -4; k <= 4; k++) {
      g.globalAlpha = 0.17
      ln(k * 18.8, -28, k * 18.8, 31, co)
    }
    for (let r = 0; r < 2; r++) {
      g.globalAlpha = r ? 1 : 0.45
      g.beginPath()
      for (let j = 0; j < 155; j++) {
        let t = j / 154,
          y = 30 - 61 * Math.exp(-t * (r ? 4.8 : 2.0)) + (r ? 1 : -1) * Math.sin(0.34 * j) * 8 * Math.exp(-3 * t)
        if (j) g.lineTo(-77 + j, y)
        else g.moveTo(-77 + j, y)
        if ([0, 27, 59, 97, 154].includes(j) && r) {
          g.save()
          g.fillStyle = co
          g.fillRect(-80 + j, y - 3, 6, 6)
          g.restore()
        }
      }
      g.lineWidth = 2.4
      g.strokeStyle = co
      g.stroke()
    }
  }
  if (i === 3) {
    for (let j = 0; j < 4; j++)
      for (let t = 0; t < 13; t++) {
        g.globalAlpha = [1, 0.4, 0.8, 0.2][(j + Math.floor((t + j) / [5, 3, 8, 5][j])) % 4]
        rc(t * 12 - 76, j * 17 - 31, 9, 12, 2, co)
      }
    g.globalAlpha = 1
    ln(15, -37, 15, 37, co, 1.7)
  }
  if (i === 4) {
    let pp: [number, number][] = [
      [-70, 1],
      [-25, -26],
      [37, -26],
      [73, 1],
      [23, 25],
      [-34, 25],
      [0, -2],
    ]
    for (let [a, b] of [
      [0, 1],
      [1, 2],
      [1, 6],
      [2, 3],
      [2, 6],
      [3, 4],
      [3, 6],
      [4, 6],
      [4, 5],
      [0, 5],
      [0, 6],
      [5, 6],
    ]) {
      ln(...pp[a], ...pp[b], co + 'a1', 1.6)
    }
    pp.forEach(([x, y], j) => {
      dot(x, y, j === 6 ? 11 : 7, j === 6 ? co : '#fcf1f6', co, 2)
      if (j === 6 || j % 2) dot(x, y, 3, j === 6 ? white : co)
    })
  }
  g.restore()
}

export function compactLabel(route: string, value?: string) {
  const special: Record<string, string> = {
    foundations: t('Small matrices'),
    anatomy: 'GPT-2 small',
    'anatomy/tokenizer': 'GPT-2 · BPE',
    'anatomy/embedding': t('Toy model'),
    'anatomy/layernorm': t('Toy model'),
    'anatomy/mlp': t('Toy model'),
    'anatomy/unembed': 'GPT-2 small',
    'lineage/transformer-2017': 'Transformer · 2017',
    'lineage/hybrid': t('Four models'),
    'training/loss': 'GPT-2 small',
    'training/optimizer': t('Optimization'),
    'training/tokenizer': 'BPE',
    'training/scaling': 'GPT-2',
    'training/lora': 'GPT-2 small',
    'serving/flashattention': 'FlashAttention',
    'serving/pagedattention': 'vLLM',
    'serving/continuous-batching': t('4 slots · 12 requests'),
    'agents/rag': 'all-MiniLM-L6-v2',
  }
  return route === 'anatomy/attention' ? t('Toy model') : special[route] || t(value || '') || title(route)
}
export function phaseTitle(route: string, p: { id: string; name: string }) {
  let id = p.id
  if (route === 'training/lora' && id === 'idea') return t('Low-rank update · A × B')
  if (route === 'anatomy/attention')
    return (
      (
        {
          qkv: t('Project Q, K and V'),
          scores: t('Attention scores'),
          scale: t('Scaling'),
          mask: t('Causal mask'),
          softmax: t('Softmax'),
          av: t('Weighted sum'),
          out: t('Output projection'),
        } as Record<string, string>
      )[id] ?? t(p.name)
    )
  if (route === 'lineage/compare')
    return (
      (
        {
          diff: t('Architecture'),
          layers: t('Layer layout'),
          heads: t('Heads and cache'),
          mlp: t('MLP and experts'),
          params: t('Parameter distribution'),
          kv: t('KV cache and context'),
        } as Record<string, string>
      )[id] ?? t(p.name)
    )
  return t(p.name)
}
