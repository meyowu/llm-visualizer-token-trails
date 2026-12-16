import { rich } from '../core/frame'
import { TERMS } from '../core/glossary'
import { lang, t, tf, termText } from '../core/i18n'
import { getParams, setParams } from '../core/link'
import { ico, escHTML } from '../ui/icons'
import { href } from '../ui/links'
import { groupOf, title } from '../ui/topics'

const images = import.meta.glob<string>('../assets/glossary/*.webp', { eager: true, query: '?url', import: 'default' })
const topics: Record<string, string[]> = {
  foundations: ['GEMM', 'Softmax', 'x · W and W x'],
  anatomy: ['Decoder-only', 'Logit lens'],
  'anatomy/tokenizer': ['Token', 'BPE', 'Vocabulary'],
  'anatomy/embedding': ['Embedding'],
  'anatomy/layernorm': ['LayerNorm', 'BatchNorm', 'Residual stream', 'Post-LN and pre-LN'],
  'anatomy/attention': ['Attention', 'Attention head', 'Causal mask', 'Query, key, value', 'Attention sink', 'QK-Norm'],
  'anatomy/mlp': ['MLP', 'GELU'],
  'anatomy/unembed': ['Logits', 'Temperature', 'Greedy decoding', 'Top-k and top-p'],
  'lineage/transformer-2017': ['RNN', 'Cross-attention', 'Encoder and decoder'],
  'lineage/llama': ['RoPE', 'RMSNorm', 'GQA', 'SwiGLU'],
  'lineage/mixtral': ['Mixture of experts (MoE)', 'Active parameters', 'Router'],
  'lineage/deepseek': ['Multi-head latent attention (MLA)'],
  'lineage/bert': ['WordPiece', 'Masked language modelling', 'Encoder-only'],
  'lineage/t5': ['Relative position bias', 'Sentinel token', 'Span corruption', 'Text to text'],
  'lineage/vit': ['Vision Transformer (ViT)', 'Patch embedding'],
  'lineage/clip': ['Cosine similarity', 'Contrastive learning'],
  'lineage/dit': ['Diffusion model', 'adaLN-Zero', 'Classifier-free guidance'],
  'lineage/text-diffusion': ['Masked diffusion'],
  'lineage/mamba': ['Selective scan', 'State-space model (SSM)'],
  'lineage/hybrid': ['Linear attention', 'Compressed attention', 'Hybrid attention', 'Sliding window attention'],
  'training/loss': ['Teacher forcing', 'Training', 'Perplexity'],
  'training/backprop': ['Chain rule', 'Backpropagation', 'Finite difference', 'Gradient'],
  'training/optimizer': ['Adam', 'Weight decay', 'Learning rate', 'Momentum'],
  'training/scaling': ['Compute-optimal', 'FLOPs', 'Scaling law'],
  'training/sft': ['Instruction tuning', 'SFT', 'Fine-tuning'],
  'training/dpo': ['RLHF', 'DPO', 'Reward model', 'GRPO'],
  'training/lora': ['LoRA'],
  'training/distill': ['Distillation', 'KL divergence'],
  'serving/kv-cache': ['KV cache', 'Prefill and decode', 'Compute-bound and memory-bound'],
  'serving/flashattention': ['Online softmax', 'FlashAttention', 'SRAM and HBM'],
  'serving/pagedattention': ['PagedAttention', 'Copy-on-write'],
  'serving/prefix-caching': ['Prefix caching'],
  'serving/continuous-batching': ['Continuous batching', 'Chunked prefill'],
  'serving/speculative-decoding': ['Multi-token prediction', 'Speculative decoding'],
  'serving/structured-output': ['Constrained decoding', 'JSON Schema'],
  'serving/quantization': ['Quantization'],
  'agents/in-context': ['Few-shot prompting', 'Zero-shot', 'Induction head', 'In-context learning', 'Base model'],
  'agents/reasoning': ['Budget forcing', 'Chain of thought', 'Test-time compute', 'Self-consistency', 'Reasoning model'],
  'agents/react': ['ReAct', 'Agent', 'Stop string'],
  'agents/tool-calling': ['Tool call', 'Chat template'],
  'agents/mcp': ['MCP', 'Skill'],
  'agents/rag': ['Embedding model', 'RAG'],
  'agents/multi-agent': ['Orchestrator', 'Handoff'],
  'agents/context': ['Compaction', 'Context engineering'],
  'agents/harness': ['Harness'],
}
const termTarget = (s: string) => Object.keys(topics).find((route) => topics[route].includes(s)) ?? 'anatomy'
export function mountGlossary(root: HTMLElement) {
  const $ = (s: string) => root.querySelector<HTMLElement>(s)!
  const $$ = (s: string) => root.querySelectorAll<HTMLButtonElement>(s)
  const slug = (s: string) => s.toLowerCase().replace(/[^a-z0-9]+/g, '-')
  const all = TERMS.map((e) => ({ ...termText(e.term, e.def, e.match), en: e.term })).sort((a, b) => a.en.localeCompare(b.en, 'en'))
  const linked = getParams().get('term')
  let selected =
      all.find((t) => t.en === linked) ||
      all.find((t) => !linked && location.hash === '#' + slug(t.en)) ||
      all.find((t) => t.en === 'Attention')!,
    letter = selected.en[0].toUpperCase()
  root.innerHTML = `<div class="pageHeading glosshead"><div><h1>${t('Glossary')}</h1><span class="count">${tf('{} terms', all.length)}</span></div><label>${ico('lens')}<input type="search" placeholder="${t('Look up a term')}" aria-label="${t('Search terms')}"></label></div>
 <div class="letters">${Array.from('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
   .map((c) => '<button ' + (all.some((r) => r.en[0].toUpperCase() === c) ? '' : 'disabled') + '>' + c + '</button>')
   .join('')}</div>
 <div class="terms"><div class="termlist"></div><div class="definition"></div></div>`
  const input = root.querySelector('input')!
  function matching(query: string) {
    const score = (e: (typeof all)[number]) => {
      const names = [e.en.toLowerCase(), e.term.toLowerCase()]
      if (names.includes(query)) return 3
      if (names.some((name) => name.startsWith(query))) return 2
      return [...names, ...e.match].some((name) => name.toLowerCase().includes(query)) ? 1 : 0
    }
    return all
      .map((term) => ({ term, rank: score(term) }))
      .filter((hit) => hit.rank)
      .sort((a, b) => b.rank - a.rank)
      .map((hit) => hit.term)
  }
  const choose = (e: (typeof all)[number]) => {
    saveQuery()
    selected = e
    letter = e.en[0].toUpperCase()
    setParams({ term: e.en }, 'glossary')
    redraw()
  }
  function redraw() {
    const query = input.value.trim().toLowerCase()
    const rows = query ? matching(query) : all.filter((x) => x.en[0].toUpperCase() === letter)
    if (query && rows.length && !rows.includes(selected)) selected = rows[0]
    $$('.letters button').forEach((el) => el.classList.toggle('picked', !query && el.textContent === letter))
    $('.termlist').innerHTML =
      rows
        .map(
          (e) =>
            `<button class="${e === selected ? 'selected' : ''}">${escHTML(e.term)} ${e.term !== e.en ? '<small>' + escHTML(e.en) + '</small>' : ''}</button>`,
        )
        .join('') || '<p>' + t('No matches') + '</p>'
    $$('.termlist button').forEach((el, i) => (el.onclick = () => choose(rows[i])))
    if (!rows.length) {
      $('.definition').replaceChildren()
      return
    }
    const r = selected,
      n = termTarget(r.en),
      j = groupOf(n)
    const near = all
      .filter((v) => v !== r && termTarget(v.en) === n)
      .concat(all.filter((v) => v !== r && termTarget(v.en) !== n && groupOf(termTarget(v.en)) === j))
      .slice(0, 4)
    $('.definition').innerHTML =
      `<h2>${escHTML(r.term)} ${r.term !== r.en ? '<em>' + escHTML(r.en) + '</em>' : ''}</h2><p>${escHTML(r.def)}</p>
   <a class="glossDemo" href="${href(n)}" data-route="${n}"><img alt="${escHTML(title(n))}" src="${images['../assets/glossary/' + lang + '-' + n.replace('/', '-') + '.webp']}"><strong>${ico('play', 16)}${escHTML(title(n))}</strong></a>
   <div class="termsRelated"><span>${t('Related terms')}</span>${near.map((v) => '<button>' + escHTML(v.term) + '</button>').join('')}</div>`
    $$('.termsRelated button').forEach(
      (el, i) =>
        (el.onclick = () => {
          input.value = ''
          choose(near[i])
        }),
    )
  }
  $$('.letters button').forEach(
    (el) =>
      (el.onclick = () => {
        input.value = ''
        choose(all.find((r) => r.en[0].toUpperCase() === el.textContent)!)
      }),
  )
  input.oninput = () => {
    const query = input.value.trim().toLowerCase()
    const m = query && matching(query)[0]
    if (m) choose(m)
    else {
      saveQuery()
      redraw()
    }
  }

  // Search text is local to a history entry. Shared URLs use the selected English term.
  input.value = typeof history.state?.termQuery === 'string' ? history.state.termQuery : ''
  function saveQuery() {
    try {
      history.replaceState({ ...history.state, termQuery: input.value }, '')
    } catch {
      /* embedded */
    }
  }
  redraw()
  const index = document.createElement('details')
  index.className = 'glossary directory'
  index.innerHTML = `<summary>${t('All terms')}</summary><div class="start-body"><dl>${all.map(({ en, term, def }) => `<div id="${slug(en)}"><dt>${rich(term)}${term !== en ? ` <small lang="en">${rich(en)}</small>` : ''}</dt><dd>${rich(def)}</dd></div>`).join('')}</dl></div>`
  root.append(index)
  return () => {}
}
