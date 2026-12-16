
/** Navigate to a route; `origin` (client coords) is where the zoom transition starts. */
export type Nav = (route: string, origin?: { x: number; y: number }) => void
export type Mount = (root: HTMLElement, nav: Nav) => () => void

export interface Exhibit {
  name: string
  tag: string
  /** Present when the exhibit is live. Routes nest by '/': a deeper route opens with a zoom-in. */
  route?: string
  /** Loads the page's code (each page is its own chunk, fetched when first opened) and returns its mount. */
  load?: () => Promise<Mount>
  /** Steps or parts of this exhibit, shown indented under it. */
  children?: Exhibit[]
  /** Links listed under this exhibit once it is opened: a page (`viewRoute`, else this one) opened with a query. They are links, not pages. */
  views?: View[]
  viewRoute?: string
  /** A page with no rail entry of its own: it is reached through other entries' views. */
  hidden?: boolean
}
/** A rail link that opens a page in a given state. */
export interface View { name: string; query: string; tag?: string }
/** A small sub-heading inside a category. */
export interface Heading { heading: string }
/** A name with no page of its own that opens a list of views (a family of models). */
export interface Group { group: string; tag: string; viewRoute: string; views: View[] }
export type Entry = Exhibit | Heading | Group
export const isHeading = (e: Entry): e is Heading => 'heading' in e
export const isGroup = (e: Entry): e is Group => 'group' in e

/** The page that draws one model of src/data/models.json (?a=id), alone or diffed with another (&b=id). */
const MODEL = 'lineage/compare'
/** The model that page opens with when the address names none. */
export const DEFAULT_MODEL = 'deepseek-v4-flash'
/** A family's models as rail links, newest first. The ids are those of src/data/models.json (scripts/pages.mjs checks the two agree). */
const models = (...list: [id: string, name: string][]): View[] => list.map(([id, name]) => ({ name, query: `a=${id}` }))

export interface Category {
  id: string
  title: string
  entries: Entry[]
}

/*
 * The atlas follows a model's life: its anatomy, its lineage, how it is trained, how it is served, and how
 * agents use it.
 */
export const CATEGORIES: Category[] = [
  {
    id: 'anatomy',
    title: 'Inside the model',
    entries: [
      {
        name: 'Forward pass', tag: 'the Transformer · GPT-2 small', route: 'anatomy', load: () => import('./transformer/overview').then((m) => m.mountOverview),
        // teaching order: the residual stream and LayerNorm come before the sub-layers that use them
        children: [
          { name: 'Tokenizer', tag: 'byte-level BPE', route: 'anatomy/tokenizer', load: () => import('./transformer/tokenizer').then((m) => m.mountTokenizer) },
          { name: 'Embedding', tag: 'token and position vectors', route: 'anatomy/embedding', load: () => import('./transformer/embedding').then((m) => m.mountEmbedding) },
          { name: 'LayerNorm & Residual', tag: 'residual stream · pre-LN', route: 'anatomy/layernorm', load: () => import('./transformer/layernorm').then((m) => m.mountLayerNorm) },
          { name: 'Attention', tag: 'scaled dot products · causal mask', route: 'anatomy/attention', load: () => import('./transformer/attention').then((m) => m.mountAttention) },
          { name: 'MLP', tag: '768 → 3072 → 768', route: 'anatomy/mlp', load: () => import('./transformer/mlp').then((m) => m.mountMlp) },
          { name: 'Unembed & Sampling', tag: 'logits · temperature', route: 'anatomy/unembed', load: () => import('./transformer/unembed').then((m) => m.mountUnembed) },
        ],
      },
    ],
  },
  {
    id: 'lineage',
    title: 'Architectures',
    entries: [
      { heading: 'Origin' },
      { name: 'Transformer (2017)', tag: 'encoder–decoder · post-LN · sinusoids', route: 'lineage/transformer-2017', load: () => import('./lineage/transformer2017').then((m) => m.mountTransformer2017) },
      { heading: 'Decoder-only' },
      { name: 'Model library', tag: '38 models by family', route: 'models', load: () => import('./library').then((m) => m.mountLibrary) },
      // each family opens into its models, newest first: one page (MODEL) that draws any of them from its checkpoint
      {
        name: 'Llama', tag: 'RoPE · RMSNorm · SwiGLU · GQA', route: 'lineage/llama', load: () => import('./lineage/llama').then((m) => m.mountLlama), viewRoute: MODEL,
        views: models(['llama-4-maverick', 'Llama 4 Maverick'], ['llama-4-scout', 'Llama 4 Scout'], ['llama-3.1-70b', 'Llama 3.1 70B'], ['llama-3.1-8b', 'Llama 3.1 8B'], ['llama-2-7b', 'Llama 2 7B']),
      },
      {
        name: 'Mixtral', tag: '2 of 8 experts per token', route: 'lineage/mixtral', load: () => import('./lineage/mixtral').then((m) => m.mountMixtral), viewRoute: MODEL,
        views: models(['mixtral-8x22b', 'Mixtral 8x22B'], ['mixtral-8x7b', 'Mixtral 8x7B'], ['mistral-7b', 'Mistral 7B']),
      },
      {
        name: 'DeepSeek', tag: 'MLA · fine-grained MoE', route: 'lineage/deepseek', load: () => import('./lineage/deepseek').then((m) => m.mountDeepseek), viewRoute: MODEL,
        views: models(['deepseek-v4-pro', 'DeepSeek-V4-Pro'], ['deepseek-v4-flash', 'DeepSeek-V4-Flash'], ['deepseek-v3.2-exp', 'DeepSeek-V3.2-Exp'], ['deepseek-v3', 'DeepSeek-V3'], ['deepseek-v2', 'DeepSeek-V2']),
      },
      {
        group: 'Qwen', tag: 'linear attention beside full attention', viewRoute: MODEL,
        views: models(['qwen3.8-27b', 'Qwen3.8 27B'], ['qwen3.5-397b-a17b', 'Qwen3.5 397B-A17B'], ['qwen3-next-80b-a3b', 'Qwen3-Next 80B-A3B'], ['qwen3-235b-a22b', 'Qwen3 235B-A22B'], ['qwen3-30b-a3b', 'Qwen3 30B-A3B'],
          ['qwen3-32b', 'Qwen3 32B'], ['qwen3-8b', 'Qwen3 8B'], ['qwen2.5-7b', 'Qwen2.5 7B']),
      },
      { group: 'Kimi', tag: 'MoE with hundreds of experts', viewRoute: MODEL, views: models(['kimi-k3', 'Kimi K3'], ['kimi-linear', 'Kimi Linear 48B-A3B'], ['kimi-k2', 'Kimi K2']) },
      { group: 'GLM', tag: 'MoE · latent attention', viewRoute: MODEL, views: models(['glm-5.3', 'GLM-5.3'], ['glm-4.6', 'GLM-4.6'], ['glm-4.5', 'GLM-4.5'], ['glm-4.5-air', 'GLM-4.5-Air']) },
      { group: 'MiniMax', tag: 'MoE · full attention', viewRoute: MODEL, views: models(['minimax-m2.7', 'MiniMax-M2.7'], ['minimax-m2', 'MiniMax-M2']) },
      { group: 'Gemma', tag: 'sliding-window and global layers', viewRoute: MODEL, views: models(['gemma-4-31b', 'Gemma 4 31B'], ['gemma-4-26b-a4b', 'Gemma 4 26B-A4B'], ['gemma-3-27b', 'Gemma 3 27B'], ['gemma-2-9b', 'Gemma 2 9B']) },
      { group: 'GPT', tag: 'GPT-2 and gpt-oss', viewRoute: MODEL, views: models(['gpt-oss-120b', 'gpt-oss-120b'], ['gpt-oss-20b', 'gpt-oss-20b'], ['gpt2-xl', 'GPT-2 XL'], ['gpt2', 'GPT-2 small']) },
      // not listed itself: the links above open it
      { name: 'Architecture', tag: 'one of 38 models, 2019–2026, alone or diffed with another', route: MODEL, load: () => import('./lineage/compare').then((m) => m.mountCompare), hidden: true },
      { heading: 'Encoder' },
      { name: 'BERT', tag: 'bidirectional self-attention', route: 'lineage/bert', load: () => import('./lineage/bert').then((m) => m.mountBert) },
      { heading: 'Encoder–decoder' },
      { name: 'T5', tag: 'text to text · relative position bias', route: 'lineage/t5', load: () => import('./lineage/t5').then((m) => m.mountT5) },
      { heading: 'Vision & diffusion' },
      { name: 'Vision Transformer', tag: '16×16 patches → tokens', route: 'lineage/vit', load: () => import('./lineage/vit').then((m) => m.mountVit) },
      { name: 'CLIP', tag: 'image ↔ text embeddings', route: 'lineage/clip', load: () => import('./lineage/clip').then((m) => m.mountClip) },
      { name: 'Diffusion Transformer', tag: 'denoising · DiT', route: 'lineage/dit', load: () => import('./lineage/dit').then((m) => m.mountDit) },
      { name: 'Diffusion language model', tag: 'unmask several positions at once', route: 'lineage/text-diffusion', load: () => import('./lineage/textdiffusion').then((m) => m.mountTextDiffusion) },
      { heading: 'Beyond attention' },
      { name: 'Mamba', tag: 'selective state-space model', route: 'lineage/mamba', load: () => import('./lineage/mamba').then((m) => m.mountMamba) },
      { name: 'Hybrid attention', tag: 'windows · compression · linear attention', route: 'lineage/hybrid', load: () => import('./lineage/hybrid').then((m) => m.mountHybrid) },
    ],
  },
  {
    id: 'training',
    title: 'Training',
    entries: [
      { name: 'Next-token loss', tag: 'cross-entropy and its gradient', route: 'training/loss', load: () => import('./training/loss').then((m) => m.mountLoss) },
      { name: 'Backprop', tag: 'gradients through GPT-2', route: 'training/backprop', load: () => import('./training/backprop').then((m) => m.mountBackprop) },
      { name: 'Optimizer', tag: 'Gradient descent · AdamW · Muon', route: 'training/optimizer', load: () => import('./training/optimizer').then((m) => m.mountOptimizer) },
      { name: 'Tokenizer training', tag: 'learning BPE merge rules', route: 'training/tokenizer', load: () => import('./training/bpetrain').then((m) => m.mountBpeTrain) },
      { name: 'Scaling laws', tag: 'loss vs compute', route: 'training/scaling', load: () => import('./training/scaling').then((m) => m.mountScaling) },
      { heading: 'After pretraining' },
      { name: 'SFT', tag: 'instruction tuning', route: 'training/sft', load: () => import('./training/sft').then((m) => m.mountSft) },
      { name: 'RLHF & DPO', tag: 'learning from preferences', route: 'training/dpo', load: () => import('./training/dpo').then((m) => m.mountDpo) },
      { name: 'LoRA', tag: 'low-rank adapters', route: 'training/lora', load: () => import('./training/lora').then((m) => m.mountLora) },
      { name: 'Knowledge distillation', tag: 'GPT-2 teaches DistilGPT2', route: 'training/distill', load: () => import('./training/distill').then((m) => m.mountDistill) },
    ],
  },
  {
    id: 'serving',
    title: 'Serving',
    entries: [
      { name: 'KV Cache', tag: 'prefill / decode', route: 'serving/kv-cache', load: () => import('./serving/kvcache').then((m) => m.mountKvCache) },
      { name: 'FlashAttention', tag: 'tiled · on-chip', route: 'serving/flashattention', load: () => import('./serving/flashattention').then((m) => m.mountFlashAttention) },
      { name: 'PagedAttention', tag: 'block tables', route: 'serving/pagedattention', load: () => import('./serving/paged').then((m) => m.mountPagedAttention) },
      { name: 'Prefix Caching', tag: 'reuse cached prefix blocks', route: 'serving/prefix-caching', load: () => import('./serving/prefix').then((m) => m.mountPrefixCaching) },
      { name: 'Continuous Batching', tag: 'update the batch each iteration', route: 'serving/continuous-batching', load: () => import('./serving/batching').then((m) => m.mountContinuousBatching) },
      { name: 'Speculative Decoding', tag: 'draft → verify', route: 'serving/speculative-decoding', load: () => import('./serving/speculative').then((m) => m.mountSpeculative) },
      { name: 'Structured Output', tag: 'JSON Schema constraints', route: 'serving/structured-output', load: () => import('./serving/structured').then((m) => m.mountStructuredOutput) },
      { name: 'Quantization', tag: 'INT8 and INT4 weights', route: 'serving/quantization', load: () => import('./serving/quantization').then((m) => m.mountQuantization) },
    ],
  },
  {
    id: 'agents',
    title: 'Agents',
    entries: [
      { name: 'In-context learning', tag: 'examples in the prompt', route: 'agents/in-context', load: () => import('./agents/incontext').then((m) => m.mountInContext) },
      { name: 'Reasoning Models', tag: 'compare answers with thinking on and off', route: 'agents/reasoning', load: () => import('./agents/reasoning').then((m) => m.mountReasoning) },
      { name: 'ReAct Loop', tag: 'think → act → observe', route: 'agents/react', load: () => import('./agents/react').then((m) => m.mountReact) },
      { name: 'Tool Calling', tag: 'arguments and validation', route: 'agents/tool-calling', load: () => import('./agents/toolcalling').then((m) => m.mountToolCalling) },
      { name: 'MCP & Skills', tag: 'tool discovery and skill loading', route: 'agents/mcp', load: () => import('./agents/mcp').then((m) => m.mountMcp) },
      { name: 'RAG Pipeline', tag: 'retrieve passages before answering', route: 'agents/rag', load: () => import('./agents/rag').then((m) => m.mountRag) },
      { name: 'Multi-agent Handoff', tag: 'delegate tasks and combine results', route: 'agents/multi-agent', load: () => import('./agents/multiagent').then((m) => m.mountMultiAgent) },
      { name: 'Context Engineering', tag: 'remove or summarize old messages', route: 'agents/context', load: () => import('./agents/context').then((m) => m.mountContext) },
      { name: 'Long-running Harness', tag: 'resume from a progress file', route: 'agents/harness', load: () => import('./agents/harness').then((m) => m.mountHarness) },
    ],
  },
]

/** Every exhibit in a category, children included. */
export const exhibitsOf = (c: Category): Exhibit[] =>
  c.entries.filter((e): e is Exhibit => !isHeading(e) && !isGroup(e)).flatMap((e) => [e, ...(e.children ?? [])])

/** The opening animation (the default route; reached again from the logo, not listed in the rail). */
export const HOME: Exhibit = { name: 'Token Trails', tag: '', route: 'home', load: () => import('./home').then((m) => m.mountHome) }
/** The first page of the tour, linked above the categories. */
export const START: Exhibit = { name: 'Next-token prediction', tag: 'GPT-2’s next-token probabilities', route: 'start', load: () => import('./start').then((m) => m.mountStart) }
export const FOUNDATIONS: Exhibit = { name: 'Matrix operations', tag: 'dot product · matmul · softmax', route: 'foundations', load: () => import('./foundations').then((m) => m.mountFoundations) }
export const EXPLORE: Exhibit = { name: 'Explore', tag: 'Browse all topics', route: 'explore', load: () => import('./explore').then((m) => m.mountExplore) }
export const GLOSSARY: Exhibit = { name: 'Glossary', tag: 'terms in plain words', route: 'glossary', load: () => import('./glossary').then((m) => m.mountGlossary) }

export const ROUTES: Record<string, () => Promise<Mount>> = Object.fromEntries(
  [HOME, START, FOUNDATIONS, EXPLORE, GLOSSARY, ...CATEGORIES.flatMap(exhibitsOf)].filter((e) => e.route && e.load).map((e) => [e.route!, e.load!]),
)
/** The display name of a live route ('serving/kv-cache' → 'KV Cache'). */
export const pageName = (route: string): string | undefined =>
  [START, FOUNDATIONS, EXPLORE, GLOSSARY, ...CATEGORIES.flatMap(exhibitsOf)].find((e) => e.route === route)?.name
export const DEFAULT_ROUTE = 'home'
/** Old route prefixes that still resolve (prefix → replacement). */
export const ALIASES: [string, string][] = [['transformer', 'anatomy']]
