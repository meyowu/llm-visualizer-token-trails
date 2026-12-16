/*
 * Terms of art, defined once. Captions mark the first mention of each with a dotted underline
 * and its definition as a tooltip; the Glossary page lists them all.
 */
import { lang, termText } from './i18n'

export interface Term {
  term: string
  /** Lower-case spellings to mark in captions; empty for glossary-only entries. */
  match: string[]
  def: string
}

export const TERMS: Term[] = [
  { term: 'adaLN-Zero', match: ['adaln-zero'], def: 'DiT uses the timestep and class label to set the scale and shift after normalization and to gate each residual branch. The gates start at zero, so a new block initially returns its input.' },
  { term: 'Adam', match: ['adam', 'adamw'], def: 'Adam tracks exponential moving averages of gradients and squared gradients. It corrects both for initialization bias and scales the update by the inverse of √v̂ + ε. AdamW applies weight decay separately.' },
  { term: 'Agent', match: ['agent loop', 'agent', 'agents'], def: 'An agent uses a model to choose actions for a task. For example, a program can run a tool the model requests and pass the result back for the next decision.' },
  { term: 'Attention', match: [], def: 'Attention combines value vectors using weights computed from a query and a set of keys. In GPT-2, a causal mask limits each query to its own position and earlier ones.' },
  { term: 'Attention head', match: ['attention head', 'attention heads'], def: 'One parallel attention computation with its own query projection. In GPT-2 small, each of 12 heads projects the full 768-dimensional input to 64-dimensional queries, keys and values.' },
  { term: 'Attention sink', match: ['attention sink'], def: 'Some positions, often the first token, attract large attention weights across many queries. The overview discounts this effect when mixing colors. Models such as gpt-oss also use learned sink logits with no corresponding token.' },
  { term: 'Active parameters', match: ['active parameters'], def: 'The parameters used to process one token. In a sparse mixture of experts, only the selected experts and any shared components contribute to that token’s output.' },
  { term: 'Backpropagation', match: ['backpropagation', 'backward pass'], def: 'Backpropagation applies the chain rule in reverse through the computation graph to calculate how the loss changes with each trainable parameter.' },
  { term: 'Base model', match: ['base model'], def: 'A pretrained model before task-specific or instruction tuning. A base language model learns to continue text and may treat a question as part of a longer passage.' },
  { term: 'BPE', match: ['bpe', 'byte-pair encoding'], def: 'Byte-pair encoding learns a sequence of merges by repeatedly combining a frequent pair of adjacent symbols. GPT-2 starts from bytes and applies its 50,000 learned rules in priority order wherever they match.' },
  { term: 'Budget forcing', match: ['budget forcing'], def: 'A way to control how long a model spends reasoning. In s1, the program can end the reasoning trace at a token limit or append “Wait” to elicit more steps.' },
  { term: 'Causal mask', match: ['causal mask'], def: 'In a causal language model, the mask prevents each position from attending to later tokens. During training, it keeps the answer at the next position out of view.' },
  { term: 'Chain rule', match: ['chain rule'], def: 'If a loss L depends on x through y, then dL/dx = (dL/dy)(dy/dx). When several paths connect x to the loss, their contributions add up.' },
  { term: 'Chain of thought', match: ['chain of thought', 'chain-of-thought', 'chains of thought'], def: 'Intermediate reasoning steps written before an answer. Each new token can depend on the steps already written as well as on the question.' },
  { term: 'Chat template', match: ['chat template'], def: 'A rule for turning messages and roles into the token sequence a chat model expects. For example, Qwen uses <|im_start|> to mark the start of a message.' },
  { term: 'Chunked prefill', match: ['chunked prefill'], def: 'A server can split a long prompt into chunks and schedule them alongside decode steps from other requests. This limits how long one prompt can delay those requests in a single iteration.' },
  { term: 'Classifier-free guidance', match: ['classifier-free guidance'], def: 'A diffusion sampler combines conditional and unconditional predictions from the model. Increasing the guidance scale gives more weight to the difference between them.' },
  { term: 'Compute-bound and memory-bound', match: ['compute-bound', 'memory-bound', 'bandwidth-bound'], def: 'A GPU operation is compute-bound when arithmetic throughput limits its speed, and memory-bound when data transfer does. Single-token decoding at small batch sizes often spends most of its time reading weights.' },
  { term: 'Compute-optimal', match: ['compute-optimal'], def: 'For a fixed training budget, a compute-optimal choice of model size and training data minimizes loss. About 20 training tokens per parameter is a rule of thumb from the Chinchilla experiments.' },
  { term: 'Constrained decoding', match: ['constrained decoding'], def: 'At each step, the decoder rules out tokens that would make the prefix incompatible with a grammar. A generated JSON object can satisfy the schema and still contain an incorrect answer.' },
  { term: 'Continuous batching', match: ['continuous batching'], def: 'A serving system updates the batch between iterations. As requests finish, waiting requests can take their places while the others keep generating.' },
  { term: 'Contrastive learning', match: ['contrastive learning', 'contrastive loss'], def: 'Training that raises the similarity of matched pairs relative to mismatched pairs. CLIP compares each image with its own caption and the other captions in the batch.' },
  { term: 'Copy-on-write', match: ['copy-on-write'], def: 'Several sequences can share a cache block while they only read it. If one sequence needs to write to that shared block, it first gets a private copy.' },
  { term: 'Cosine similarity', match: ['cosine similarity'], def: 'The dot product of two nonzero vectors divided by the product of their lengths. It ranges from −1 to 1 and equals the dot product for unit vectors.' },
  { term: 'Cross-attention', match: ['cross-attention'], def: 'Cross-attention takes queries from one sequence and keys and values from another. A translation decoder uses it to read the encoded source sentence.' },
  { term: 'DPO', match: ['dpo', 'direct preference optimization'], def: 'Direct preference optimization trains on pairs of preferred and rejected answers. Its loss favors a larger log-probability gap between the two answers than the reference model gives them.' },
  { term: 'Distillation', match: ['distillation', 'distilled'], def: 'A student model learns from a teacher’s predictions. It can train on text the teacher generated or try to match the teacher’s probability distribution over the vocabulary.' },
  { term: 'Embedding model', match: ['embedding model'], def: 'A model that maps an input to a vector. In text retrieval, a query and a passage get vectors whose similarity helps rank the passage.' },
  { term: 'Encoder and decoder', match: ['encoder', 'decoder'], def: 'In the original Transformer, the encoder represents the source sentence using context on both sides. The decoder uses those representations and the preceding output tokens to predict the next token.' },
  { term: 'Decoder-only', match: ['decoder-only'], def: 'A Transformer with a stack of decoder blocks and no separate encoder. In GPT-2, causal self-attention lets each position use the prefix up to and including that position.' },
  { term: 'Encoder-only', match: ['encoder-only'], def: 'A Transformer that produces contextual representations without a separate decoder. In BERT, each position can attend to tokens on both sides.' },
  { term: 'Diffusion model', match: ['diffusion model', 'diffusion models'], def: 'A generative model that learns to reverse a process that gradually corrupts data. For image generation, sampling often starts with Gaussian noise and removes noise over many steps.' },
  { term: 'Embedding', match: ['embedding matrix'], def: 'A vector that represents an item such as a token or a position. In GPT-2 small, a token ID selects a row of 768 learned numbers from the embedding table.' },
  { term: 'Few-shot prompting', match: ['few-shot'], def: 'A prompt gives a few examples of the task, then asks the model to handle a new input in the same format.' },
  { term: 'Finite difference', match: ['finite difference', 'finite differences'], def: 'An estimate of a derivative from nearby function values. A central difference uses [f(x + h) − f(x − h)] / (2h) to check a gradient computed by backpropagation.' },
  { term: 'FlashAttention', match: ['flashattention'], def: 'FlashAttention computes attention in tiles and updates the softmax statistics as it goes. It avoids writing the full score matrix to GPU memory without approximating the attention formula.' },
  { term: 'FLOPs', match: ['flops'], def: 'Floating-point operations measure the amount of arithmetic. Here a multiply and an add count as two FLOPs, even when a single instruction performs both.' },
  { term: 'Fine-tuning', match: ['fine-tuned', 'fine-tuning'], def: 'Further training of a pretrained model on new data to adapt it to a task or domain. It can update all weights or just a small subset.' },
  { term: 'GELU', match: ['gelu'], def: 'The Gaussian error linear unit maps x to xΦ(x), where Φ is the standard normal cumulative distribution function. GPT-2 uses a fast approximation based on tanh.' },
  { term: 'GEMM', match: ['gemm'], def: 'General matrix multiplication computes C ← αAB + βC, optionally transposing A or B. The diagrams use the simple case C = AB.' },
  { term: 'GQA', match: ['gqa', 'grouped-query attention'], def: 'In grouped-query attention, each group of query heads shares one key head and one value head. Caching fewer keys and values reduces memory use during decoding.' },
  { term: 'GRPO', match: ['grpo'], def: 'Group relative policy optimization samples several answers to the same prompt. It estimates their relative advantages from rewards within the group, without training a separate value model.' },
  { term: 'Gradient', match: ['gradient', 'gradients'], def: 'A vector of partial derivatives. Each component tells you how the loss changes locally when you vary one parameter and hold the others fixed.' },
  { term: 'Greedy decoding', match: ['greedy'], def: 'At each step, choose a token with the highest predicted probability. Repeating this choice need not produce the most probable sequence overall.' },
  { term: 'Handoff', match: ['handoff', 'handoffs', 'hands off'], def: 'One agent passes a task or conversation to another. The receiving agent’s context depends on which messages, files and state the program shares.' },
  { term: 'In-context learning', match: ['in-context learning'], def: 'A model uses instructions or examples in the current prompt to perform a task. The examples change the context while the model weights stay fixed.' },
  { term: 'Induction head', match: ['induction head'], def: 'An attention head that helps continue a repeated pattern. After seeing A B … A, it attends to the earlier B and can raise the probability of B next.' },
  { term: 'Instruction tuning', match: ['instruction-tuned', 'instruction tuning'], def: 'Fine-tuning on instructions paired with example responses. The aim is to teach a model how to respond to requests across tasks.' },
  { term: 'JSON Schema', match: ['json schema', 'json schemas'], def: 'A standard for describing and validating JSON values. A schema for a tool call can specify which arguments are required and what types they must have.' },
  { term: 'KV cache', match: ['kv cache', 'kv caches', 'kv-cache'], def: 'A key–value cache lets attention reuse earlier keys and values during generation. For full attention, the cache grows with the sequence. Sliding-window layers can evict older entries.' },
  { term: 'BatchNorm', match: ['batchnorm'], def: 'Batch normalization uses statistics for each feature across a mini-batch during training. At inference it typically uses running estimates of the mean and variance.' },
  { term: 'Learning rate', match: ['learning rate'], def: 'The factor that scales an optimizer’s update. With plain gradient descent, a learning rate of η gives the update −η times the gradient.' },
  { term: 'LoRA', match: ['lora'], def: 'Low-rank adaptation freezes a pretrained weight matrix and learns an update through two smaller matrices. Their product has rank at most the chosen rank r.' },
  { term: 'KL divergence', match: ['kl divergence', 'kl loss'], def: 'Kullback–Leibler divergence compares two distributions. For discrete outcomes, KL(p ‖ q) = Σ pᵢ log(pᵢ/qᵢ). Swapping p and q can change the result.' },
  { term: 'Momentum', match: ['momentum'], def: 'Momentum carries part of the previous update into the next one. Gradients that keep pointing in the same direction build up, while alternating gradients partly cancel.' },
  { term: 'Orchestrator', match: ['orchestrator'], def: 'A program or lead agent that divides work among agents, decides when they run and combines their results.' },
  { term: 'Patch embedding', match: ['patch embedding'], def: 'A learned projection maps each image patch to a vector. In ViT-B/16, a convolution with a 16 × 16 kernel and stride 16 implements the same projection on every patch.' },
  { term: 'Online softmax', match: ['online softmax'], def: 'Compute the softmax denominator one block at a time. Keep a running maximum and a sum of exponentials, rescaling the earlier sum whenever the maximum increases.' },
  { term: 'PagedAttention', match: ['pagedattention', 'block table', 'block tables'], def: 'PagedAttention computes attention over keys and values stored in noncontiguous blocks. In vLLM, a block table maps each sequence’s logical blocks to physical blocks in memory.' },
  { term: 'Perplexity', match: ['perplexity'], def: 'The exponential of the mean negative log probability of the observed tokens, using natural logs. Compare perplexities on the same text with the same tokenization.' },
  { term: 'Post-LN and pre-LN', match: ['pre-ln', 'post-ln'], def: 'Post-LN normalizes the result of a residual addition, as in the original Transformer. Pre-LN normalizes the input to each attention or feed-forward branch, as in GPT-2.' },
  { term: 'LayerNorm', match: ['layernorm', 'layer normalization'], def: 'Layer normalization in GPT-2 subtracts the mean of a token’s features and divides by √(variance + ε). A learned scale and bias then adjust each feature.' },
  { term: 'Logit lens', match: ['logit lens'], def: 'Apply the model’s final normalization and output projection to an intermediate hidden state. The resulting scores show which tokens that layer favors under the final readout.' },
  { term: 'Logits', match: ['logits', 'logit'], def: 'Scores before softmax. A language model produces one logit per vocabulary entry at each position it scores.' },
  { term: 'Masked language modelling', match: ['masked language modelling', 'masked language model', 'mlm'], def: 'In BERT pretraining, the model predicts selected tokens using context from both sides. Most selected tokens are replaced with [MASK], some with a random token, and some stay unchanged.' },
  { term: 'Mixture of experts (MoE)', match: ['mixture of experts', 'moe'], def: 'In a sparse mixture of experts, a router selects a few expert networks for each token. Mixtral 8x7B uses two of its eight experts in each layer for a given token.' },
  { term: 'Prefix caching', match: ['prefix caching'], def: 'Reuse cached keys and values across requests with an identical prompt prefix and compatible model settings. The server can skip recomputing the cached part of prefill.' },
  { term: 'RAG', match: ['rag', 'retrieval-augmented generation'], def: 'Retrieval-augmented generation uses retrieved material to help a model answer. Here a retriever selects passages from a glossary and inserts them into the prompt.' },
  { term: 'ReAct', match: ['react loop'], def: 'ReAct interleaves reasoning and actions. A model can request a tool, read the observation returned by the program and use it to choose the next action.' },
  { term: 'Reasoning model', match: ['reasoning model', 'reasoning models'], def: 'A language model trained to spend computation on intermediate reasoning before answering. Some models expose written steps, while others return only the answer or a summary.' },
  { term: 'Reward model', match: ['reward model'], def: 'A model that assigns a score to a candidate response for a given prompt. A common way to train it is to give preferred responses higher scores than rejected ones.' },
  { term: 'RLHF', match: ['rlhf'], def: 'Reinforcement learning from human feedback uses human judgments to guide policy updates. In a common setup, a reward model learns from preference pairs and an algorithm such as PPO optimizes the policy.' },
  { term: 'Router', match: ['router'], def: 'In a mixture of experts, the router scores experts for each token and selects which ones run. The model combines their outputs using routing weights.' },
  { term: 'Multi-head latent attention (MLA)', match: ['mla', 'multi-head latent attention'], def: 'DeepSeek’s multi-head latent attention caches a compact vector shared across heads and a separate key for rotary position information. The compact vector represents the content of the keys and values.' },
  { term: 'Linear attention', match: ['linear attention'], def: 'Linear attention avoids constructing all pairs of attention scores. In recurrent variants, each token updates a fixed-size state, so processing a sequence takes linear time at fixed model width.' },
  { term: 'Masked diffusion', match: ['masked diffusion'], def: 'A text generation method that starts with masked positions and fills them over several rounds. One forward pass can reveal tokens at multiple positions.' },
  { term: 'Hybrid attention', match: ['hybrid attention'], def: 'A model can use different attention mechanisms in different layers. For example, local layers can handle nearby tokens while full-attention layers connect distant positions.' },
  { term: 'Compressed attention', match: ['compressed attention'], def: 'In the block compression shown here, several tokens share one compressed cache entry. A separate local window retains finer detail for recent positions.' },
  { term: 'QK-Norm', match: ['qk-norm'], def: 'Query–key normalization adjusts the scale of queries and keys before their dot product. It helps control the range of attention scores during training.' },
  { term: 'Sliding window attention', match: ['sliding window', 'sliding-window'], def: 'A query attends only to positions within a moving window. In a causal sliding-window layer, entries that fall outside the window can be dropped from the cache.' },
  { term: 'Multi-token prediction', match: ['multi-token prediction'], def: 'A training objective that asks the model to predict several upcoming tokens from a position. Some models also use these predictions to draft tokens during inference.' },
  { term: 'MLP', match: ['mlp', 'mlps'], def: 'A multilayer perceptron is a feed-forward network with nonlinear activations. In GPT-2, the same two projections and GELU activation act on each position independently.' },
  { term: 'Scaling law', match: ['scaling law', 'scaling laws'], def: 'An empirical relation between loss and factors such as model size, training tokens or compute. Over a measured range, a power law often fits the change in loss.' },
  { term: 'SFT', match: ['supervised fine-tuning', 'sft'], def: 'Supervised fine-tuning trains a pretrained model on examples with target outputs. In the chat example, only the assistant’s reply tokens contribute to the loss.' },
  { term: 'MCP', match: ['mcp', 'model context protocol'], def: 'The Model Context Protocol connects applications to servers that provide tools, resources or prompts. An MCP client discovers tools with tools/list and invokes one with tools/call.' },
  { term: 'Context engineering', match: ['context engineering'], def: 'Choosing what goes into each model call and how to arrange it. An agent may keep the current task and recent tool results while replacing older messages with a summary.' },
  { term: 'Compaction', match: ['compaction', 'compacted', 'compacts'], def: 'Replace part of a conversation with a shorter representation, often a summary. This frees space for later turns but can drop details the agent still needs.' },
  { term: 'Harness', match: ['harness', 'harnesses'], def: 'The software that runs an agent’s loop. It prepares model inputs, executes tool calls and can save progress for the next session.' },
  { term: 'Skill', match: ['skill', 'skills'], def: 'An Agent Skill is a directory with instructions in SKILL.md and optional scripts or resources. A host can read its name and description first and load the instructions when needed.' },
  { term: 'Stop string', match: ['stop string', 'stop strings'], def: 'A sequence of characters that tells a generation system to stop when it appears in the output. For example, an agent can stop at an observation marker and wait for a tool result.' },
  { term: 'Tool call', match: ['tool call', 'tool calls', 'tool calling'], def: 'A structured request from a model to run a function with specific arguments. The host program checks the request, decides whether to run it and returns the result.' },
  { term: 'Vocabulary', match: ['vocabulary'], def: 'The set of tokens a tokenizer maps to integer IDs. In GPT-2, each of the 50,257 IDs selects one row of the token embedding matrix.' },
  { term: 'Weight decay', match: ['weight decay'], def: 'A regularizer that shrinks selected weights toward zero during training. In AdamW, this shrinkage is applied separately from the adaptive gradient update.' },
  { term: 'x · W and W x', match: [], def: 'The same linear map can use column or row vectors. If the column convention is y = W x, the row convention is yᵀ = xᵀ Wᵀ. The matrix in the diagram is already transposed for rows.' },
  { term: 'Prefill and decode', match: ['prefill', 'decode step', 'decode steps'], def: 'Prefill processes the prompt, builds the KV cache and produces the first next-token scores. Each subsequent decode step reads the latest token and the cache to predict another token.' },
  { term: 'Quantization', match: ['quantization', 'quantized', 'quantizes'], def: 'Quantization maps values such as weights or activations to a smaller set of representable levels. Using fewer bits saves memory. The effects on speed and accuracy depend on the format and hardware.' },
  { term: 'Query, key, value', match: [], def: 'A query and a key determine an attention score. The resulting attention weight controls how much of the corresponding value vector enters the output.' },
  { term: 'Residual stream', match: ['residual stream'], def: 'The sequence of hidden vectors that runs through a Transformer. In GPT-2, each attention or MLP branch reads a normalized copy and adds its output back to the stream.' },
  { term: 'Relative position bias', match: ['relative position bias', 'relative position buckets'], def: 'T5 groups relative positions into buckets. Each attention head adds a learned bias for the query–key pair’s bucket to its attention score.' },
  { term: 'RMSNorm', match: ['rmsnorm'], def: 'Root mean square normalization divides each feature by √(mean(x²) + ε) and applies a learned scale. It leaves out the mean subtraction used in LayerNorm.' },
  { term: 'RNN', match: ['rnn', 'rnns', 'recurrent neural networks'], def: 'A recurrent neural network updates a hidden state from the previous state and the current input. In a standard RNN, computing a later state requires the earlier states in sequence.' },
  { term: 'RoPE', match: ['rope', 'rotary position embedding', 'rotary position embeddings'], def: 'Rotary position embeddings rotate pairs of coordinates in queries and keys. Their dot product depends on the vector contents and the relative position of the two tokens.' },
  { term: 'Speculative decoding', match: ['speculative decoding', 'draft model'], def: 'A draft model proposes several tokens and a target model checks them in one pass. Greedy verification keeps the matching prefix. Exact sampling uses an acceptance test and a correction distribution on rejection.' },
  { term: 'SRAM and HBM', match: ['sram', 'hbm'], def: 'On a GPU, fast on-chip SRAM holds small working sets. High-bandwidth memory (HBM) holds much larger tensors. Moving data between the two can cost more time than the arithmetic.' },
  { term: 'Selective scan', match: ['selective scan'], def: 'In Mamba, the current input determines the step size Δ and the B and C matrices. A scan computes the resulting sequence of state updates and outputs.' },
  { term: 'Self-consistency', match: ['self-consistency'], def: 'Sample several solutions to the same problem, then combine their final answers. A common rule is to choose the answer that occurs most often.' },
  { term: 'Sentinel token', match: ['sentinel token', 'sentinel tokens'], def: 'A special token that marks the location of a missing span. T5 uses a different marker for each span so the decoder can associate the recovered text with its position.' },
  { term: 'Span corruption', match: ['span corruption'], def: 'In T5 pretraining, each removed span of text is replaced by a sentinel token. The decoder predicts the missing spans in order, separated by sentinels.' },
  { term: 'Softmax', match: ['softmax'], def: 'Softmax exponentiates each score and divides by the sum of those exponentials. The resulting weights sum to 1. A position masked with −∞ gets zero weight.' },
  { term: 'State-space model (SSM)', match: ['state-space model', 'state-space', 'ssm'], def: 'A state-space model passes information through a hidden state. Each step updates the state from the previous state and the new input, then reads out an output.' },
  { term: 'SwiGLU', match: ['swiglu'], def: 'A gated activation used in feed-forward networks. One projection passes through SiLU and multiplies a second projection element by element. A final projection maps the product back to the model width.' },
  { term: 'Teacher forcing', match: ['teacher forcing'], def: 'During training, a decoder predicts the next token from the true preceding tokens. A causal Transformer can compute these predictions for all positions in parallel.' },
  { term: 'Test-time compute', match: ['test-time compute'], def: 'Computation used to produce an answer at inference time. A model can spend more of it by generating additional reasoning steps or sampling and checking several answers.' },
  { term: 'Zero-shot', match: ['zero-shot'], def: 'Performing a task without worked examples for that task in the prompt. In zero-shot image classification, CLIP can use class descriptions without training on labeled examples from the target dataset.' },
  { term: 'Vision Transformer (ViT)', match: ['vision transformer', 'vit'], def: 'A Vision Transformer projects image patches into a sequence of vectors and adds positional information. The original ViT classifier uses the final representation of a special class token.' },
  { term: 'WordPiece', match: ['wordpiece'], def: 'BERT’s WordPiece tokenizer takes the longest vocabulary piece that matches at each step. A leading ## marks a continuation within a word.' },
  { term: 'Temperature', match: ['temperature'], def: 'Divide logits by a positive temperature T before softmax. Lower temperatures concentrate probability on the highest scores. Higher temperatures spread it more evenly.' },
  { term: 'Text to text', match: ['text in, text out', 'text-to-text'], def: 'T5 expresses tasks as text input and text output. For translation the output is a sentence, and for classification it can be a label such as “positive”.' },
  { term: 'Token', match: [], def: 'A unit a tokenizer maps to an integer ID. Depending on the tokenizer, a token may represent a whole word, part of a word, punctuation or even a single byte.' },
  { term: 'Top-k and top-p', match: ['top-k', 'top-p'], def: 'Top-k keeps the k most probable tokens. Top-p keeps the shortest prefix of the probability-ranked list whose total reaches at least p. Sampling uses the remaining probabilities after renormalization.' },
  { term: 'Training', match: [], def: 'Adjusting model parameters to reduce a loss on training examples. For next-token prediction, the loss penalizes assigning low probability to the token that actually follows.' },
]

const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!)
/** Match left to right. At one position, the longest spelling wins (e.g. “online softmax”). */
const patterns = new Map<string, { re: RegExp; terms: Map<string, { term: Term; def: string }> }>()
function termPatterns() {
  const cached = patterns.get(lang)
  if (cached) return cached
  const terms = new Map<string, { term: Term; def: string }>()
  for (const term of TERMS) {
    const { def, match } = termText(term.term, term.def, term.match)
    for (const name of match) terms.set(name.toLowerCase(), { term, def })
  }
  const names = [...terms.keys()].sort((a, b) => b.length - a.length)
  const source = names.map((s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|')
  const result = { re: new RegExp(`(?<![\\w-])(?:${source})(?![\\w-])`, 'gi'), terms }
  patterns.set(lang, result)
  return result
}

/** Mark the first mention of each glossary term in rich() HTML; tags are left untouched. */
export function withTerms(html: string): string {
  const done = new Set<Term>()
  const { re, terms } = termPatterns()
  return html.split(/(<[^>]+>)/).map((part) => {
    if (part.startsWith('<')) return part
    return part.replace(re, (text) => {
      const { term, def } = terms.get(text.toLowerCase())!
      if (done.has(term)) return text
      done.add(term)
      return `<abbr class="term" title="${esc(def)}">${text}</abbr>`
    })
  }).join('')
}
