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
  { term: 'adaLN-Zero', match: ['adaln-zero', 'adaln'], def: 'DiT’s conditioning block. The timestep and class label set each LayerNorm’s scale, shift and output gate, with gates initialized at zero so every block starts as an identity.' },
  { term: 'Adam', match: ['adam', 'adamw'], def: 'The standard Transformer optimizer. It tracks running averages of each gradient (m) and squared gradient (v), stepping by m / √v to keep updates balanced across parameters. AdamW applies weight decay separately.' },
  { term: 'Agent', match: ['agent loop', 'agents'], def: 'A program that drives a language model in a loop. The model picks actions such as tool calls, and the program runs them and returns the outputs until the task finishes.' },
  { term: 'Attention', match: [], def: 'A layer that blends information from earlier positions into the current one, weighted by how strongly each query matches each key.' },
  { term: 'Attention head', match: [], def: 'One of several parallel attention computations, each operating on its own slice of the hidden vector (64 of 768 dimensions in GPT-2) to track a different relationship.' },
  { term: 'Attention sink', match: ['attention sink'], def: 'A pattern where heads dump spare attention onto the first token even though its value adds little. The overview colours treat that attention as a no-op; gpt-oss instead gives each head a learned sink score that belongs to no token.' },
  { term: 'Active parameters', match: ['active parameters'], def: 'The subset of weights a single token actually passes through. In a mixture of experts, active parameters are far smaller than total stored parameters because unselected experts stay idle.' },
  { term: 'Backpropagation', match: ['backpropagation', 'backward pass'], def: 'Computing the loss gradient for every weight in one reverse pass by applying the chain rule layer by layer from output back to input.' },
  { term: 'Base model', match: ['base model'], def: 'A model right after pretraining. It continues text in the style of its training corpus and has not yet been tuned to follow chat instructions.' },
  { term: 'BPE', match: ['bpe'], def: 'Byte-pair encoding. Starting from individual bytes, the tokenizer repeatedly merges the most frequent adjacent symbol pair in the training text; GPT-2 uses 50,000 merges.' },
  { term: 'Budget forcing', match: ['budget forcing'], def: 'Controlling a reasoning model’s thinking length from outside, either by cutting off its reasoning at a token limit to force an answer or by appending “Wait” (as in s1, Muennighoff et al., 2025) to extend it.' },
  { term: 'Causal mask', match: ['causal mask'], def: 'A mask that hides future positions from each token so the model cannot peek ahead at what it is supposed to predict.' },
  { term: 'Chain rule', match: ['chain rule'], def: 'If y depends on x and the loss depends on y, the derivative of the loss with respect to x equals its derivative with respect to y times the derivative of y with respect to x.' },
  { term: 'Chain of thought', match: ['chain of thought', 'chain-of-thought', 'chains of thought'], def: 'Intermediate reasoning steps a model writes before its final answer, allowing the answer to condition on those steps as well as the question. It can be prompted or trained directly.' },
  { term: 'Chat template', match: ['chat template'], def: 'The markup a chat model expects around conversations. Special tokens such as <|im_start|> mark each speaker’s turn, and generation starts right after the assistant header.' },
  { term: 'Chunked prefill', match: ['chunked prefill'], def: 'Breaking a long prompt’s prefill into smaller pieces that run alongside other requests’ decode steps so no single step stalls the server.' },
  { term: 'Classifier-free guidance', match: ['classifier-free guidance'], def: 'Running a diffusion model both with and without its conditioning signal at sampling time, then extrapolating further along the conditional direction for sharper adherence.' },
  { term: 'Compute-bound and memory-bound', match: ['compute-bound', 'memory-bound'], def: 'Whether a GPU step is bottlenecked by math throughput or memory bandwidth. Steps that perform few operations per byte loaded, such as single-token decoding, wait on memory.' },
  { term: 'Compute-optimal', match: ['compute-optimal'], def: 'The balance between parameter count and training tokens that achieves the lowest loss for a fixed compute budget, around 20 tokens per parameter under the Chinchilla fit.' },
  { term: 'Constrained decoding', match: ['constrained decoding'], def: 'Masking out every token that would violate a required grammar (such as a JSON schema or allowed tool names) at each step before sampling so the output always stays valid.' },
  { term: 'Continuous batching', match: ['continuous batching', 'iteration-level'], def: 'Updating a server’s active batch after every decode step so finished requests leave immediately and queued requests step in without waiting for the whole batch.' },
  { term: 'Contrastive learning', match: ['contrastive'], def: 'Training by comparing pairs: matching pairs (like an image and its caption) are pulled closer in embedding space while mismatched pairs in the batch are pushed apart.' },
  { term: 'Copy-on-write', match: ['copy-on-write'], def: 'Sharing the same memory block across multiple sequences until one of them modifies it, creating a private copy only at that moment.' },
  { term: 'Cosine similarity', match: ['cosine similarity', 'cosine'], def: 'How closely two vectors align in direction, computed as their dot product divided by both norms (ranging from −1 to 1). For unit vectors, it equals the dot product.' },
  { term: 'Cross-attention', match: ['cross-attention'], def: 'Attention where queries come from one sequence while keys and values come from another. In translation models, the decoder queries the encoder’s output.' },
  { term: 'DPO', match: ['dpo'], def: 'Direct preference optimization. Instead of training a separate reward model, DPO uses a single loss on chosen–rejected pairs to raise the chosen answer’s probability relative to a frozen reference model while lowering the rejected one.' },
  { term: 'Distillation', match: ['distillation', 'distilled'], def: 'Training a smaller student model to match a larger teacher, using either the teacher’s generated text or its next-token probability distributions (including on text sampled from the student).' },
  { term: 'Embedding model', match: ['embedding model'], def: 'A model that compresses an entire text passage into a single vector so passages with related meanings point in nearby directions.' },
  { term: 'Encoder and decoder', match: ['encoder', 'decoder'], def: 'The two halves of the 2017 Transformer. The encoder reads the entire source sentence bidirectionally, and the decoder generates the output one token at a time under a causal mask while attending to the encoder.' },
  { term: 'Decoder-only', match: ['decoder-only'], def: 'A Transformer that reads left to right under a causal mask to predict each next token, used by GPT-2, LLaMA and most modern LLMs.' },
  { term: 'Encoder-only', match: ['encoder-only'], def: 'A bidirectional Transformer with no causal mask that reads a whole text at once and outputs contextual token vectors for understanding tasks, as in BERT.' },
  { term: 'Diffusion model', match: ['diffusion'], def: 'A generative model trained to predict and strip away noise. Sampling begins from pure noise and denoises step by step.' },
  { term: 'Embedding', match: ['embedding matrix'], def: 'A learned vector of numbers (768 dimensions in GPT-2) representing a token or position. Tokens used in similar contexts end up with nearby vectors.' },
  { term: 'Few-shot prompting', match: ['few-shot'], def: 'Including a few solved examples in the prompt before the actual query so the model infers and continues the pattern.' },
  { term: 'Finite difference', match: ['finite difference', 'finite differences'], def: 'Approximating a derivative by nudging an input slightly in both directions and dividing the output change by the step size. Slow for training, but useful for verifying gradients.' },
  { term: 'FlashAttention', match: ['flashattention'], def: 'An exact attention kernel that streams tiles of queries, keys and values through fast on-chip SRAM with online softmax, avoiding ever materializing the full N × N score matrix in HBM.' },
  { term: 'FLOPs', match: ['flops'], def: 'Floating-point operations. One multiply-add counts as two FLOPs.' },
  { term: 'Fine-tuning', match: ['fine-tuned', 'fine-tuning'], def: 'Continuing training on a pretrained model with a smaller, task-specific dataset, often adding or adapting an output head for that task.' },
  { term: 'GELU', match: ['gelu'], def: 'A smooth activation function that lets large positive values pass nearly unchanged, damps small ones and pushes negative values close to zero.' },
  { term: 'GEMM', match: ['gemm'], def: 'General matrix multiplication (C = A · B), the core operation behind almost all compute in a Transformer.' },
  { term: 'GQA', match: ['gqa'], def: 'Grouped-query attention, where several query heads share a single key–value head to shrink the KV cache.' },
  { term: 'GRPO', match: ['grpo'], def: 'Group relative policy optimization, an RL algorithm that samples a group of answers per prompt, scores each one (for instance with an answer verifier) and reinforces answers above the group mean without needing a separate value network.' },
  { term: 'Gradient', match: ['gradient', 'gradients'], def: 'How sensitive the loss is to a small change in each weight. Training nudges every parameter in the opposite direction of its gradient.' },
  { term: 'Greedy decoding', match: ['greedy'], def: 'Always choosing the single highest-probability next token at every step.' },
  { term: 'Handoff', match: ['handoff', 'handoffs', 'hands off'], def: 'Passing a subtask or conversation from one agent to another, usually through a tool call. The receiving agent only sees what is explicitly handed over.' },
  { term: 'In-context learning', match: ['in-context learning'], def: 'A model performing a task guided solely by examples or instructions in the prompt, with all weights frozen.' },
  { term: 'Induction head', match: ['induction head'], def: 'An attention head that locates an earlier occurrence of the current token and attends to whatever followed it, letting the model copy repeating patterns.' },
  { term: 'Instruction tuning', match: ['instruction-tuned', 'instruction tuning'], def: 'Fine-tuning a pretrained model on instruction–answer pairs formatted in a chat template so it responds to user requests instead of continuing text.' },
  { term: 'JSON Schema', match: ['json schema', 'json schemas'], def: 'A standard specification describing the structure of JSON objects, including field names, value types and required keys. Agents use it to declare tool parameters.' },
  { term: 'KV cache', match: ['kv cache'], def: 'Stored keys and values from previous tokens so each decode step only projects the newest token. Its footprint grows with both sequence length and layer count.' },
  { term: 'BatchNorm', match: [], def: 'Normalising each feature across examples in a batch, common in vision networks. Transformers use LayerNorm instead so each token is normalised independently.' },
  { term: 'Learning rate', match: ['learning rate', 'step size'], def: 'The multiplier (η) controlling how far weights move opposite the gradient each step, typically warmed up from zero and then decayed.' },
  { term: 'LoRA', match: ['lora'], def: 'Low-rank adaptation. Pretrained weights stay frozen while a small weight update is learned as the product of two thin matrices.' },
  { term: 'KL divergence', match: ['kl divergence'], def: 'A measure of how much one probability distribution diverges from another, Σ p log (p / q), reaching zero only when both distributions match.' },
  { term: 'Momentum', match: ['momentum'], def: 'Updating weights along a running sum of past gradients rather than the current gradient alone so oscillations cancel out and consistent directions speed up.' },
  { term: 'Orchestrator', match: ['orchestrator'], def: 'In a multi-agent setup, the lead agent that breaks down a task, delegates pieces to worker agents and synthesizes their reports.' },
  { term: 'Patch embedding', match: ['patch embedding'], def: 'ViT’s counterpart to a token embedding table. Each 16 × 16 image patch is flattened and projected through a shared matrix, equivalent to a stride-16 convolution.' },
  { term: 'Online softmax', match: ['online softmax'], def: 'Computing exact softmax across chunks by tracking a running maximum and running denominator, rescaling prior sums whenever a larger maximum appears.' },
  { term: 'PagedAttention', match: ['pagedattention', 'block table', 'block tables'], def: 'vLLM’s KV-cache allocator. Memory is divided into fixed-size blocks assigned on demand and indexed via a per-request block table, much like virtual-memory pages.' },
  { term: 'Perplexity', match: ['perplexity'], def: 'e raised to the average next-token loss, roughly indicating how many equally likely choices the model weighs at each step. Lower is better.' },
  { term: 'Post-LN and pre-LN', match: ['pre-ln', 'post-ln'], def: 'Where LayerNorm sits in a block: after each residual addition (post-LN, 2017 Transformer) or on the branch input before each sub-layer (pre-LN, GPT-2 and later), which stabilizes training.' },
  { term: 'LayerNorm', match: ['layernorm'], def: 'Normalises each token vector to zero mean and unit variance, then applies a learned per-feature scale (γ) and shift (β).' },
  { term: 'Logit lens', match: ['logit lens'], def: 'Projecting an intermediate layer’s residual vector through the final LayerNorm and unembedding matrix to inspect what the model would predict if it stopped early.' },
  { term: 'Logits', match: ['logits', 'logit'], def: 'Raw, unnormalised scores produced for every token in the vocabulary before softmax turns them into probabilities.' },
  { term: 'Masked language modelling', match: ['masked language modelling', 'masked language model', 'mlm'], def: 'BERT’s pretraining objective: hide selected tokens in a sentence and predict them using context from both sides.' },
  { term: 'Mixture of experts (MoE)', match: ['mixture of experts', 'moe'], def: 'A layer containing many expert MLPs and a router. Because each token only activates a few experts, the model can hold far more total parameters than it computes per token.' },
  { term: 'Prefix caching', match: ['prefix caching'], def: 'Retaining the KV cache of shared prompt prefixes across requests so common headers like system prompts and tool definitions do not need to be recomputed.' },
  { term: 'RAG', match: ['retrieval-augmented', 'retrieval'], def: 'Retrieval-augmented generation. Relevant passages are retrieved from a corpus and inserted into the prompt so the model can ground its answer in them.' },
  { term: 'ReAct', match: ['react'], def: 'An agent prompting loop (Yao et al., 2022) where the model alternates between a written Thought, an Action naming a tool and an Observation containing the tool’s output.' },
  { term: 'Reasoning model', match: ['reasoning model', 'reasoning models'], def: 'A language model trained to generate an explicit chain of thought (often wrapped in <think>…</think> tags) before writing its final answer.' },
  { term: 'Reward model', match: ['reward model'], def: 'A network trained on preference pairs to score candidate answers higher when humans preferred them; RLHF then optimizes the language model to maximize that score.' },
  { term: 'RLHF', match: ['rlhf'], def: 'Reinforcement learning from human feedback. A reward model is first trained on human answer preferences, and the language model is then tuned with RL (often PPO) to produce high-scoring replies.' },
  { term: 'Router', match: ['router'], def: 'A small linear layer in an MoE block that scores every expert for each token; only the top-scoring experts run, weighted by a softmax over their scores.' },
  { term: 'Multi-head latent attention (MLA)', match: ['mla', 'multi-head latent attention'], def: 'DeepSeek’s attention mechanism, which compresses each token’s keys and values into a single compact latent vector for the KV cache and reconstructs per-head keys and values on the fly.' },
  { term: 'Linear attention', match: ['linear attention', 'linear layers', 'linear layer'], def: 'An attention variant that compresses past tokens into a fixed-size state instead of storing every key and value, keeping memory constant with sequence length (used alongside full attention in Qwen3.5 and Kimi K3).' },
  { term: 'Masked diffusion', match: ['masked diffusion'], def: 'Non-autoregressive text generation that starts from all [MASK] tokens and unmasks several positions per pass in any order using the model’s predicted distributions.' },
  { term: 'Hybrid attention', match: ['hybrid attention'], def: 'Mixing different attention mechanisms across layers so only a few layers cache every token while the rest use sliding windows, compressed blocks or fixed states, sharply slowing KV-cache growth.' },
  { term: 'Compressed attention', match: ['compressed attention', 'compressed layers', 'compressed layer'], def: 'DeepSeek-V4’s long-context attention, which keeps recent tokens verbatim while pooling older tokens into shared cache entries so memory grows by a fraction of an entry per token.' },
  { term: 'QK-Norm', match: ['qk-norm'], def: 'Normalising each head’s queries and keys before taking their dot product to stop attention logits from blowing up during training.' },
  { term: 'Sliding window attention', match: ['sliding window', 'sliding-window'], def: 'Attention restricted to a fixed number of recent tokens. Regardless of sequence length, a sliding-window layer never caches more keys and values than its window size.' },
  { term: 'Multi-token prediction', match: ['multi-token prediction'], def: 'Training a model to predict multiple future tokens from each position, providing a denser learning signal.' },
  { term: 'MLP', match: ['mlp'], def: 'Multi-layer perceptron: two matrix multiplications separated by a nonlinearity (such as GELU), applied independently to every token.' },
  { term: 'Scaling law', match: ['scaling law', 'scaling laws', 'power law'], def: 'The empirical pattern that language-model loss drops smoothly as a power law when parameter count, training data and compute scale up.' },
  { term: 'SFT', match: ['supervised fine-tuning', 'sft'], def: 'Supervised fine-tuning: continuing training on example dialogues while counting next-token loss only on the assistant’s replies.' },
  { term: 'MCP', match: ['mcp', 'model context protocol'], def: 'Model Context Protocol, a standard way for an AI host application to connect to external tool servers, discover their tools and invoke them after placing their schemas in the prompt.' },
  { term: 'Context engineering', match: ['context engineering'], def: 'Managing what enters a model’s prompt on every call: which instructions, tools, files and prior outputs to include, and what to prune or summarize as space runs short.' },
  { term: 'Compaction', match: ['compaction', 'compacted', 'compacts'], def: 'Freeing space in a long agent session by asking the model to summarize the conversation so far, then starting a fresh context from that summary.' },
  { term: 'Harness', match: ['harness', 'harnesses'], def: 'The control program wrapped around an agent model. It builds each prompt, runs tool calls, ends sessions and persists state such as progress files across sessions.' },
  { term: 'Skill', match: ['skill', 'skills'], def: 'A packaged folder of task instructions (and optionally helper scripts). Only its name and one-line summary stay in the prompt until a task loads the full text.' },
  { term: 'Stop string', match: ['stop string', 'stop strings'], def: 'A marker sequence that immediately halts generation when emitted, allowing an agent loop to take control and run a tool before the model fabricates a result.' },
  { term: 'Tool call', match: ['tool call', 'tool calls', 'tool calling'], def: 'Structured text (such as JSON with a function name and arguments) that a model emits to ask the host program to execute a function and return its output.' },
  { term: 'Vocabulary', match: ['vocabulary'], def: 'The fixed table of tokens a model recognises, set by the tokenizer before training, where every token maps to an ID and a row in the embedding matrix.' },
  { term: 'Weight decay', match: ['weight decay'], def: 'Shrinking each parameter by a small fraction on every optimizer step so weights stay modest unless the loss actively pushes them up.' },
  { term: 'x · W and W x', match: [], def: 'Two conventions for the same linear transform. Papers often treat vectors as columns (W x), whereas code and this site store one token per row (x · W, or x @ W).' },
  { term: 'Prefill and decode', match: ['prefill', 'decode step', 'decode steps'], def: 'The two stages of inference. Prefill processes the whole prompt in parallel to populate the KV cache, and each decode step then generates one new token.' },
  { term: 'Quantization', match: ['quantization', 'quantized', 'quantizes'], def: 'Storing weights or activations in lower-precision formats such as 8- or 4-bit integers with scaling factors, shrinking memory footprint and speeding up inference at a modest accuracy cost.' },
  { term: 'Query, key, value', match: [], def: 'The three vectors projected from each token for attention: what the token looks for (query), what it advertises (key) and what it contributes when attended to (value).' },
  { term: 'Residual stream', match: ['residual stream'], def: 'The per-token hidden vector carried from the first layer to the last. Every attention and MLP sub-layer reads from it and adds its output back in.' },
  { term: 'Relative position bias', match: ['relative position bias', 'relative position buckets'], def: 'T5’s positional scheme: each query–key offset falls into a distance bucket, and a learned per-head bias for that bucket is added directly to the attention score.' },
  { term: 'RMSNorm', match: ['rmsnorm'], def: 'LayerNorm without mean subtraction. It divides a vector by its root mean square and multiplies by a learned per-feature scale.' },
  { term: 'RNN', match: ['rnn', 'rnns', 'recurrent neural networks'], def: 'Recurrent neural network, which reads tokens sequentially while updating a hidden state h[t] = f(h[t−1], x[t]). Because every step depends on the last, training cannot parallelize across time.' },
  { term: 'RoPE', match: ['rope'], def: 'Rotary position embedding. Query and key pairs are rotated by position-dependent angles so their dot product depends only on the relative distance between tokens.' },
  { term: 'Speculative decoding', match: ['speculative decoding', 'draft model'], def: 'Using a small draft model to propose several tokens and a larger target model to verify them in one forward pass, keeping the matching prefix so the output matches the target distribution exactly.' },
  { term: 'SRAM and HBM', match: ['sram', 'hbm'], def: 'A GPU’s two memory tiers. SRAM is tiny and blazing fast right next to the compute cores, while HBM holds tens of gigabytes at lower bandwidth beside the chip.' },
  { term: 'Selective scan', match: ['selective scan', 'selectivity'], def: 'Mamba’s state-space update, where the step size Δ and matrices B and C depend on the current token so the model dynamically chooses what to remember or forget.' },
  { term: 'Self-consistency', match: ['self-consistency'], def: 'Sampling multiple chains of thought for the same question and taking a majority vote over their final answers (Wang et al., 2022).' },
  { term: 'Sentinel token', match: ['sentinel', 'sentinels', 'sentinel tokens'], def: 'A placeholder token (<extra_id_0>, <extra_id_1>, …) used in T5’s span corruption to mark each removed span; the decoder outputs each sentinel followed by the missing text.' },
  { term: 'Span corruption', match: ['span corruption'], def: 'T5’s pretraining objective: contiguous spans of input tokens are replaced by sentinel tokens, and the decoder reconstructs only the dropped spans.' },
  { term: 'Softmax', match: ['softmax'], def: 'A function that converts arbitrary scores into positive probabilities summing to 1 by exponentiating each score and dividing by their total.' },
  { term: 'State-space model (SSM)', match: ['state-space model', 'state-space', 'ssm'], def: 'A sequence layer that propagates a fixed-size state across tokens via h_t = Ā h_t−1 + B̄ x_t and reads outputs as y_t = C h_t, scaling linearly with sequence length.' },
  { term: 'SwiGLU', match: ['swiglu'], def: 'A gated MLP variant where one linear projection passes through SiLU and multiplies a second projection element by element.' },
  { term: 'Teacher forcing', match: ['teacher forcing'], def: 'Feeding the ground-truth previous tokens to the decoder during training instead of its own predictions so every position trains in parallel under the causal mask.' },
  { term: 'Test-time compute', match: ['test-time compute'], def: 'Extra computation spent during inference rather than training, such as longer chains of thought or multiple sampled answers, trading latency for higher accuracy without a larger model.' },
  { term: 'Zero-shot', match: ['zero-shot'], def: 'Solving a task without task-specific training examples, such as classifying images by matching them directly against class captions.' },
  { term: 'Vision Transformer (ViT)', match: ['vision transformer', 'vit'], def: 'A Transformer encoder whose input tokens are flattened image patches plus a [CLS] token used for classification.' },
  { term: 'WordPiece', match: ['wordpiece'], def: 'BERT’s subword tokenizer, which greedily splits words into the longest matching vocabulary pieces and prefixes continuation pieces with ##.' },
  { term: 'Temperature', match: ['temperature'], def: 'A divisor T applied to logits before softmax. Values below 1 sharpen probabilities, values above 1 flatten them, and T → 0 approaches greedy decoding.' },
  { term: 'Text to text', match: ['text in, text out', 'text-to-text'], def: 'T5’s unified interface where every task (translation, summarization or classification) maps an input string with a task prefix like “summarize:” to an output string.' },
  { term: 'Token', match: [], def: 'The unit of text a model processes (a word, subword, byte or punctuation mark), each mapped to a vocabulary ID.' },
  { term: 'Top-k and top-p', match: ['top-k', 'top-p'], def: 'Sampling filters that keep only the k highest-probability tokens or the smallest set whose cumulative probability reaches p before renormalising.' },
  { term: 'Training', match: [], def: 'Iteratively adjusting model weights over large corpora so the model assigns higher probability to each actual next token.' },
]

const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!)
/** Each term with its spellings and definition in the current language; longest spellings first in Chinese, where one term's name can contain another's. */
const patterns = new Map<string, { t: Term; def: string; re: RegExp; len: number }[]>()
function termPatterns() {
  let ps = patterns.get(lang)
  if (ps) return ps
  ps = TERMS.flatMap((t) => { const x = termText(t.term, t.def, t.match); return x.match.map((m) => ({ t, def: x.def, len: m.length, re: new RegExp(`(?<![\\w-])${m.replace(/[-]/g, '\\-')}(?![\\w-])`, 'gi') })) })
  if (lang !== 'en') ps.sort((a, b) => b.len - a.len)
  patterns.set(lang, ps)
  return ps
}
/** Whether index i of s falls inside a placeholder already inserted for another term. */
const inside = (s: string, i: number) => s.lastIndexOf('\u0000', i) > s.lastIndexOf('\u0002', i)

/** Mark the first mention of each glossary term in rich() HTML; tags are left untouched. */
export function withTerms(html: string): string {
  const done = new Set<Term>()
  return html.split(/(<[^>]+>)/).map((part) => {
    if (part.startsWith('<')) return part
    let out = part
    for (const { t, re } of termPatterns()) {
      if (done.has(t)) continue
      re.lastIndex = 0
      let m: RegExpExecArray | null
      while ((m = re.exec(out)) && inside(out, m.index)) { /* skip matches inside another term */ }
      if (!m) continue
      done.add(t)
      out = out.slice(0, m.index) + `\u0000${t.term}\u0001${m[0]}\u0002` + out.slice(m.index + m[0].length)
    }
    // placeholders keep one term from matching inside another's markup
    return out.replace(/\u0000([^\u0001]*)\u0001([^\u0002]*)\u0002/g, (_, term: string, text: string) => `<abbr class="term" title="${esc(termPatterns().find((p) => p.t.term === term)!.def)}">${text}</abbr>`)
  }).join('')
}
