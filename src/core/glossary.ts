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
  { term: 'adaLN-Zero', match: ['adaln-zero', 'adaln'], def: 'DiT’s conditioning: the timestep and class set each block’s LayerNorm scale and shift and a gate on each sub-layer’s output; the gates start at zero, so blocks start as the identity.' },
  { term: 'Adam', match: ['adam', 'adamw'], def: 'The standard optimizer for Transformers: it keeps a running mean of each weight’s gradient (m) and of its square (v), and steps by m / √v, so every weight moves at a similar pace. AdamW adds weight decay separately.' },
  { term: 'Agent', match: ['agent loop', 'agents'], def: 'A program that runs a language model in a loop: the model chooses actions such as tool calls, the program carries them out and feeds the results back, until the task is done.' },
  { term: 'Attention', match: [], def: 'Lets each position mix in information from itself and earlier positions, weighted by how well its query matches their keys.' },
  { term: 'Attention head', match: [], def: 'One of several attention computations run side by side, each on its own slice of the vector (64 of 768 numbers in GPT-2), free to track a different relation.' },
  { term: 'Attention sink', match: ['attention sink'], def: 'Many heads park spare attention on the first token, whose value adds almost nothing; the overview colours treat that attention as a no-op. gpt-oss gives each head a learned sink instead: an extra score that can take attention without any token.' },
  { term: 'Active parameters', match: ['active parameters'], def: 'The weights one token actually runs through. In a mixture of experts that is far fewer than the model stores: the experts a token is not sent to sit in memory unused.' },
  { term: 'Backpropagation', match: ['backpropagation', 'backward pass'], def: 'Computing the gradient of the loss for every weight at once, by applying the chain rule layer by layer from the output back to the input.' },
  { term: 'Base model', match: ['base model'], def: 'A model after pretraining only: it continues text in the style of its training data and has not been tuned to follow instructions.' },
  { term: 'BPE', match: ['bpe'], def: 'Byte-pair encoding: a tokenizer that starts from bytes and repeatedly merges the most frequent adjacent pair seen in training text. GPT-2 learned 50,000 merges this way.' },
  { term: 'Budget forcing', match: ['budget forcing'], def: 'Controlling from outside how long a reasoning model thinks: cutting its thought at a token budget and closing it so that it answers, or, in s1 (Muennighoff et al., 2025), appending “Wait” to make it go on.' },
  { term: 'Causal mask', match: ['causal mask'], def: 'Hides later positions from each position, so the model cannot peek at the tokens it is learning to predict.' },
  { term: 'Chain rule', match: ['chain rule'], def: 'If y depends on x and the loss depends on y, the loss’s slope with respect to x is its slope with respect to y times y’s slope with respect to x.' },
  { term: 'Chain of thought', match: ['chain of thought', 'chain-of-thought', 'chains of thought'], def: 'Intermediate steps a model writes before its answer, so the answer is predicted from them as well as from the question. It can be asked for in the prompt or trained in.' },
  { term: 'Chat template', match: ['chat template'], def: 'The text format a chat model was tuned on: special tokens such as <|im_start|> open each message and name who wrote it, and the model’s turn begins where the template stops.' },
  { term: 'Chunked prefill', match: ['chunked prefill'], def: 'Splitting a long prompt’s prefill into pieces that ride along with other requests’ decode steps, so no single step becomes slow.' },
  { term: 'Classifier-free guidance', match: ['classifier-free guidance'], def: 'At sampling time, running a diffusion model with and without the condition and moving further in the direction the condition adds, for images that match it more strongly.' },
  { term: 'Compute-bound and memory-bound', match: ['compute-bound', 'memory-bound'], def: 'Whether a GPU step is limited by how fast it can do arithmetic or by how fast it can read memory; a step doing few operations per byte read (like decoding one token) waits on memory.' },
  { term: 'Compute-optimal', match: ['compute-optimal'], def: 'The split of a fixed training budget between model size and training tokens that gives the lowest loss; about 20 tokens per parameter by the Chinchilla fit.' },
  { term: 'Constrained decoding', match: ['constrained decoding'], def: 'Masking, at each step, every token that would break a required format (a JSON grammar, a list of tool names) before the next token is chosen, so the output always fits the format.' },
  { term: 'Continuous batching', match: ['continuous batching', 'iteration-level'], def: 'Rescheduling a serving batch after every decode step: finished requests leave at once and waiting ones take their place, instead of waiting for the whole batch to finish.' },
  { term: 'Contrastive learning', match: ['contrastive'], def: 'Training by comparison: matching pairs (an image and its caption) are pulled together and every mismatched pair in the batch is pushed apart.' },
  { term: 'Copy-on-write', match: ['copy-on-write'], def: 'Sharing memory between users until one of them writes to it; only then is a private copy made.' },
  { term: 'Cosine similarity', match: ['cosine similarity', 'cosine'], def: 'How closely two vectors point the same way: their dot product divided by both lengths, from −1 to 1. For vectors of length 1 it is just the dot product.' },
  { term: 'Cross-attention', match: ['cross-attention'], def: 'Attention whose queries come from one sequence and keys and values from another: in a translation model, the decoder (target) reads the encoder’s output (source).' },
  { term: 'DPO', match: ['dpo'], def: 'Direct preference optimization: tuning a model on pairs of preferred and rejected answers with one loss that raises the preferred answer’s probability relative to a frozen reference model and lowers the other’s.' },
  { term: 'Distillation', match: ['distillation', 'distilled'], def: 'Training a smaller student model to imitate a larger teacher: on the teacher’s answers, or on the teacher’s next-token probabilities, also for text the student wrote itself (on-policy).' },
  { term: 'Embedding model', match: ['embedding model'], def: 'A model that turns a whole text into one vector, trained so that texts with related meanings get vectors pointing in similar directions.' },
  { term: 'Encoder and decoder', match: ['encoder', 'decoder'], def: 'In the 2017 Transformer, the encoder reads the whole source sentence at once; the decoder writes the output one token at a time, under a causal mask, reading the encoder’s output through cross-attention.' },
  { term: 'Decoder-only', match: ['decoder-only'], def: 'A Transformer that reads left to right under a causal mask and predicts the next token. GPT-2 and LLaMA are decoder-only.' },
  { term: 'Encoder-only', match: ['encoder-only'], def: 'A Transformer with no causal mask that reads a whole text at once and outputs a vector per token, for understanding rather than generating text. BERT is encoder-only.' },
  { term: 'Diffusion model', match: ['diffusion'], def: 'A model trained to remove noise from data; generating means starting from pure noise and denoising step by step.' },
  { term: 'Embedding', match: ['embedding matrix'], def: 'A learned vector of numbers (768 in GPT-2) that stands for a token or a position; tokens used in similar ways end up with similar vectors.' },
  { term: 'Few-shot prompting', match: ['few-shot'], def: 'Putting a few worked examples of a task in the prompt before the real question, so the model continues the pattern.' },
  { term: 'Finite difference', match: ['finite difference', 'finite differences'], def: 'Estimating a slope by moving an input a tiny step each way and dividing the change in output by the step; slow, but a good check.' },
  { term: 'FlashAttention', match: ['flashattention'], def: 'An exact attention kernel that works through tiles of queries, keys and values in the GPU’s on-chip SRAM, with an online softmax, so the N × N score matrix is never written to HBM.' },
  { term: 'FLOPs', match: ['flops'], def: 'Floating-point operations. One multiply-add counts as two.' },
  { term: 'Fine-tuning', match: ['fine-tuned', 'fine-tuning'], def: 'Training a pretrained model a little further, on a smaller dataset for one task, usually with a small new output layer on top.' },
  { term: 'GELU', match: ['gelu'], def: 'A smooth nonlinearity: large positive inputs pass almost unchanged, small ones are damped and negative ones are pushed close to 0.' },
  { term: 'GEMM', match: ['gemm'], def: 'General matrix multiply, C = A · B: the operation almost all of a Transformer’s compute goes into.' },
  { term: 'GQA', match: ['gqa'], def: 'Grouped-query attention: several query heads share one key/value head, which shrinks the KV cache.' },
  { term: 'GRPO', match: ['grpo'], def: 'Group relative policy optimization, a reinforcement-learning method: sample a group of answers to one question, score each (for example with a checker of the final answer), and raise the probability of those that scored above the group’s average. It needs no separate value model.' },
  { term: 'Gradient', match: ['gradient', 'gradients'], def: 'For every weight, how fast the loss changes as that weight changes. Training moves each weight a little against its gradient.' },
  { term: 'Greedy decoding', match: ['greedy'], def: 'Always picking the most likely next token.' },
  { term: 'Handoff', match: ['handoff', 'handoffs', 'hands off'], def: 'Passing a piece of work, or the whole conversation, from one agent to another, usually by a tool call; the receiving agent sees only what is passed to it.' },
  { term: 'In-context learning', match: ['in-context learning'], def: 'A model doing a task it is shown in its prompt, by examples or instructions, with no change to its weights.' },
  { term: 'Induction head', match: ['induction head'], def: 'A head that finds an earlier copy of the current token and attends to the token that came after it, so a repeated pattern can be continued.' },
  { term: 'Instruction tuning', match: ['instruction-tuned', 'instruction tuning'], def: 'Fine-tuning a pretrained model on instructions paired with good answers, written in a chat template, so that it answers requests instead of continuing the text.' },
  { term: 'JSON Schema', match: ['json schema', 'json schemas'], def: 'A standard way to describe the shape of JSON data: its fields, their types and which are required. Tool definitions use it for their parameters.' },
  { term: 'KV cache', match: ['kv cache'], def: 'While generating, the keys and values of past tokens are stored so each new token only computes its own. It grows with every token and every layer.' },
  { term: 'BatchNorm', match: [], def: 'Normalises each feature across the examples in a batch (common in vision). Transformers use LayerNorm instead, which normalises each token on its own.' },
  { term: 'Learning rate', match: ['learning rate', 'step size'], def: 'How far each training step moves the weights against the gradient (η). It is usually warmed up from zero, then decayed.' },
  { term: 'LoRA', match: ['lora'], def: 'Low-rank adaptation: fine-tuning by keeping the weights frozen and learning a small change to them as the product of two thin matrices.' },
  { term: 'KL divergence', match: ['kl divergence'], def: 'A measure of how far one probability distribution is from another, Σ p log (p / q); zero only when the two are equal.' },
  { term: 'Momentum', match: ['momentum'], def: 'Stepping along a running sum of past gradients instead of the latest one alone, so oscillations cancel and consistent directions build up speed.' },
  { term: 'Orchestrator', match: ['orchestrator'], def: 'In a multi-agent system, the agent that splits a task, hands the pieces to worker agents and combines what they report.' },
  { term: 'Patch embedding', match: ['patch embedding'], def: 'ViT’s replacement for a vocabulary lookup: each 16 × 16 image patch is flattened and multiplied by one shared matrix, the same as a convolution with a 16 × 16 kernel and stride 16.' },
  { term: 'Online softmax', match: ['online softmax'], def: 'Computing a softmax in chunks with a running maximum and a running sum, rescaling earlier terms when the maximum grows; the result equals the ordinary softmax.' },
  { term: 'PagedAttention', match: ['pagedattention', 'block table', 'block tables'], def: 'vLLM’s way of storing the KV cache: in fixed-size blocks handed out on demand and found through a per-request block table, like virtual-memory pages.' },
  { term: 'Perplexity', match: ['perplexity'], def: 'e raised to the average next-token loss: roughly, how many tokens the model is choosing between at each step. Lower is better.' },
  { term: 'Post-LN and pre-LN', match: ['pre-ln', 'post-ln'], def: 'Where LayerNorm sits: after each residual add (post-LN, the 2017 Transformer) or on the copy each sub-layer reads (pre-LN, GPT-2 and later), which trains more stably.' },
  { term: 'LayerNorm', match: ['layernorm'], def: 'Rescales each token’s vector to mean 0 and spread 1, then applies a learned scale (γ) and shift (β) per feature.' },
  { term: 'Logit lens', match: ['logit lens'], def: 'Reading a middle layer through the final LayerNorm and the unembedding, to see what the model would predict if it stopped there.' },
  { term: 'Logits', match: ['logits', 'logit'], def: 'Raw, unnormalised scores, one per vocabulary token; softmax turns them into probabilities.' },
  { term: 'Masked language modelling', match: ['masked language modelling', 'masked language model', 'mlm'], def: 'BERT’s training task: some tokens are hidden and the model predicts them from the words on both sides.' },
  { term: 'Mixture of experts (MoE)', match: ['mixture of experts', 'moe'], def: 'A layer with several expert MLPs and a router; each token runs through only the few experts the router picks, so the model can store many more parameters than it uses per token.' },
  { term: 'Prefix caching', match: ['prefix caching'], def: 'Keeping the KV cache of a prompt’s beginning between requests, so a long shared start such as a system prompt is not processed again.' },
  { term: 'RAG', match: ['retrieval-augmented', 'retrieval'], def: 'Retrieval-augmented generation: find the passages most related to a question in a document collection and put them in the prompt, so the model answers from them.' },
  { term: 'ReAct', match: ['react'], def: 'A prompt format for agents (Yao et al., 2022): the model alternates a written Thought, an Action that names a tool, and an Observation holding the tool’s result.' },
  { term: 'Reasoning model', match: ['reasoning model', 'reasoning models'], def: 'A language model trained to write a chain of thought, between markers such as <think> and </think>, before it answers. The thought is ordinary generated text that the answer is then predicted from.' },
  { term: 'Reward model', match: ['reward model'], def: 'A model trained on preference pairs to give each answer a score, higher for the answers people preferred; RLHF then tunes the language model to raise that score.' },
  { term: 'RLHF', match: ['rlhf'], def: 'Reinforcement learning from human feedback: train a reward model on people’s preferences between answers, then tune the language model with reinforcement learning (usually PPO) to write answers it scores highly.' },
  { term: 'Router', match: ['router'], def: 'In a mixture of experts, a small matrix that scores every expert for a token; the top-scoring experts run, weighted by a softmax over their scores.' },
  { term: 'Multi-head latent attention (MLA)', match: ['mla', 'multi-head latent attention'], def: 'DeepSeek’s attention: each token’s keys and values are compressed into one small latent vector, which is all the KV cache stores; every head’s keys and values are rebuilt from it.' },
  { term: 'Linear attention', match: ['linear attention', 'linear layers', 'linear layer'], def: 'An attention layer that folds the past into a fixed-size state instead of keeping every key and value, so its memory does not grow with the text; Qwen3.5 and Kimi K3 mix it with full attention.' },
  { term: 'Masked diffusion', match: ['masked diffusion'], def: 'A way to generate text without going left to right: start from a sequence of [MASK] tokens and, over a few passes, replace masks with tokens sampled from the model’s guesses, several per pass and in any order.' },
  { term: 'Hybrid attention', match: ['hybrid attention'], def: 'A model whose layers do not all attend the same way: a few keep every token, the rest keep a window, pooled entries or a fixed state, so the KV cache grows more slowly than layers × tokens.' },
  { term: 'Compressed attention', match: ['compressed attention', 'compressed layers', 'compressed layer'], def: 'DeepSeek-V4’s attention: the last tokens are kept as they are, and older ones are pooled, several tokens into one cached entry, so the KV cache grows by a fraction of an entry per token.' },
  { term: 'QK-Norm', match: ['qk-norm'], def: 'Normalising each head’s queries and keys before their dot product, which keeps attention scores from growing too large during training.' },
  { term: 'Sliding window attention', match: ['sliding window', 'sliding-window'], def: 'Attention that only looks back a fixed number of tokens, the window; such a layer keeps at most that many keys and values, however long the text.' },
  { term: 'Multi-token prediction', match: ['multi-token prediction'], def: 'Training a model to also predict tokens further ahead (the one after next), as an extra, denser training signal.' },
  { term: 'MLP', match: ['mlp'], def: 'Multi-layer perceptron: two matrix products with a nonlinearity (GELU) between them, applied to each token on its own.' },
  { term: 'Scaling law', match: ['scaling law', 'scaling laws', 'power law'], def: 'The observation that a model’s loss falls smoothly and predictably, as a power law, as its parameters, training data and compute grow.' },
  { term: 'SFT', match: ['supervised fine-tuning', 'sft'], def: 'Supervised fine-tuning: training a pretrained model further on example conversations, with the next-token loss counted only on the answers.' },
  { term: 'MCP', match: ['mcp', 'model context protocol'], def: 'The Model Context Protocol: one way for an app running a model (the host) to connect to separate programs (servers), list the tools they offer and call them. The host turns the tools into schemas in the model’s prompt.' },
  { term: 'Context engineering', match: ['context engineering'], def: 'Choosing what goes into a model’s context at each call: which instructions, tools, files and earlier results, and what to drop or summarize as the context fills.' },
  { term: 'Compaction', match: ['compaction', 'compacted', 'compacts'], def: 'Making room in a long context by having the model summarize it, then continuing in a fresh context that starts from the summary.' },
  { term: 'Harness', match: ['harness', 'harnesses'], def: 'The program around a model that runs an agent: it builds each context, runs the tool calls, decides when a session ends and keeps the state, such as a progress file, between sessions.' },
  { term: 'Skill', match: ['skill', 'skills'], def: 'A folder of instructions (and sometimes scripts) for one kind of task. Only its name and a short description sit in the model’s context; the full text is loaded when a task needs it.' },
  { term: 'Stop string', match: ['stop string', 'stop strings'], def: 'Text that ends generation as soon as the model writes it; an agent loop uses one to take control back before the model makes up a tool’s result.' },
  { term: 'Tool call', match: ['tool call', 'tool calls', 'tool calling'], def: 'Text a model writes to ask the surrounding program to run a function, such as JSON with a name and arguments; the program runs it and puts the result back in the context.' },
  { term: 'Vocabulary', match: ['vocabulary'], def: 'The fixed set of tokens a model knows, each with an id and its own row in the embedding matrix; set by the tokenizer before training.' },
  { term: 'Weight decay', match: ['weight decay'], def: 'Shrinking every weight by a small fraction each training step, which keeps weights small unless the loss needs them large.' },
  { term: 'x · W and W x', match: [], def: 'Two ways to write the same product. Papers often write W x (a column vector); code and this site write x · W (x @ W), with one row per token.' },
  { term: 'Prefill and decode', match: ['prefill', 'decode step', 'decode steps'], def: 'The two phases of generation: prefill runs the whole prompt in one pass and fills the KV cache; each decode step then runs a single new token.' },
  { term: 'Quantization', match: ['quantization', 'quantized', 'quantizes'], def: 'Storing numbers in fewer bits, for example weights as 8- or 4-bit integers with a scale, to make a model smaller and faster to serve at a small cost in accuracy.' },
  { term: 'Query, key, value', match: [], def: 'Three vectors made from each token for attention: what it is looking for, what it offers, and what it passes on when chosen.' },
  { term: 'Residual stream', match: ['residual stream'], def: 'The per-token vector that runs through the whole model. Every layer reads it and adds its output back instead of replacing it.' },
  { term: 'Relative position bias', match: ['relative position bias', 'relative position buckets'], def: 'T5’s way of giving attention a sense of order: each query–key pair is sorted by distance into a bucket, and a learned number per bucket and head is added to its score.' },
  { term: 'RMSNorm', match: ['rmsnorm'], def: 'LayerNorm without the mean: divides by the root mean square, then applies a learned scale.' },
  { term: 'RNN', match: ['rnn', 'rnns', 'recurrent neural networks'], def: 'Recurrent neural network: reads a sequence one token at a time, updating a hidden state h[t] = f(h[t−1], x[t]). Each step waits for the previous one, so the steps cannot run in parallel.' },
  { term: 'RoPE', match: ['rope'], def: 'Rotary position embedding: query and key pairs are rotated by angles that grow with position, so the position part of a score depends only on the offset between tokens.' },
  { term: 'Speculative decoding', match: ['speculative decoding', 'draft model'], def: 'Generating with a small draft model that guesses several tokens and a large model that checks them all in one pass, keeping the agreeing prefix; the output is the same as the large model’s.' },
  { term: 'SRAM and HBM', match: ['sram', 'hbm'], def: 'A GPU’s two main memories: SRAM is small and very fast, on the chip beside the arithmetic units; HBM is large (tens of GB) and slower, next to the chip.' },
  { term: 'Selective scan', match: ['selective scan', 'selectivity'], def: 'Mamba’s state-space step, in which the step size Δ and the matrices B and C depend on the current token, so the model chooses per token what to write into its state and what to keep.' },
  { term: 'Self-consistency', match: ['self-consistency'], def: 'Sampling several chains of thought for the same question and answering with the most common final answer, a majority vote (Wang et al., 2022).' },
  { term: 'Sentinel token', match: ['sentinel', 'sentinels', 'sentinel tokens'], def: 'In T5’s span corruption, a placeholder token (<extra_id_0>, <extra_id_1>, …) that marks where a span was dropped; the target lists each sentinel followed by its span.' },
  { term: 'Span corruption', match: ['span corruption'], def: 'T5’s pretraining task: spans of the input are replaced by sentinel tokens, and the model writes out only the dropped spans.' },
  { term: 'Softmax', match: ['softmax'], def: 'Turns a list of scores into positive weights that sum to 1: the exp of each score divided by the sum of all the exps.' },
  { term: 'State-space model (SSM)', match: ['state-space model', 'state-space', 'ssm'], def: 'A sequence layer that carries a fixed-size state from token to token, h_t = Ā h_t−1 + B̄ x_t, and reads its output from it, y_t = C h_t. Work grows linearly with length.' },
  { term: 'SwiGLU', match: ['swiglu'], def: 'An MLP in which one projection, passed through SiLU, gates another element by element.' },
  { term: 'Teacher forcing', match: ['teacher forcing'], def: 'In training, the decoder is fed the correct previous tokens rather than its own guesses, so every position can be trained at once under the causal mask.' },
  { term: 'Test-time compute', match: ['test-time compute'], def: 'Computation spent when a model is used rather than trained, such as a longer chain of thought or several sampled answers; spending more of it can buy accuracy without a bigger model.' },
  { term: 'Zero-shot', match: ['zero-shot'], def: 'Doing a task without any training examples for it, such as classifying images by comparing them with a caption written for each class.' },
  { term: 'Vision Transformer (ViT)', match: ['vision transformer', 'vit'], def: 'A Transformer encoder whose tokens are image patches plus a [CLS] token; the [CLS] output is classified.' },
  { term: 'WordPiece', match: ['wordpiece'], def: 'BERT’s tokenizer: words are split greedily into the longest pieces in its vocabulary; ## marks a piece that continues a word.' },
  { term: 'Temperature', match: ['temperature'], def: 'Logits are divided by T before softmax: below 1 sharpens the distribution, above 1 flattens it, and T → 0 becomes greedy.' },
  { term: 'Text to text', match: ['text in, text out', 'text-to-text'], def: 'T5’s framing: every task, from translation to classification, is a string in and a string out, named by a prefix such as “summarize:”.' },
  { term: 'Token', match: [], def: 'A piece of text the model reads as one unit (a word, part of a word, a byte or punctuation), each with an id in the vocabulary.' },
  { term: 'Top-k and top-p', match: ['top-k', 'top-p'], def: 'Sampling that first keeps only the k likeliest tokens, or the smallest set whose probabilities add up to p, then renormalises.' },
  { term: 'Training', match: [], def: 'Adjusting every weight, over many steps, so the model gives a higher probability to the actual next token across a large body of text.' },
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
