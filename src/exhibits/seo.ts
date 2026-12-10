/*
 * What each page is called in search results, browser tabs and share cards: a title in the words people search for
 * (the site's name is added after it, except on the home page) and one sentence on what the page shows. main.ts sets
 * both as a page opens, through t(); the Chinese is in src/locales/zh/pages.ts; scripts/pages.mjs writes them into
 * every page file and fails when a live route has none. No imports, so Node can read it.
 */
export const SEO: Record<string, [title: string, description: string]> = {
  home: ['Token Trails: how a language model works, token by token', 'Animated, explorable walk-throughs of how language models work, with the numbers of real models: GPT-2’s forward pass, attention, training, serving and agents.'],
  start: ['How LLMs work: next-token prediction', 'Start here: what a Transformer language model does, a live GPT-2 next-token example, where GPT-2’s 124M parameters live, and how to read the animated pages.'],
  foundations: ['Dot product, matmul and softmax, visualized', 'The four pieces of math every Transformer page builds on, animated with small numbers: the dot product, the matrix product, softmax and a one-hot lookup.'],
  glossary: ['LLM glossary: Transformer terms in plain words', 'Plain-word definitions of over 100 terms behind language models, from attention, BPE and the KV cache to LoRA, DPO, RAG and mixture of experts.'],

  anatomy: ['How a Transformer works: GPT-2’s forward pass', 'Follow one prompt through GPT-2 small with its real activations: tokenizer, embeddings, attention and MLP in 12 blocks, then the next-token probabilities.'],
  'anatomy/tokenizer': ['Byte-level BPE tokenizer explained (GPT-2)', 'Type any text and watch GPT-2’s real byte-level BPE tokenize it: the pre-split, UTF-8 bytes, merges by rank from its 50,000 rules, token ids and decoding.'],
  'anatomy/embedding': ['Token and position embeddings, visualized', 'How GPT-2 turns token ids into vectors: a one-hot row times the embedding matrix is a lookup, plus a learned position vector, into the residual stream.'],
  'anatomy/layernorm': ['LayerNorm and the residual stream, visualized', 'The pre-LN residual stream every block adds to, and LayerNorm step by step: subtract the mean, divide by the spread, then scale and shift.'],
  'anatomy/attention': ['Self-attention explained: Q, K, V, softmax', 'Causal self-attention animated cell by cell: Q, K and V projections, QKᵀ scores, scaling, the causal mask, softmax, the weighted sum and output.'],
  'anatomy/mlp': ['Transformer MLP explained: up, GELU, down', 'GPT-2’s feed-forward layer as matrix products: the up-projection from 768 to 3,072, the GELU, the down-projection back and the residual add.'],
  'anatomy/unembed': ['Logits, temperature and sampling, explained', 'How a language model picks the next token, on a real GPT-2 run: final LayerNorm, logits, temperature, softmax, greedy, top-k and top-p sampling.'],

  'models': ['LLM architectures compared: 38 open models', 'The architectures of 38 open LLMs from GPT-2 to 2026, read from their checkpoints: layers, attention kinds, heads, experts, parameters and KV cache.'],
  'lineage/compare': ['LLM architectures compared: 38 open models', 'The architectures of 38 open LLMs from GPT-2 to 2026, read from their checkpoints: layers, attention kinds, heads, experts, parameters and KV cache.'],
  'lineage/transformer-2017': ['Attention Is All You Need: the 2017 Transformer', 'The original encoder–decoder Transformer next to GPT-2: why attention replaced RNNs, a toy translation, cross-attention, post-LN and sinusoidal positions.'],
  'lineage/llama': ['LLaMA vs GPT-2: RoPE, RMSNorm, SwiGLU and GQA', 'What LLaMA 3 changed in GPT-2’s block, with LLaMA 3 8B’s real sizes: rotary position embeddings (RoPE), RMSNorm, the SwiGLU MLP and grouped-query attention.'],
  'lineage/mixtral': ['Mixture of experts explained, with Mixtral', 'Mixtral 8x7B’s mixture of experts in place of the MLP: the router, two experts per token, dispatch and combine, active parameters and load balancing.'],
  'lineage/deepseek': ['DeepSeek-V3 explained: MLA and DeepSeekMoE', 'DeepSeek-V3 against GPT-2: multi-head latent attention (MLA) and its KV cache next to MHA, GQA and MQA, shared and routed experts, bias balancing.'],
  'lineage/bert': ['BERT vs GPT-2: bidirectional vs causal', 'BERT-base has GPT-2 small’s shape but reads both ways: real attention heads, WordPiece pairs, real masked-word predictions and the [CLS] classifier.'],
  'lineage/t5': ['T5 text-to-text model explained', 'T5-small, an encoder–decoder, next to GPT-2: real text-to-text answers, span corruption, relative position buckets and the position biases each head learned.'],
  'lineage/vit': ['Vision Transformer (ViT) explained', 'ViT-B/16 next to GPT-2: an image cut into 16 × 16 patches, the patch embedding and its real filters, learned 2D positions and the [CLS] label.'],
  'lineage/clip': ['CLIP explained: images and text in one space', 'CLIP ViT-B/32 with real embeddings: two encoders, one shared space and its modality gap, the contrastive matrix and loss, and zero-shot classification.'],
  'lineage/dit': ['Diffusion Transformer (DiT) explained', 'DiT-XL/2 next to GPT-2: noising on DiT’s real schedule, latent patches as tokens, adaLN-Zero with real gates and scales, and a 250-step sampling run.'],
  'lineage/hybrid': ['Hybrid attention: how LLMs reach 1M tokens', 'Why 1M-token LLMs mix full, sliding-window, compressed and linear attention: the real layer maps and KV caches of Gemma 4, Qwen3.5, DeepSeek-V4 and Kimi K3.'],
  'lineage/text-diffusion': ['Diffusion language models (MDLM) explained', 'How a diffusion language model writes text from [MASK] tokens, a few at a time in any order: a real MDLM run next to GPT-2, its training and sampler.'],
  'lineage/mamba': ['Mamba vs Transformer: selective state spaces', 'Mamba-130m next to GPT-2 small: one mixer per block, a fixed-size state instead of a KV cache, the selective scan, and real Δ and next-token guesses.'],

  'training/loss': ['Next-token loss: cross-entropy, visualized', 'How a language model is scored in training, on a real GPT-2 run: every position predicts the next token, the loss is −log p, the gradient p − y.'],
  'training/backprop': ['Backpropagation through GPT-2, visualized', 'The chain rule from the loss back to all of GPT-2 small’s weights, with real gradients: dW = Xᵀ · dY, the causal mask backwards, finite-difference checks.'],
  'training/optimizer': ['SGD, Adam, AdamW and Muon, visualized', 'Optimizers with real arithmetic: gradient descent, momentum, Adam and AdamW on a toy valley, Muon on a GPT-2 gradient, warmup and cosine decay.'],
  'training/tokenizer': ['How a BPE tokenizer is trained, step by step', 'Byte-pair encoding trained live on this site’s glossary: start from bytes, count pairs, merge the most frequent, repeat, and compare with GPT-2’s merges.'],
  'training/scaling': ['Scaling laws and Chinchilla, visualized', 'GPT-2 small, medium and large on unseen text with a power-law fit; the Chinchilla fit L(N, D), isoFLOP curves and compute-optimal model sizes.'],
  'training/sft': ['Instruction tuning (SFT), visualized', 'Supervised fine-tuning with Qwen3-1.7B-Base and Qwen3-1.7B: the chat template as tokens, a loss on the answer only, and what the tuned model learns to say.'],
  'training/dpo': ['RLHF and DPO explained, with a real GPT-2 run', 'Learning from preferences: a reward model and the RL loop on GPT-2’s real next-token probabilities, then DPO, and a real DPO run on GPT-2.'],
  'training/distill': ['Knowledge distillation, visualized', 'A small LLM learning from a big one: soft targets, temperature and KL loss, GPT-2 small teaching distilgpt2, and how Gemma 2, Qwen3 and R1-Distill were made.'],
  'training/lora': ['LoRA explained: low-rank adapters, visualized', 'LoRA fine-tuning: a frozen W plus A · B, how few weights train, a real rank-4 run on GPT-2 against full fine-tuning, and how low-rank real updates are.'],

  'serving/kv-cache': ['KV cache explained: prefill vs decode', 'Why language models cache keys and values: the cost with and without a cache, prefill, a real GPT-2 decode step, cache sizes, and memory-bound decoding.'],
  'serving/flashattention': ['FlashAttention and online softmax explained', 'How FlashAttention computes exact attention in on-chip SRAM: standard attention’s HBM round trips, the online softmax, the tiled loop and the memory saved.'],
  'serving/pagedattention': ['PagedAttention and vLLM explained', 'The KV cache in fixed-size blocks, as in vLLM: reservations against blocks on demand, block tables, attention across blocks, copy-on-write and bigger batches.'],
  'serving/continuous-batching': ['Continuous batching for LLM serving explained', 'Why LLM servers batch, and how continuous batching beats static batching: a toy scheduler’s timelines, waiting time, latency, throughput and chunked prefill.'],
  'serving/speculative-decoding': ['Speculative decoding explained: a real run', 'A real run of distilgpt2 drafting tokens for GPT-2 small to check in one pass: one round, a whole run, the min(1, p/q) acceptance rule, and the speed-up.'],
  'serving/prefix-caching': ['Prefix caching (KV cache reuse) explained', 'Prefix caching on real Qwen3-1.7B prompts: the KV cache in hashed blocks of 16 tokens, why one early token breaks the match, and an agent’s calls reusing one prompt.'],
  'serving/structured-output': ['Structured output and constrained decoding explained', 'JSON from an LLM by constrained decoding, with real GPT-2 and Qwen3-1.7B runs: a schema as an automaton, the vocabulary mask at each step, and valid but wrong.'],
  'serving/quantization': ['LLM quantization explained: int8 and int4', 'Quantizing the real GPT-2 to 8 and 4 bits: number formats, absmax rounding, scales per tensor, channel or group, activation outliers and what it costs.'],

  'agents/in-context': ['In-context learning explained, with GPT-2', 'How a prompt programs a model whose weights stay fixed: GPT-2 small with 0 to 3 examples, one question read as three tasks, and the copying head.'],
  'agents/reasoning': ['Reasoning models explained: a real trace', 'A real Qwen3-1.7B run with thinking off and on: a wrong instant answer, the thought token by token, budget forcing, what thinking costs, and how it is trained.'],
  'agents/react': ['The ReAct agent loop explained: a real run', 'A real Qwen3-1.7B agent run step by step: the ReAct prompt, Thought and Action, stopping at Observation to run the tool, and the growing context.'],
  'agents/tool-calling': ['LLM tool calling explained: a real run', 'How a model calls tools, in Qwen3-1.7B’s own format: JSON schemas in the prompt, the tool call it writes, checking and running it, and constrained decoding.'],
  'agents/rag': ['RAG explained: embed, retrieve, read', 'Retrieval-augmented generation over this site’s glossary: MiniLM embeddings, cosine ranking, the assembled prompt, and answers with and without retrieval.'],
  'agents/mcp': ['MCP and agent Skills explained: a real run', 'How agents get tools from MCP servers and load Skills on demand: tools/list into the prompt, the tokens it costs, and a real Qwen3-1.7B run.'],
  'agents/context': ['Context engineering for agents explained: a real run', 'What fills an agent’s context and how to make room: tool results, clearing old ones, and compaction into a summary. A real Qwen3-1.7B run.'],
  'agents/harness': ['Long-running agent harness explained: a real run', 'How long-running agents work across sessions: a progress file, a fresh context each session, a checker that refuses wrong results. A real Qwen3-1.7B run.'],
  'agents/multi-agent': ['Multi-agent handoffs explained: a real run', 'A real Qwen3-1.7B multi-agent run: one agent alone, an orchestrator handing work to workers with empty contexts, a parallel timeline and the token cost.'],
}
