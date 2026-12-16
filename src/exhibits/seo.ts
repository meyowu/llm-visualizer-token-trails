/*
 * What each page is called in search results, browser tabs and share cards: a title in the words people search for
 * (the site's name is added after it, except on the home page) and one sentence on what the page shows. main.ts sets
 * both as a page opens, through t(); the Chinese is in src/locales/zh/pages.ts; scripts/pages.mjs writes them into
 * every page file and fails when a live route has none. No imports, so Node can read it.
 */
export const SEO: Record<string, [title: string, description: string]> = {
  home: ['Token Trails · How language models work', 'What comes after “The cat sat on the”? Follow the prompt through GPT-2, then see how language models train, generate text and use tools.'],
  explore: ['Explore language models', 'Explore animated explanations of model internals, architectures, training, serving and agents.'],
  start: ['How LLMs work: next-token prediction', 'Choose a prompt and compare GPT-2’s guesses for the next token. See how its 124M parameters split across embeddings, attention and MLPs.'],
  foundations: ['Dot products, matrix multiplication and softmax', 'Multiply a row by a column, turn scores into probabilities with softmax and see why a one-hot vector selects a single row.'],
  glossary: ['Language model glossary', 'Look up over 100 terms used in the diagrams, including BPE, attention, KV cache, LoRA and RAG.'],

  anatomy: ['How a Transformer works: GPT-2’s forward pass', 'Trace a prompt through GPT-2 small’s 12 blocks. The colours show how attention mixes information across tokens before GPT-2 predicts what comes next.'],
  'anatomy/tokenizer': ['How GPT-2 splits text with byte-level BPE', 'Enter text to see its UTF-8 bytes, which pairs GPT-2 merges first and how the resulting token IDs decode back to text.'],
  'anatomy/embedding': ['Token and position embeddings in GPT-2', 'A token ID selects one row of GPT-2’s embedding matrix. Adding a position vector gives the first block its input.'],
  'anatomy/layernorm': ['LayerNorm and the residual stream in GPT-2', 'See how LayerNorm shifts and scales a vector on a number line, where GPT-2 adds the residual and how RMSNorm differs.'],
  'anatomy/attention': ['How self-attention combines queries, keys and values', 'Pick a cell in the attention matrix to inspect its QKᵀ score. Follow the scores through masking and softmax to the weighted sum of values.'],
  'anatomy/mlp': ['Inside GPT-2’s MLP', 'GPT-2’s MLP expands each token vector from 768 to 3,072 dimensions, applies GELU and projects it back to 768 before the residual addition.'],
  'anatomy/unembed': ['How temperature and sampling affect the next token', 'Change the temperature and compare greedy, top-k and top-p sampling on the same GPT-2 logits.'],

  'models': ['LLM architectures compared: 38 open models', 'Compare 38 open language models by layer, attention head and expert. Check how much KV cache each model needs as the context grows.'],
  'lineage/compare': ['LLM architectures compared: 38 open models', 'Compare 38 open language models by layer, attention head and expert. Check how much KV cache each model needs as the context grows.'],
  'lineage/transformer-2017': ['Attention Is All You Need: the 2017 Transformer', 'A translation example shows how the original Transformer decoder reads the encoder’s output through cross-attention. Compare its blocks with GPT-2’s.'],
  'lineage/llama': ['LLaMA vs GPT-2: RoPE, RMSNorm, SwiGLU and GQA', 'Compare a LLaMA 3 8B block with GPT-2’s to see where RoPE, RMSNorm, SwiGLU and grouped-query attention fit.'],
  'lineage/mixtral': ['How Mixtral routes tokens to experts', 'For each token, Mixtral’s router picks two of eight experts. Follow the token to both experts and see how their outputs combine.'],
  'lineage/deepseek': ['DeepSeek-V3’s latent attention and mixture of experts', 'Compare the size of DeepSeek-V3’s MLA cache with MHA, GQA and MQA. See which experts handle every token and which the router selects.'],
  'lineage/bert': ['BERT vs GPT-2: bidirectional vs causal', 'BERT can use words on both sides of a blank. Inspect BERT-base’s attention heads and the words it predicts for a masked position.'],
  'lineage/t5': ['How T5 turns tasks into text-to-text problems', 'See how T5-small fills in missing spans and how each attention head scores the distance between tokens.'],
  'lineage/vit': ['How a Vision Transformer (ViT) classifies an image', 'Follow an image from 16 × 16 pixel patches through ViT-B/16’s learned filters and position embeddings to the class prediction.'],
  'lineage/clip': ['How CLIP matches images with text', 'Which caption best matches the image? Compare CLIP’s scores for image and text pairs and see how those scores let it classify new images.'],
  'lineage/dit': ['How a diffusion Transformer (DiT) generates images', 'Watch DiT-XL/2 generate an image over 250 sampling steps. Inspect how the timestep and class label steer each block through adaLN-Zero.'],
  'lineage/hybrid': ['Hybrid attention: how LLMs reach 1M tokens', 'Compare the layers and KV caches of Gemma 4, Qwen3.5, DeepSeek-V4 and Kimi K3 to see how each handles long contexts.'],
  'lineage/text-diffusion': ['How masked diffusion language models generate text', 'GPT-2 writes left to right. MDLM starts with a row of masks and can fill several positions in one pass. Compare the two generation sequences.'],
  'lineage/mamba': ['Mamba vs Transformer: selective state spaces', 'Mamba updates a fixed-size state as it reads each token. Compare its selective scan and next-token predictions with GPT-2’s attention and predictions.'],

  'training/loss': ['Next-token prediction and cross-entropy loss', 'At each position GPT-2 assigns a probability p to the token that actually follows. Its loss is −log p. See which tokens cost the most.'],
  'training/backprop': ['Backpropagation through GPT-2', 'Trace the gradient from the loss back through GPT-2 small and check it by changing a weight slightly.'],
  'training/optimizer': ['How SGD, Adam, AdamW and Muon update weights', 'Compare the paths SGD, momentum, Adam and AdamW take down the same slope. Then see how Muon updates a GPT-2 weight matrix.'],
  'training/tokenizer': ['How a BPE tokenizer is trained, step by step', 'Train a BPE tokenizer on this glossary. Count adjacent pairs, merge the most frequent one and compare the resulting vocabulary with GPT-2’s.'],
  'training/scaling': ['Scaling laws and the Chinchilla training budget', 'With a fixed training budget, should you add parameters or train on more tokens? Compare losses across GPT-2 sizes and try the Chinchilla fit.'],
  'training/sft': ['Supervised fine-tuning (SFT) for chat models', 'Compare Qwen3-1.7B before and after instruction tuning. See how the chat template marks each turn and which tokens count toward the loss.'],
  'training/dpo': ['How RLHF and DPO learn from preferences', 'Start with a pair of answers and a preference. Compare the reward model and policy updates in RLHF with a DPO training run on GPT-2.'],
  'training/distill': ['Knowledge distillation from GPT-2 to distilgpt2', 'GPT-2 small gives distilgpt2 a probability for each possible answer. See how temperature changes those teaching signals and the KL loss.'],
  'training/lora': ['LoRA vs full fine-tuning on GPT-2', 'Compare rank-4 LoRA with full fine-tuning on GPT-2. Count the weights each method updates and check how much the predictions change.'],

  'serving/kv-cache': ['What the KV cache stores during prefill and decode', 'Follow a GPT-2 decode step with and without a KV cache. See which calculations the cache saves and how much memory it takes.'],
  'serving/flashattention': ['How FlashAttention uses online softmax', 'FlashAttention processes attention scores in tiles. Track the running maximum and sum to see how it avoids writing a full matrix to GPU memory.'],
  'serving/pagedattention': ['How vLLM manages the KV cache with PagedAttention', 'Follow a request through vLLM’s block table to see how PagedAttention allocates KV cache space on demand and shares blocks across sequences.'],
  'serving/continuous-batching': ['Static vs continuous batching for LLM serving', 'When one request finishes early, can another take its place? Compare wait times and throughput on static and continuous batching timelines.'],
  'serving/speculative-decoding': ['Speculative decoding with distilgpt2 and GPT-2', 'distilgpt2 drafts several tokens and GPT-2 small checks them in one pass. See which tokens pass the test and how many decoding steps that saves.'],
  'serving/prefix-caching': ['How prefix caching reuses KV blocks', 'Change one token near the start of a Qwen3-1.7B prompt and see which 16-token blocks the next request can still reuse.'],
  'serving/structured-output': ['Generating valid JSON with constrained decoding', 'Compare GPT-2 and Qwen3-1.7B with and without a JSON schema mask. A response can follow every formatting rule and still give the wrong answer.'],
  'serving/quantization': ['Quantizing GPT-2 weights to int8 and int4', 'Round GPT-2 weights to 8 or 4 bits and compare the errors when a tensor, channel or group shares one scale.'],

  'agents/in-context': ['In-context learning with GPT-2', 'Give GPT-2 a few country and capital pairs before Egypt. See how a single example changes its prediction without updating any weights.'],
  'agents/reasoning': ['What changes when Qwen3 thinks before answering?', 'Qwen3-1.7B gets the question wrong on its first try. Compare its answers with thinking on and off and count the extra tokens it uses.'],
  'agents/react': ['The ReAct loop in a Qwen3 agent', 'Qwen3-1.7B looks up two models and calculates the difference in their layer counts. Follow each turn to see when the program runs a tool.'],
  'agents/tool-calling': ['How Qwen3 calls a tool', 'Read the tool schema in Qwen3-1.7B’s prompt, inspect the arguments it writes and see how the program checks them before running the tool.'],
  'agents/rag': ['Retrieval-augmented generation (RAG) with a glossary', 'Compare answers with and without retrieval from this glossary. See how MiniLM ranks definitions and which ones reach the prompt.'],
  'agents/mcp': ['How agents discover MCP tools and load Skills', 'See what an MCP server returns to tools/list, how much space the tool definitions take and when Qwen3-1.7B loads a Skill.'],
  'agents/context': ['Managing an agent’s context window', 'Tool results fill up Qwen3-1.7B’s context. Compare what remains after the agent clears old results or summarizes the conversation.'],
  'agents/harness': ['How an agent resumes work across sessions', 'Qwen3-1.7B starts each session with an empty context. See how it picks up unfinished work from a file and how the checker catches mistakes.'],
  'agents/multi-agent': ['Multi-agent handoffs and their token cost', 'Compare one Qwen3-1.7B agent with a team working in parallel. Inspect each handoff and compare elapsed time and token use.'],
}
