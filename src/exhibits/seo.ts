/*
 * What each page is called in search results, browser tabs and share cards: a title in the words people search for
 * (the site's name is added after it, except on the home page) and one sentence on what the page shows. main.ts sets
 * both as a page opens, through t(); the Chinese is in src/locales/zh/pages.ts; scripts/pages.mjs writes them into
 * every page file and fails when a live route has none. No imports, so Node can read it.
 */
export const SEO: Record<string, [title: string, description: string]> = {
  home: ['Token Trails · How language models work', 'What comes after “The cat sat on the”? Inspect GPT-2’s next-token probabilities, then explore how models learn from text, generate answers and call tools.'],
  explore: ['Explore language models', 'Browse interactive diagrams of Transformer layers, model architectures, training, inference and AI agents.'],
  start: ['How LLMs work: next-token prediction', 'Compare GPT-2’s next-token predictions for different prompts and see which layers account for most of its 124M parameters.'],
  foundations: ['Dot products, matrix multiplication and softmax', 'A row and a column give one matrix entry. Use the same dot product to compute attention scores, then turn them into probabilities with softmax.'],
  glossary: ['Language model glossary', 'Look up a term from any diagram, from byte pair encoding and self-attention to LoRA and retrieval-augmented generation.'],

  anatomy: ['How a Transformer works: GPT-2’s forward pass', 'A prompt passes through the 12 blocks of GPT-2 small. The colors show how self-attention combines information across positions before the next-token prediction.'],
  'anatomy/tokenizer': ['How GPT-2 splits text with byte-level BPE', 'Enter text to inspect its UTF-8 bytes, the order of GPT-2’s BPE merges and the token IDs that decode back to the original text.'],
  'anatomy/embedding': ['Token and position embeddings in GPT-2', 'A token ID selects one row of GPT-2’s embedding matrix. Adding a position vector gives the first block its input.'],
  'anatomy/layernorm': ['LayerNorm and the residual stream in GPT-2', 'Plot the values in one vector before and after LayerNorm. Compare RMSNorm and follow the residual connections in a GPT-2 block.'],
  'anatomy/attention': ['How self-attention combines queries, keys and values', 'Select an attention score and inspect the query and key that produced it. Masking and softmax determine how much each value contributes to the output.'],
  'anatomy/mlp': ['Inside GPT-2’s MLP', 'GPT-2’s MLP expands each token vector from 768 to 3,072 dimensions, applies GELU and projects it back to 768 before the residual addition.'],
  'anatomy/unembed': ['How temperature and sampling affect the next token', 'Use one set of GPT-2 logits to compare greedy decoding, top-k sampling and top-p sampling at different temperatures.'],

  'models': ['Architecture comparison for 38 language models', 'Compare 38 language models by layer, attention head and expert count. Estimate KV cache size at different context lengths.'],
  'lineage/compare': ['Architecture comparison for 38 language models', 'Compare 38 language models by layer, attention head and expert count. Estimate KV cache size at different context lengths.'],
  'lineage/transformer-2017': ['Attention Is All You Need: the 2017 Transformer', 'A translation example shows how the original Transformer decoder reads the encoder’s output through cross-attention. Compare its blocks with GPT-2’s.'],
  'lineage/llama': ['Llama 3 8B and GPT-2 compared', 'Compare one block from each model. Llama 3 8B uses RoPE, RMSNorm, SwiGLU and grouped-query attention.'],
  'lineage/mixtral': ['How Mixtral routes tokens to experts', 'Mixtral’s router selects two of eight experts for each token. The selected experts process the same input, and their outputs are weighted and added.'],
  'lineage/deepseek': ['DeepSeek-V3’s latent attention and mixture of experts', 'Compare DeepSeek-V3’s MLA cache with MHA, GQA and MQA. In the expert layers, distinguish the shared expert from the experts chosen by the router.'],
  'lineage/bert': ['BERT vs GPT-2: bidirectional vs causal', 'BERT uses context on both sides of a masked token. Compare its predictions and attention patterns with GPT-2’s left-to-right predictions.'],
  'lineage/t5': ['How T5 turns tasks into text-to-text problems', 'T5-small fills gaps in a sentence. Its attention heads use learned biases for buckets of relative distances between tokens.'],
  'lineage/vit': ['How a Vision Transformer (ViT) classifies an image', 'ViT-B/16 projects each 16 × 16 image patch into a token vector, adds position embeddings and uses the final class token to classify the image.'],
  'lineage/clip': ['How CLIP matches images with text', 'CLIP compares images and captions in a shared embedding space. Try classifying four drawings by their shapes and colors.'],
  'lineage/dit': ['How a diffusion Transformer (DiT) generates images', 'Inspect how time and class condition DiT-XL/2 through adaLN-Zero. A 250-step denoising example uses known noise to illustrate the sampling process.'],
  'lineage/hybrid': ['Hybrid attention and long-context memory use', 'Compare the layer layouts and KV cache estimates of Gemma 4, Qwen3.5, DeepSeek-V4 and Kimi K3 at different context lengths.'],
  'lineage/text-diffusion': ['How masked diffusion language models generate text', 'GPT-2 writes left to right. MDLM starts with a row of masks and can fill several positions in one pass. Compare the two generation sequences.'],
  'lineage/mamba': ['Mamba vs Transformer: selective state spaces', 'Mamba updates a fixed-size state for each new token. Compare its selective scan with attention and inspect both models’ next-token predictions.'],

  'training/loss': ['Next-token prediction and cross-entropy loss', 'The probability p of the observed next token gives a loss of −log p. Compare that loss across five positions in one GPT-2 example.'],
  'training/backprop': ['Backpropagation through GPT-2', 'Trace gradients through GPT-2 small and check one derivative by evaluating the loss with two slightly different weights.'],
  'training/optimizer': ['Gradient descent, Adam, AdamW and Muon', 'Compare gradient descent, momentum and Adam on one loss surface. Inspect AdamW’s weight decay and Muon’s matrix update.'],
  'training/tokenizer': ['How a BPE tokenizer is trained, step by step', 'Train a byte-level BPE tokenizer on the English glossary. Count adjacent pairs and compare the first merges with GPT-2’s rules.'],
  'training/scaling': ['Scaling laws and the Chinchilla training budget', 'How should a fixed compute budget be split between parameters and training tokens? Compare GPT-2 measurements with curves from the Chinchilla study.'],
  'training/sft': ['Supervised fine-tuning (SFT) for chat models', 'A Qwen3-1.7B chat example shows which tokens contribute to the training loss. Compare replies from the base and post-trained models.'],
  'training/dpo': ['How RLHF and DPO learn from preferences', 'Use a pair of answers to compare reward modeling and KL-regularized policy optimization with DPO. Inspect a small GPT-2 training run.'],
  'training/distill': ['Knowledge distillation from GPT-2 to distilgpt2', 'Compare GPT-2 small and distilgpt2 across a full next-token distribution. Adjust the temperature and inspect the KL divergence from teacher to student.'],
  'training/lora': ['LoRA vs full fine-tuning on GPT-2', 'The same two sentences train rank-4 adapters and a fully fine-tuned GPT-2. Compare parameter counts, loss curves and predictions on a new prompt.'],

  'serving/kv-cache': ['What the KV cache stores during prefill and decode', 'Compare a GPT-2 decode step with and without cached keys and values. Estimate the cache space per token for several architectures.'],
  'serving/flashattention': ['How FlashAttention uses online softmax', 'FlashAttention updates the maximum, denominator and weighted sum for each row in tiles. The complete score matrix never has to be written to HBM.'],
  'serving/pagedattention': ['How vLLM manages the KV cache with PagedAttention', 'In a simulation of PagedAttention, a block table maps each request’s KV cache to physical blocks. Two sequences can share a prompt until one writes to a shared block.'],
  'serving/continuous-batching': ['Static vs continuous batching for LLM serving', 'A request finishes early. When can the next one start? Two timelines compare wait times and throughput for the same queue under different batching policies.'],
  'serving/speculative-decoding': ['Speculative decoding with distilgpt2 and GPT-2', 'distilgpt2 proposes a sequence of tokens. GPT-2 small checks them in one pass. Compare the number of target passes with the extra work spent drafting.'],
  'serving/prefix-caching': ['How prefix caching reuses KV blocks', 'Two Qwen3-1.7B prompts differ only in a timestamp. Moving it changes how many complete blocks of 16 tokens the next request can reuse.'],
  'serving/structured-output': ['Generating valid JSON with constrained decoding', 'Compare GPT-2 and Qwen3-1.7B with and without constrained decoding. Check the JSON syntax, schema and field values separately.'],
  'serving/quantization': ['INT8 and INT4 weight quantization in GPT-2', 'Round GPT-2 weights to 8 or 4 bits and compare the errors when a tensor, channel or group shares one scale.'],

  'agents/in-context': ['In-context learning with GPT-2', 'Give GPT-2 a country and its capital, then ask about Egypt. Compare next-token probabilities before and after the example, with the weights held fixed.'],
  'agents/reasoning': ['What changes when Qwen3 thinks before answering?', 'How many times does r occur in strawberry? Compare a direct Qwen3-1.7B answer with a sampled reasoning trace and test different token budgets.'],
  'agents/react': ['The ReAct loop in a Qwen3 agent', 'Qwen3-1.7B requests two model lookups and a calculation. Inspect each action and the observation returned by the host program.'],
  'agents/tool-calling': ['How Qwen3 calls a tool', 'A letter-counting example connects the tool definition in Qwen3-1.7B’s prompt, the JSON call it generates and the function the host executes.'],
  'agents/rag': ['Retrieval-augmented generation (RAG) with a glossary', 'MiniLM retrieves passages from a snapshot of this site’s glossary and legend. Compare the answers Qwen3-1.7B gives with and without those passages.'],
  'agents/mcp': ['MCP tool discovery and loading agent skills', 'Inspect a tools/list response, count the tokens used by tool definitions and compare two ways of loading a SKILL.md file.'],
  'agents/context': ['Managing an agent’s context window', 'Tool results fill up Qwen3-1.7B’s context. Compare what remains after the agent clears old results or summarizes the conversation.'],
  'agents/harness': ['How an agent resumes work across sessions', 'Each Qwen3-1.7B session reads a progress file and records a result. An independent checker catches incorrect KV cache calculations.'],
  'agents/multi-agent': ['Multi-agent handoffs and their token cost', 'Compare one agent with a coordinator and five workers. The timeline uses token counts to estimate the cost of handoffs and parallel work.'],
}
