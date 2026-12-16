import type { Check, Code, Player } from '../core/player'

/*
 * What each page teaches beyond its drawing: the matching lines of real code (nanoGPT-style
 * PyTorch, and the Hugging Face names for Llama), predict-then-reveal questions, and a recap.
 */

interface Learn { code: Code; checks: Check[]; recap: string[]; refs?: [string, string][] }

const LEARN: Record<string, Learn> = {
  overview: {
    refs: [["Radford et al. 2019, Language Models are Unsupervised Multitask Learners (GPT-2)", "https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf"], ["Karpathy, nanoGPT: the whole model in about 300 lines", "https://github.com/karpathy/nanoGPT"], ["nostalgebraist 2020, interpreting GPT: the logit lens", "https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens"]],
    code: {
      lines: [
        'idx = torch.tensor([enc.encode("The cat sat on the")])   # (1, T) token ids',
        'x = wte(idx) + wpe(torch.arange(idx.size(1)))             # (1, T, 768)',
        'for block in h:                                           # 12 blocks, own weights',
        '    x = x + block.attn(block.ln_1(x))',
        '    x = x + block.mlp(block.ln_2(x))',
        'logits = lm_head(ln_f(x)[:, -1, :])                       # last position only',
        'idx_next = logits.argmax(-1, keepdim=True)                # greedy',
        'idx = torch.cat((idx, idx_next), dim=1)                   # append, next pass',
      ],
      at: { tokenize: [0], embed: [1], attn: [2, 3], mlp: [4], stack: [2, 3, 4], unembed: [5], pick: [6, 7] },
    },
    checks: [
      { phase: 'unembed', q: 'Which position’s vector is used to predict the next token?', options: ['Only the last one', 'All of them, averaged', 'The first one', 'The one with the largest norm'], answer: 0, why: 'Only the last position is unembedded. The other positions were still needed: attention read their keys and values.' },
    ],
    recap: [],
  },
  tokenizer: {
    refs: [["Sennrich et al. 2016, Neural Machine Translation of Rare Words with Subword Units (BPE)", "https://arxiv.org/abs/1508.07909"], ["OpenAI, GPT-2 encoder.py: the reference byte-level BPE", "https://github.com/openai/gpt-2/blob/master/src/encoder.py"]],
    code: {
      lines: [
        'import regex as re                  # pip install regex (\\p{L} needs it)',
        'pat = re.compile(r"""\'s|\'t|\'re|\'ve|\'m|\'ll|\'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+""")',
        '',
        'def encode(text):',
        '    ids = []',
        '    for piece in pat.findall(text):',
        '        word = [byte_char[b] for b in piece.encode("utf-8")]    # " " → "Ġ"',
        '        while len(word) > 1:',
        '            pairs = list(zip(word, word[1:]))',
        '            best = min(pairs, key=lambda p: ranks.get(p, float("inf")))',
        '            if best not in ranks: break                         # no rule left',
        '            word = merge(word, best)                            # every a, b → ab',
        '        ids += [vocab[s] for s in word]                         # 256 + merge rank',
        '    return ids',
        '',
        'def decode(ids):',
        '    data = b"".join(token_bytes[i] for i in ids)        # a lookup and a join',
        '    return data.decode("utf-8", errors="replace")',
      ],
      at: { split: [1, 5], bytes: [6], merge: [7, 8, 9, 10, 11], ids: [12, 13], decode: [15, 16, 17] },
    },
    checks: [
      { phase: 'ids', q: 'Why is the ID for Ġthe (262) lower than the ID for Ġcat (3797)?', options: ['GPT-2 learned the merge for Ġthe earlier', 'IDs are in alphabetical order', 'Shorter tokens get smaller IDs', 'IDs are assigned at random'], answer: 0, why: 'For GPT-2’s merged tokens, the ID is 256 plus the zero-based merge rank. This records merge order. It does not sort the final vocabulary by frequency.' },
    ],
    recap: [
      'GPT-2 first splits text with a regular expression and converts each piece to UTF-8 bytes. Each of the 256 byte values has its own symbol.',
      'Within each piece, merge the available pair with the smallest rank. Repeat until no rule applies.',
      'In GPT-2, IDs below 256 represent individual bytes. Merged tokens follow in merge order, then the end-of-text token.',
    ],
  },
  embedding: {
    refs: [["Vaswani et al. 2017, Attention Is All You Need, §3.4–3.5 (embeddings, positions)", "https://arxiv.org/abs/1706.03762"]],
    code: {
      lines: [
        '# idx: (B, T) token ids',
        '# wte(idx) equals F.one_hot(idx, 50257).float() @ wte.weight, without the multiply',
        'tok_emb = self.transformer.wte(idx)          # (B, T, 768)',
        'pos = torch.arange(0, T, device=idx.device)',
        'pos_emb = self.transformer.wpe(pos)          # (T, 768)',
        'x = self.transformer.drop(tok_emb + pos_emb) # the residual stream',
      ],
      at: { onehot: [0, 1], lookup: [2], pos: [3, 4, 5], stream: [5] },
    },
    checks: [
      { phase: 'pos', q: 'Without W_P, how would “The dog bit the man” and “The man bit the dog” look to the model?', options: ['The same five E rows, only in another order', 'Completely different rows', 'Identical in every way, order included', 'The model would refuse the input'], answer: 0, why: 'Token embeddings depend on the IDs. In GPT-2 the position embeddings supply a different vector at each position, even when a token repeats.' },
    ],
    recap: [
      'A token ID selects one row of W_E, a learned vector of 768 features.',
      'At position i, GPT-2 adds row i of the position embedding matrix W_P.',
      'The sum is the residual stream that every block reads and adds to.',
    ],
  },
  layernorm: {
    refs: [["Ba et al. 2016, Layer Normalization", "https://arxiv.org/abs/1607.06450"], ["Xiong et al. 2020, On Layer Normalization in the Transformer Architecture (pre-LN vs post-LN)", "https://arxiv.org/abs/2002.04745"], ["Zhang & Sennrich 2019, Root Mean Square Layer Normalization", "https://arxiv.org/abs/1910.07467"]],
    code: {
      lines: [
        'class Block(nn.Module):',
        '    def forward(self, x):',
        '        x = x + self.attn(self.ln_1(x))   # read a normalised copy, add back',
        '        x = x + self.mlp(self.ln_2(x))',
        '        return x',
        '',
        '# what ln_1 computes for each token\'s 768 features (F.layer_norm):',
        'mu = x.mean(-1, keepdim=True)',
        'var = x.var(-1, keepdim=True, unbiased=False)',
        'x_hat = (x - mu) / torch.sqrt(var + 1e-5)',
        'y = self.weight * x_hat + self.bias      # γ ⊙ x̂ + β',
      ],
      at: { stream: [0, 1, 2, 3, 4], mean: [7], scale: [8, 9], affine: [10] },
    },
    checks: [
      { phase: 'scale', q: 'For a vector with nonzero variance, what is the standard deviation after centering and dividing by σ? Ignore ε and the learned scale and bias.', options: ['1', '0', '768', 'It depends on the token'], answer: 0, why: 'Under these assumptions the mean is 0 and the standard deviation is 1. Adding ε inside the square root makes the result slightly different.' },
    ],
    recap: [
      'Each sub-layer reads a normalised copy of the stream and adds its output back.',
      'LayerNorm subtracts the mean of one token’s features and divides by √(variance + ε).',
      'Learned γ and β then set each feature’s scale and offset.',
    ],
  },
  attention: {
    refs: [["Vaswani et al. 2017, Attention Is All You Need, §3.2", "https://arxiv.org/abs/1706.03762"], ["Olsson et al. 2022, In-context Learning and Induction Heads", "https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html"]],
    code: {
      lines: [
        'B, T, C = x.size()                                    # x = ln_1(h)',
        'q, k, v = self.c_attn(x).split(self.n_embd, dim=2)    # one GEMM for all three',
        'q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)   # (B, 12, T, 64)',
        'k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)',
        'v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)',
        'att = q @ k.transpose(-2, -1)                         # (B, 12, T, T)',
        'att = att * (1.0 / math.sqrt(k.size(-1)))             # ÷ √64',
        'att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))',
        'att = F.softmax(att, dim=-1)',
        'y = att @ v                                           # (B, 12, T, 64)',
        'y = y.transpose(1, 2).contiguous().view(B, T, C)      # heads side by side',
        'y = self.c_proj(y)                                    # · W_O',
      ],
      at: { qkv: [0, 1, 2, 3, 4], scores: [5], scale: [6], mask: [7], softmax: [8], av: [9], out: [10, 11] },
    },
    checks: [
      { phase: 'mask', q: 'Which cells of the score matrix will the causal mask set to −∞?', options: ['Those with j > i: later tokens', 'Those with j < i: earlier tokens', 'The diagonal', 'None, in GPT-2'], answer: 0, why: 'Position i predicts token i + 1, so it may look at itself and earlier positions only.' },
      { phase: 'softmax', q: 'After softmax, what does each row of A add up to?', options: ['1', '0', 'The number of tokens', 'It depends on the scores'], answer: 0, why: 'Softmax turns each row into positive weights that sum to 1; masked cells become exactly 0.' },
    ],
    recap: [
      'Queries are scored against keys, Q · Kᵀ, and divided by √d_head.',
      'The causal mask and softmax turn each row into weights over itself and earlier tokens.',
      'Each token takes the weighted mix of values; the heads are joined and projected by W_O.',
    ],
  },
  mlp: {
    refs: [["Hendrycks & Gimpel 2016, Gaussian Error Linear Units (GELU)", "https://arxiv.org/abs/1606.08415"], ["Geva et al. 2021, Transformer Feed-Forward Layers Are Key-Value Memories", "https://arxiv.org/abs/2012.14913"]],
    code: {
      lines: [
        'def forward(self, x):          # x = ln_2(h): (B, T, 768)',
        '    x = self.c_fc(x)           # (B, T, 3072)',
        '    x = self.gelu(x)           # GPT-2 used the tanh approximation',
        '    x = self.c_proj(x)         # (B, T, 768)',
        '    x = self.dropout(x)',
        '    return x',
        '# in the block: x = x + self.mlp(self.ln_2(x))',
      ],
      at: { up: [0, 1], gelu: [2], down: [3, 4, 5], resid: [6] },
    },
    checks: [
      { phase: 'gelu', q: 'Without GELU, what would W_fc followed by W_proj amount to?', options: ['A single 768 × 768 matrix', 'Nothing at all', 'A bigger, more powerful layer', 'A softmax'], answer: 0, why: 'Two linear maps in a row are one linear map. The bend in between is what lets the MLP compute more than a matrix could.' },
    ],
    recap: [
      'The MLP expands each 768-dimensional vector to 3,072 dimensions, applies GELU and projects back to 768 dimensions.',
      'Without GELU, the two affine maps could be combined into one affine map.',
      'The MLP works on each token alone; its output is added to the residual stream.',
    ],
  },
  unembed: {
    refs: [["Press & Wolf 2017, Using the Output Embedding to Improve Language Models (weight tying)", "https://arxiv.org/abs/1608.05859"], ["Holtzman et al. 2020, The Curious Case of Neural Text Degeneration (top-p)", "https://arxiv.org/abs/1904.09751"]],
    code: {
      lines: [
        'x = self.transformer.ln_f(x)',
        'logits = self.lm_head(x[:, [-1], :])      # lm_head.weight is wte.weight (tied)',
        'logits = logits[:, -1, :] / temperature',
        'if top_k is not None:',
        '    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))',
        '    logits[logits < v[:, [-1]]] = -float("Inf")',
        'probs = F.softmax(logits, dim=-1)',
        'idx_next = torch.multinomial(probs, num_samples=1)   # greedy: probs.argmax(-1)',
        'idx = torch.cat((idx, idx_next), dim=1)              # append, run again',
      ],
      at: { lnf: [0], logits: [1], temp: [2], softmax: [3, 4, 5, 6], sample: [7, 8] },
    },
    checks: [
      { phase: 'temp', q: 'With a unique highest logit, what happens to sampling as the temperature approaches 0 from above?', options: ['The top token’s probability approaches one', 'It becomes uniformly random', 'Nothing changes', 'It keeps only the top 3 tokens'], answer: 0, why: 'Dividing by a small positive temperature widens the gaps between logits. If the maximum is unique, softmax concentrates on that token.' },
    ],
    recap: [
      'To choose the next token here, GPT-2 applies the final LayerNorm and scores the last position against every row of W_E.',
      'Temperature divides the logits; softmax turns them into probabilities over all 50,257 tokens.',
      'A strategy picks one token; it is appended and the model runs again.',
    ],
  },
  foundations: {
    refs: [["3Blue1Brown, Essence of linear algebra", "https://www.3blue1brown.com/topics/linear-algebra"]],
    code: {
      lines: [
        'a @ b                        # dot product: (a * b).sum()',
        'C = A @ B                    # (3, 4) @ (4, 3) → (3, 3); C[i, j] = A[i] @ B[:, j]',
        'p = torch.softmax(s, dim=-1) # exp(s) / exp(s).sum(), rows sum to 1',
        'F.one_hot(i, 4).float() @ M  # == M[i]',
      ],
      at: { dot: [0], matmul: [1], softmax: [2], onehot: [3] },
    },
    checks: [
      { phase: 'softmax', q: 'Softmax of the scores [2, 1, 0.2, −1]: which is true?', options: ['All four get some weight, most goes to the 2', 'The 2 gets everything', 'The −1 gets a negative weight', 'They all get 1/4'], answer: 0, why: 'For finite scores, each exponential is positive in exact arithmetic. Dividing by the sum preserves the ranking and makes the weights sum to 1.' },
    ],
    recap: [
      'The dot product is the sum of componentwise products. For fixed nonzero lengths it is largest when the vectors point in the same direction.',
      'A matrix product is a grid of dot products: row i of A (left) meets column j of B (above).',
      'Softmax turns scores into weights that sum to 1, and a one-hot row times a matrix picks one row.',
    ],
  },
  loss: {
    refs: [["Karpathy, nanoGPT train.py: the training loop", "https://github.com/karpathy/nanoGPT/blob/master/train.py"], ["Radford et al. 2019, Language Models are Unsupervised Multitask Learners", "https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf"]],
    code: {
      lines: [
        'x, y = idx[:, :-1], idx[:, 1:]             # inputs and targets, shifted by one',
        'logits = model(x)                           # (B, T, 50257): every position at once',
        'probs = F.softmax(logits, dim=-1)',
        'loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))   # mean of −log p',
        'loss.backward()                             # dloss/dlogits = (probs − onehot(y)) / N, then back through every layer',
        'optimizer.step(); optimizer.zero_grad()     # nudge all 124M weights',
      ],
      at: { shift: [0], predict: [1, 2], loss: [3], grad: [4], step: [5] },
    },
    checks: [
      { phase: 'loss', q: 'GPT-2 gives the right token 45% at one position and 0.07% at another. Which adds more to the loss?', options: ['The 0.07% one, by far', 'The 45% one', 'They add the same', 'Neither: only the last position counts'], answer: 0, why: '−ln 0.45 ≈ 0.8 but −ln 0.0007 ≈ 7.3: the loss punishes confident mistakes much more than mild ones.' },
    ],
    recap: [
      'In a sequence of N tokens, the first N − 1 positions have a next token to predict.',
      'The loss is the average of −log p(right token), the cross-entropy.',
      'For one prediction the logit gradient is p − onehot(target). For a mean loss, divide each contribution by the number of scored positions.',
    ],
  },
  transformer2017: {
    refs: [["Vaswani et al. 2017, Attention Is All You Need", "https://arxiv.org/abs/1706.03762"], ["Bahdanau et al. 2014, Neural Machine Translation by Jointly Learning to Align and Translate", "https://arxiv.org/abs/1409.0473"], ["Xiong et al. 2020, On Layer Normalization in the Transformer Architecture", "https://arxiv.org/abs/2002.04745"], ["Rush et al., The Annotated Transformer", "https://nlp.seas.harvard.edu/annotated-transformer/"]],
    code: {
      lines: [
        '# positions: fixed sine and cosine waves, added to embeddings scaled by √d_model',
        'pe[:, 0::2] = torch.sin(pos * 10000 ** (-i2 / d_model))',
        'pe[:, 1::2] = torch.cos(pos * 10000 ** (-i2 / d_model))',
        'x = embed(src) * math.sqrt(d_model) + pe[:len(src)]',
        '# encoder layer, 6 times: LayerNorm after each residual add (post-LN)',
        'x = norm1(x + self_attn(x, x, x))                     # no mask',
        'x = norm2(x + ffn(x))                                 # ReLU',
        '# decoder layer, 6 times',
        'y = norm1(y + self_attn(y, y, y, mask=causal))',
        'y = norm2(y + cross_attn(q=y, k=memory, v=memory))    # memory = encoder output',
        'y = norm3(y + ffn(y))',
        '# GPT-2, for comparison: pre-LN',
        'h = x + attn(ln_1(x)); out = h + mlp(ln_2(h))',
      ],
      at: { blocks: [4, 5, 6, 7, 8, 9, 10], translate: [3, 9], masks: [5, 8, 9], cross: [9], postln: [5, 6, 11, 12], pos: [0, 1, 2, 3] },
    },
    checks: [
      { phase: 'rnn', q: 'Why could the Transformer train much faster than an RNN on the same GPU?', options: ['It computes all positions at once instead of one step after another', 'It has fewer parameters', 'It uses a smaller vocabulary', 'It needs no position information'], answer: 0, why: 'Each RNN step needs the previous hidden state. Attention compares all positions in one matrix product, so the sequence is not a chain of steps.' },
      { phase: 'cross', q: 'In cross-attention, where do the queries, keys and values come from?', options: ['Queries from the decoder; keys and values from the encoder output', 'Queries from the encoder; keys and values from the decoder', 'All three from the decoder, under a causal mask', 'All three from the encoder'], answer: 0, why: 'Each target position asks (query) what it needs; the source offers keys and values. That is why the score matrix is target × source.' },
      { phase: 'postln', q: 'Where does the 2017 Transformer apply LayerNorm?', options: ['After each residual add, on the stream itself', 'Before each sub-layer, on the copy it reads', 'Only once, after the last layer', 'Only in the decoder'], answer: 0, why: 'Post-LN: x = LN(x + f(x)). GPT-2 uses pre-LN, x = x + f(LN(x)), plus one final ln_f.' },
    ],
    recap: [
      'The 2017 Transformer is an encoder–decoder: the encoder reads the source once, the decoder writes the target token by token.',
      'Cross-attention takes queries from the decoder and keys and values from the encoder output.',
      'It normalises after each residual add and adds fixed sinusoids; GPT-2 moved to pre-LN and learned positions.',
    ],
  },
  mixtral: {
    refs: [["Jiang et al. 2024, Mixtral of Experts", "https://arxiv.org/abs/2401.04088"], ["Shazeer et al. 2017, Outrageously Large Neural Networks: the Sparsely-Gated Mixture-of-Experts Layer", "https://arxiv.org/abs/1701.06538"], ["Fedus et al. 2021, Switch Transformers (load-balancing loss)", "https://arxiv.org/abs/2101.03961"]],
    code: {
      lines: [
        '# a sparse MoE layer takes the place of the dense MLP',
        'h = x + self_attn(rms_norm(x)); out = h + moe(rms_norm(h))',
        '# moe: score the 8 experts, keep the best 2, renormalise their weights',
        'router_logits = self.gate(x)                          # (tokens, 8)',
        'weights = F.softmax(router_logits, dim=-1)',
        'weights, experts = torch.topk(weights, 2, dim=-1)',
        'weights /= weights.sum(dim=-1, keepdim=True)            # = softmax over the top 2',
        'y = sum(w * self.experts[e](x) for w, e in zip(weights, experts))',
        '# each expert is a SwiGLU MLP',
        'expert_out = self.w2(F.silu(self.w1(x)) * self.w3(x))',
        '# training adds a balancing loss: share routed × mean probability',
        'aux = n_experts * (f * P).sum()',
      ],
      at: { blocks: [0, 1], route: [2, 3, 4, 5, 6], dispatch: [7, 8, 9], params: [7, 9], balance: [10, 11] },
    },
    checks: [
      { phase: 'dispatch', q: 'Mixtral has 8 experts per layer and runs 2 for each token. Roughly what share of the expert weights does one token use?', options: ['A quarter', 'An eighth', 'Two thirds', 'All of them'], answer: 0, why: '2 of 8 experts: a quarter of the expert weights, in every layer. The attention weights are shared and always used.' },
      { phase: 'params', q: 'Mixtral stores 46.7B parameters. What sets its compute per token?', options: ['The 12.9B parameters a token actually runs through', 'All 46.7B parameters', 'Only the router', 'The size of the vocabulary'], answer: 0, why: 'About 2 FLOPs per weight used: the shared parts plus 2 experts per layer, 12.9B. Memory still has to hold all 46.7B.' },
    ],
    recap: [
      'Mixtral uses grouped-query attention. Each block has a router and 8 expert MLPs.',
      'The router selects the top 2 experts for each token and combines their outputs using softmax weights over the selected scores.',
      'Mixtral 8×7B has about 46.7B parameters and activates about 12.9B per token. Its auxiliary loss encourages a more even workload.',
    ],
  },
  deepseek: {
    refs: [["DeepSeek-AI 2024, DeepSeek-V3 Technical Report", "https://arxiv.org/abs/2412.19437"], ["DeepSeek-AI 2024, DeepSeek-V2 (multi-head latent attention)", "https://arxiv.org/abs/2405.04434"], ["Dai et al. 2024, DeepSeekMoE", "https://arxiv.org/abs/2401.06066"], ["Wang et al. 2024, Auxiliary-Loss-Free Load Balancing for Mixture-of-Experts", "https://arxiv.org/abs/2408.15664"]],
    code: {
      lines: [
        '# MLA: cache one small latent per token instead of every head\'s K and V',
        'c_kv = kv_a_proj(h)                          # (tokens, 512)  cached',
        'k_rope = rope(k_rope_proj(h))                # (tokens, 64)   cached, shared by all heads',
        'k_nope, v = kv_b_proj(c_kv).split(...)       # each head\'s keys and values, rebuilt',
        'k = torch.cat([k_nope, k_rope.expand(heads)], dim=-1)',
        '# DeepSeekMoE: one shared expert plus the top 8 of 256 routed experts',
        's = torch.sigmoid(gate(x))                   # (tokens, 256) affinities',
        'idx = torch.topk(s + bias, 8).indices        # the bias only affects the choice',
        'w = s.gather(-1, idx); w = w / w.sum(-1, keepdim=True)',
        'y = shared_expert(x) + sum(w[..., j] * experts[idx[..., j]](x) for j in range(8))',
        '# after each step: nudge each expert\'s bias toward an even load',
        'bias += gamma * torch.sign(load.mean() - load)',
      ],
      at: { blocks: [0, 5], mla: [0, 1, 2, 3, 4], cache: [1, 2], moe: [5, 6, 7, 8, 9], balance: [7, 10, 11] },
    },
    checks: [
      { phase: 'cache', q: 'In MLA, what goes into the KV cache for each token and layer?', options: ['A 512-number latent plus a 64-number RoPE key', 'Every head’s keys and values', 'Only the query', 'Nothing: keys are recomputed from the text'], answer: 0, why: 'Keys and values are rebuilt from the latent by up-projections, so the latent (and the small shared RoPE key) is all that needs keeping.' },
      { phase: 'balance', q: 'DeepSeek-V3 adds a bias to each expert’s score. What does the bias change?', options: ['Only which experts are chosen', 'How much each expert’s output counts', 'The training loss', 'The size of each expert'], answer: 0, why: 'The bias steers the top-8 choice toward idle experts; the gate weights still come from the unbiased scores.' },
    ],
    recap: [
      'DeepSeek-V3 uses MLA in its attention layers and DeepSeekMoE after the first three dense MLP layers.',
      'Each MLA layer in DeepSeek-V3 caches a 512-dimensional latent vector and a 64-dimensional positional key per token.',
      'Each MoE layer uses 1 shared expert and selects 8 of 256 routed experts. A routing bias helps balance load. A small auxiliary loss also discourages imbalance within a sequence.',
    ],
  },
  bert: {
    refs: [["Devlin et al. 2018, BERT: Pre-training of Deep Bidirectional Transformers", "https://arxiv.org/abs/1810.04805"], ["Clark et al. 2019, What Does BERT Look At?", "https://arxiv.org/abs/1906.04341"], ["google-bert/bert-base-uncased model weights", "https://huggingface.co/google-bert/bert-base-uncased"]],
    code: {
      lines: [
        '# BERT: GPT-2 small\'s shape, no causal mask, LayerNorm after each add',
        'x = layer_norm(tok_emb[ids] + seg_emb[segments] + pos_emb[positions])',
        'for layer in layers:                          # 12 × (768 wide, 12 heads, 3,072)',
        '    x = layer_norm(x + self_attn(x))            # every token sees every token',
        '    x = layer_norm(x + mlp(x))',
        '# pretraining: predict hidden tokens from both sides',
        'logits = mlm_head(x[masked_positions])        # 30,522 WordPiece scores',
        'loss = F.cross_entropy(logits, original_ids)',
        '# using it: a classifier on the [CLS] vector',
        'probs = F.softmax(x[:, 0] @ W_cls, dim=-1)',
      ],
      at: { blocks: [0, 2, 3, 4], masks: [3], inputs: [1], mlm: [5, 6, 7], use: [8, 9] },
    },
    checks: [
      { phase: 'masks', q: 'Why can BERT’s heads look at later tokens when GPT-2’s cannot?', options: ['BERT has no causal mask: it reads whole sentences, not left to right', 'BERT has more heads', 'BERT normalises after each residual add', 'BERT’s vocabulary is smaller'], answer: 0, why: 'GPT-2 must not see the token it is about to predict, so it masks later positions. BERT predicts hidden words instead, so it can look both ways.' },
      { phase: 'mlm', q: 'In “She played the [MASK] in the orchestra”, why does BERT guess violin while GPT-2 guesses role?', options: ['BERT sees “in the orchestra” after the blank; GPT-2 sees only “She played the”', 'BERT is bigger', 'GPT-2 has never seen the word violin', 'BERT was trained only on music'], answer: 0, why: 'The models differ in training as well as architecture. Here BERT can use the clue after the blank. GPT-2 predicts the next token from the prefix alone.' },
    ],
    recap: [
      'BERT-base and GPT-2 small both have 12 layers and a hidden size of 768. BERT uses bidirectional self-attention.',
      'One BERT pretraining objective is to recover selected tokens using context on both sides.',
      'For sentence classification, a classifier can read the final hidden state at [CLS].',
    ],
  },
  t5: {
    refs: [["Raffel et al. 2019, Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5)", "https://arxiv.org/abs/1910.10683"], ["Shaw et al. 2018, Self-Attention with Relative Position Representations", "https://arxiv.org/abs/1803.02155"], ["google-t5/t5-small model weights", "https://huggingface.co/google-t5/t5-small"]],
    code: {
      lines: [
        '# every task is a string in and a string out',
        'ids = tok("translate English to German: I have seen the cat.").input_ids',
        'out = model.generate(ids)          # "Ich habe die Katze gesehen."',
        '# pretraining: drop spans, mark them with sentinels, write them back',
        'inp = "Thank you <extra_id_0> me to your party <extra_id_1> week."',
        'tgt = "<extra_id_0> for inviting <extra_id_1> last <extra_id_2>"',
        '# the block: norm first, scale only (RMSNorm), no biases anywhere',
        'x = x + self_attn(rms_norm(x), position_bias)',
        'x = x + ffn(rms_norm(x))                        # ReLU in T5 v1.0',
        '# one learned number per (bucket, head), added to every score',
        'position_bias = rel_bias[bucket(key_pos - query_pos)]',
        'scores = q @ k.transpose(-1, -2) + position_bias  # no ÷ √d in T5',
      ],
      at: { tasks: [0, 1, 2], spans: [3, 4, 5], blocks: [6, 7, 8], buckets: [9, 10], bias: [9, 10, 11] },
    },
    checks: [
      { phase: 'spans', q: 'In span corruption, what does the decoder have to write?', options: ['Only the dropped spans, each after its sentinel', 'The whole sentence again', 'One word per sentinel', 'The next sentence'], answer: 0, why: 'The target lists each sentinel followed by the words it replaced, so it is much shorter than the input.' },
      { phase: 'bias', q: 'Why can T5 read inputs longer than any it was trained on?', options: ['Position is a bias per relative-distance bucket, and all far distances share one bucket', 'It has a learned vector for every position up to a million', 'It uses no position information at all', 'Its sinusoids repeat'], answer: 0, why: 'Nothing depends on the absolute position: any pair farther apart than 90 tokens simply uses the last bucket.' },
    ],
    recap: [
      'T5 casts every task as text in, text out, named by a prefix such as “translate English to German:”.',
      'It is pretrained by span corruption: sentinels replace dropped spans, and the decoder writes the spans back.',
      'T5 adds learned relative position biases to self-attention scores. The bias depends on the head and the bucket for the relative distance.',
    ],
  },
  vit: {
    refs: [["Dosovitskiy et al. 2020, An Image is Worth 16x16 Words (ViT)", "https://arxiv.org/abs/2010.11929"], ["google/vit-base-patch16-224 model weights", "https://huggingface.co/google/vit-base-patch16-224"]],
    code: {
      lines: [
        '# ViT: an image becomes a sequence of patch tokens',
        'patches = img.unfold(16)                        # (196, 16 · 16 · 3 = 768)',
        'x = patches @ W_patch + b                       # = Conv2d(3, 768, kernel=16, stride=16)',
        'x = torch.cat([cls_token, x]) + pos_emb         # (197, 768), learned positions',
        'for block in blocks:                            # GPT-2 small\'s shape, pre-LN',
        '    x = x + attn(ln_1(x))                       # no mask: every patch sees every patch',
        '    x = x + mlp(ln_2(x))',
        'logits = head(ln_f(x[0]))                       # [CLS] only → 1,000 classes',
      ],
      at: { blocks: [4, 5, 6], patches: [1], embed: [1, 2], positions: [3], head: [7] },
    },
    checks: [
      { phase: 'positions', q: 'ViT’s position embeddings are a plain list of 197 vectors, with no 2D layout given. What did they learn?', options: ['Nearby patches, and patches in the same row or column, get similar vectors: the 2D grid', 'All positions look alike', 'Only the left-to-right reading order', 'Random noise'], answer: 0, why: 'Neighbouring patches tend to look alike, so training pulls their position vectors together; the grid emerges from the data.' },
      { phase: 'head', q: 'Which output does ViT classify?', options: ['Only the [CLS] token’s', 'Every patch’s, one label each', 'The last patch’s', 'The average of the pixels'], answer: 0, why: 'The [CLS] token has no pixels of its own; through attention it gathers what the class head needs.' },
    ],
    recap: [
      'For a 224 × 224 image, ViT-B/16 processes 196 patch tokens and a [CLS] token with bidirectional self-attention.',
      'Applying the same linear projection to each flattened patch is equivalent to a convolution with kernel size 16 × 16 and stride 16.',
      'Nearby patches often have similar learned position embeddings. The classifier uses the final [CLS] vector.',
    ],
  },
  clip: {
    refs: [["Radford et al. 2021, Learning Transferable Visual Models From Natural Language Supervision (CLIP)", "https://arxiv.org/abs/2103.00020"], ["Liang et al. 2022, Mind the Gap: the modality gap in contrastive models", "https://arxiv.org/abs/2203.02053"], ["openai/clip-vit-base-patch32 model weights", "https://huggingface.co/openai/clip-vit-base-patch32"]],
    code: {
      lines: [
        '# two encoders, one shared space',
        'i = F.normalize(visual_projection(vit(images)[:, 0]), dim=-1)          # (N, 512)',
        't = F.normalize(text_projection(text_tf(ids)[range(N), eot_pos]), dim=-1)  # (N, 512)',
        '# every image against every caption, scaled by the learned temperature',
        'logits = logit_scale.exp() * i @ t.T                    # (N, N), scale capped at 100',
        'labels = torch.arange(N)                                # the diagonal holds the true pairs',
        'loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2',
        '# zero-shot: one caption per class, pick the closest',
        'classes = F.normalize(text_projection(text_tf(prompts)), dim=-1)',
        'pred = (i @ classes.T).argmax(dim=-1)',
      ],
      at: { towers: [0, 1, 2], space: [1, 2], matrix: [3, 4, 5, 6], zeroshot: [7, 8, 9], scale: [4] },
    },
    checks: [
      { phase: 'matrix', q: 'In a batch of 4 image–caption pairs, which cells of the 4 × 4 similarity matrix should training push up?', options: ['The diagonal: each image with its own caption', 'The first row', 'All of them equally', 'The ones off the diagonal'], answer: 0, why: 'Pair i sits at row i, column i. Cross-entropy over each row and each column rewards the diagonal and penalises the rest.' },
      { phase: 'zeroshot', q: 'How does CLIP classify an image into classes it was never trained on?', options: ['It compares the image with a caption written for each class and picks the most similar', 'It adds a new output layer and trains it', 'It generates the class name word by word', 'It looks the image up in its training set'], answer: 0, why: 'Class names are text, so the text encoder turns them into vectors in the same space as images.' },
    ],
    recap: [
      'In CLIP ViT-B/32, the image and text encoders each produce a 512-dimensional vector normalized to unit length.',
      'The contrastive loss rewards matched pairs in both image-to-text and text-to-image comparisons.',
      'Captions can serve as class labels. In this checkpoint the scale on cosine similarity is 100, equivalent to a softmax temperature of 0.01.',
    ],
  },
  dit: {
    refs: [["Peebles & Xie 2022, Scalable Diffusion Models with Transformers (DiT)", "https://arxiv.org/abs/2212.09748"], ["Ho et al. 2020, Denoising Diffusion Probabilistic Models", "https://arxiv.org/abs/2006.11239"], ["Ho & Salimans 2022, Classifier-Free Diffusion Guidance", "https://arxiv.org/abs/2207.12598"], ["facebook/DiT-XL-2-256 model weights", "https://huggingface.co/facebook/DiT-XL-2-256"]],
    code: {
      lines: [
        '# the DiT block: the timestep and class set LayerNorm\'s scale and shift, and a gate',
        'c = t_embedder(t) + y_embedder(y)                        # (1152,)',
        'shift1, scale1, gate1, shift2, scale2, gate2 = adaLN_modulation(c).chunk(6)',
        'x = x + gate1 * attn(layer_norm(x) * (1 + scale1) + shift1)',
        'x = x + gate2 * mlp(layer_norm(x) * (1 + scale2) + shift2)',
        '# training: add noise at a random t, predict it',
        'x_t = alpha_bar[t].sqrt() * x0 + (1 - alpha_bar[t]).sqrt() * eps',
        'loss = F.mse_loss(model(x_t, t, y), eps)',
        '# sampling: 250 steps, each a full forward pass (twice with guidance)',
        'for t in reversed(steps): x = p_sample(model, x, t, y)',
      ],
      at: { blocks: [0, 1, 2, 3, 4], noise: [5, 6, 7], latent: [], adaln: [0, 1, 2, 3, 4], sample: [8, 9] },
    },
    checks: [
      { phase: 'noise', q: 'What does DiT learn to predict?', options: ['The noise that was added to the image', 'The next token', 'The image’s class', 'A caption for the image'], answer: 0, why: 'The loss compares the model’s output with the noise ε that was mixed in; knowing the noise, you can remove it.' },
      { phase: 'adaln', q: 'In DiT, what sets each LayerNorm’s scale and shift?', options: ['A small network reading the timestep and the class', 'Fixed learned constants, as in GPT-2', 'The previous patch', 'Nothing: DiT has no LayerNorm'], answer: 0, why: 'adaLN-Zero computes γ, β and a gate α from c = emb(t) + emb(class), separately in every block.' },
    ],
    recap: [
      'DiT-XL/2 takes noisy latent patches as input and predicts noise and variance parameters.',
      'The timestep and class enter through adaLN-Zero: they set every block’s LayerNorm scale and shift and a gate on each sub-layer.',
      'In the example, sampling takes 250 denoising steps. Classifier-free guidance combines two predictions per step.',
    ],
  },
  mamba: {
    refs: [["Gu & Dao 2023, Mamba: Linear-Time Sequence Modeling with Selective State Spaces", "https://arxiv.org/abs/2312.00752"], ["Gu et al. 2021, Efficiently Modeling Long Sequences with Structured State Spaces (S4)", "https://arxiv.org/abs/2111.00396"], ["state-spaces/mamba-130m-hf model weights", "https://huggingface.co/state-spaces/mamba-130m-hf"]],
    code: {
      lines: [
        '# the Mamba block: one mixer where GPT-2 has attention and an MLP',
        'x, z = in_proj(rms_norm(u)).chunk(2, dim=-1)       # 768 → 2 × 1,536',
        'x = F.silu(causal_conv1d(x))                       # depthwise, width 4',
        'dt, B, C = x_proj(x).split([48, 16, 16], dim=-1)   # all three depend on the token',
        'dt = F.softplus(dt_proj(dt))                       # Δ: a step size per channel',
        'A = -torch.exp(A_log)                              # (1536, 16) learned decay rates',
        'for t in range(T):                                 # the selective scan',
        '    h = torch.exp(dt[t, :, None] * A) * h + dt[t, :, None] * B[t] * x[t, :, None]',
        '    y[t] = (h * C[t]).sum(-1) + D * x[t]',
        'u = u + out_proj(y * F.silu(z))',
      ],
      at: { blocks: [0, 1, 2, 9], cost: [6, 7], scan: [5, 6, 7, 8], select: [3, 4, 7], predict: [] },
    },
    checks: [
      { phase: 'cost', q: 'As the text gets longer, how much does Mamba keep in memory to predict the next token?', options: ['The same amount at any length: a fixed-size state', 'More with every token, like a KV cache', 'Nothing at all', 'The whole text'], answer: 0, why: 'Everything earlier tokens contributed is folded into the state, 16 numbers per channel plus 3 inputs for the convolution.' },
      { phase: 'select', q: 'In Mamba, what does a large step size Δ on a token do?', options: ['Writes that token strongly into the state and forgets more of the past', 'Skips the token', 'Makes the model wider', 'Nothing: Δ is fixed after training'], answer: 0, why: 'The old state is multiplied by e^(ΔA), which shrinks as Δ grows, while the input enters with weight Δ·B.' },
    ],
    recap: [
      'Mamba replaces attention with a selective state-space scan: a fixed-size state updated once per token.',
      'Its step size Δ and its B and C depend on the input, so it chooses per token what to write and what to keep.',
      'For a fixed model, the scan’s work is linear in sequence length. The recurrent and convolution states have fixed size during decoding.',
    ],
  },
  textdiffusion: {
    refs: [["Sahoo et al. 2024, Simple and Effective Masked Diffusion Language Models (MDLM)", "https://arxiv.org/abs/2406.07524"], ["Austin et al. 2021, Structured Denoising Diffusion Models in Discrete State-Spaces (D3PM)", "https://arxiv.org/abs/2107.03006"], ["Lou et al. 2023, Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution (SEDD)", "https://arxiv.org/abs/2310.16834"], ["Nie et al. 2025, Large Language Diffusion Models (LLaDA)", "https://arxiv.org/abs/2502.09992"]],
    code: {
      lines: [
        '# training: hide a random share t of the tokens, ask for all of them',
        't = uniform(0, 1); z = where(rand(L) < t, MASK, x)',
        'loss = (cross_entropy(model(z), x) * (z == MASK)).sum() / t',
        '# sampling: from all masks, unmask a share per step',
        'z = full(L, MASK)',
        'for t, s in zip(times[:-1], times[1:]):        # 1 → 0',
        '    probs = softmax(model(z))                  # every position at once, no causal mask',
        '    unmask = (z == MASK) & (rand(L) < (t - s) / t)',
        '    z = where(unmask, sample(probs), z)        # a token, once unmasked, is kept',
      ],
      at: { order: [4, 5, 8], train: [1, 2], step: [6, 7, 8], attn: [6], steps: [5, 7] },
    },
    checks: [
      { phase: 'step', q: 'In a step of this sampler, which masked tokens get unmasked?', options: ['A random share of them: each with probability (t − s) / t', 'The ones the model is most confident about', 'Always the leftmost ones', 'All of them, every step'], answer: 0, why: 'This sampler flips a coin for each masked position; confidence decides what the token becomes, not when. Other samplers do unmask the most confident first.' },
      { phase: 'steps', q: 'Why do samples get worse when 32 tokens are written in 2 steps instead of 32?', options: ['Tokens unmasked in the same step are sampled without seeing each other', 'The model has fewer parameters at 2 steps', 'The tokenizer changes', 'The mask token runs out'], answer: 0, why: 'Each position is sampled from its own distribution given the input of that pass; two tokens chosen together can each be likely alone and wrong together.' },
    ],
    recap: [
      'MDLM learns to recover hidden tokens at varying masking rates. In this example generation starts with every position masked.',
      'Changing a token can change hidden states on either side. This sampler recomputes the sequence at each step.',
      'Positions filled in the same step use the same earlier context. More steps give later choices more of the completed text to work with.',
    ],
  },
  hybrid: {
    refs: [["DeepSeek-AI 2026, DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence", "https://arxiv.org/abs/2606.19348"], ["Google 2026, Gemma 4 model card", "https://ai.google.dev/gemma/docs/core/model_card_4"], ["Moonshot AI 2026, Kimi K3", "https://github.com/MoonshotAI/Kimi-K3"], ["Jiang et al. 2023, Mistral 7B (sliding-window attention)", "https://arxiv.org/abs/2310.06825"]],
    code: {
      lines: [
        '# what one layer caches for a sequence of n tokens, by its kind',
        'full       = n * per_token                          # every key and value',
        'sliding    = min(n, window) * per_token             # only the last `window` tokens',
        'compressed = min(n, window) * per_token + (n // ratio) * per_entry',
        'linear     = state_size                             # the same, whatever n',
        'kv(n) = sum(cache(layer, n) for layer in layers)    # a hybrid: the kinds differ by layer',
        'reach = k * (window - 1) + 1                        # tokens the last one has heard of after k window layers',
      ],
      at: { wall: [1, 5], kinds: [1, 2, 3, 4], mix: [5], reach: [6], cache: [5] },
    },
    checks: [
      { phase: 'kinds', q: 'A sliding-window layer has a window of 1,024 tokens. How many keys and values does it hold at 100,000 tokens?', options: ['1,024 tokens’ worth: it stops growing at its window', '100,000 tokens’ worth', 'None', '100,000 ÷ 1,024 tokens’ worth'], answer: 0, why: 'The layer only attends to the last 1,024 tokens, so older keys and values can be dropped; its cache is flat from then on.' },
      { phase: 'reach', q: 'If most layers only see a window, how can the last token use something written 100,000 tokens earlier?', options: ['Through the layers that still reach everything: full, compressed or linear ones', 'It cannot reach that far', 'The window grows during generation', 'The tokenizer repeats old tokens'], answer: 0, why: 'Window layers handle what is nearby; the few full layers, or a compressed or linear layer’s summary of the past, carry what is far away.' },
    ],
    recap: [
      'Full self-attention usually stores a key and a value for each token, KV head and layer. The cache grows with the sequence length.',
      'Hybrid models combine different attention mechanisms across layers. Depending on the layer, they may retain a full history, a sliding window, compressed entries or a fixed-size state.',
      'Stacking sliding-window layers expands the receptive field. Full-attention layers can access the entire prefix directly.',
    ],
  },
  compare: {
    refs: [["Ainslie et al. 2023, GQA: Training Generalized Multi-Query Transformer Models", "https://arxiv.org/abs/2305.13245"], ["DeepSeek-AI 2024, DeepSeek-V2 (multi-head latent attention)", "https://arxiv.org/abs/2405.04434"], ["Jiang et al. 2023, Mistral 7B (sliding-window attention)", "https://arxiv.org/abs/2310.06825"], ["DeepSeek-AI 2026, DeepSeek-V4 (compressed attention)", "https://arxiv.org/abs/2606.19348"], ["OpenAI 2025, gpt-oss-120b & gpt-oss-20b model card", "https://arxiv.org/abs/2508.10925"], ["Hugging Face, reading a safetensors header (how these checkpoints were read)", "https://huggingface.co/docs/safetensors/metadata_parsing"]],
    code: {
      lines: [
        '# every number on this page, from the model’s own files on the Hub',
        "cfg = json.load(open(hf_hub_download(repo, 'config.json')))",
        "n = struct.unpack('<Q', get_range(url, 0, 7))[0]           # a safetensors header's length",
        'header = json.loads(get_range(url, 8, 7 + n))              # every tensor: name, dtype, shape',
        'params = sum(prod(t["shape"]) for name, t in header.items() if not is_scale(name))',
        'idle = routed_experts * (1 - top_k / n_experts)           # stored, not used by this token',
        'active = params - idle',
        'per_token = 2 * kv_heads * head_dim                        # a full layer; MLA: latent + rope key',
        'kv(n) = sum(min(n, window) * per_token + n // ratio * entry or state for layer in layers)',
      ],
      at: { diff: [0, 1], layers: [1], heads: [7], mlp: [5], params: [2, 3, 4, 5, 6], kv: [7, 8] },
    },
    checks: [
      { phase: 'params', q: 'Kimi K2 stores about 1T parameters. Roughly how many does one token run through?', options: ['About 33B: the shared parts plus 8 of 384 experts per layer', 'All 1T', 'About 1B', 'Half of them'], answer: 0, why: 'Each MoE layer sends a token to 8 of its 384 routed experts plus one shared expert; the idle experts sit in memory but are not computed.' },
      { phase: 'kv', q: 'Once its local windows are full, why does the KV cache of gpt-oss-120b grow at half the rate of an all-full-attention model with the same dimensions?', options: ['Half its layers use a sliding window of 128 tokens and stop growing', 'It stores the cache in 8 bits', 'It has no attention at all', 'Its vocabulary is larger'], answer: 0, why: 'Its sliding-window layers keep only the last 128 tokens, so past that only its 18 full layers add to the cache.' },
    ],
    recap: [
      'Compare how each model mixes positions, processes features in the MLP and represents position. These choices can differ from layer to layer.',
      'An MoE layer stores all expert weights but routes each token to a subset. The other experts still occupy memory.',
      'Cache capacity depends on layer type, context length, batch size and precision. Sliding windows cap the history in a layer. Recurrent linear attention keeps a fixed-size state.',
    ],
  },
  kvcache: {
    refs: [["Pope et al. 2022, Efficiently Scaling Transformer Inference", "https://arxiv.org/abs/2211.05102"], ["Williams et al. 2009, Roofline: an insightful visual performance model", "https://doi.org/10.1145/1498765.1498785"]],
    code: {
      lines: [
        '# prefill: the whole prompt in one pass; every layer keeps its K and V',
        'k, v = ln_1(x) @ W_k + b_k, ln_1(x) @ W_v + b_v      # (prompt_len, 64) per head',
        'cache[layer] = (k, v)',
        '# decode: one token per step',
        'q, k_new, v_new = (ln_1(x_t) @ W) .split(768)          # just the new token',
        'K = torch.cat([cache_k, k_new]); V = torch.cat([cache_v, v_new])',
        'w = F.softmax(q @ K.T / 8, dim=-1)                    # one row of scores',
        'out = w @ V',
      ],
      at: { loop: [2, 5], prefill: [0, 1, 2], step: [3, 4, 5, 6, 7], size: [2], bound: [1, 4] },
    },
    checks: [
      { phase: 'step', q: 'During a decode step, how many rows of keys does each layer and head compute?', options: ['One, for the new token; the rest come from the cache', 'One for every token so far', 'None', 'One for each prompt token'], answer: 0, why: 'Earlier tokens’ keys and values do not change, so only the new token’s are computed and appended.' },
      { phase: 'bound', q: 'Why is a decode step at batch size 1 limited by memory rather than compute?', options: ['It reads every weight to produce one token, so it does few FLOPs per byte', 'It needs more FLOPs than prefill', 'The cache lives on disk', 'Softmax is slow'], answer: 0, why: 'About 2 FLOPs per 2-byte weight: 1 FLOP per byte, far below the 156 an A100 needs to be compute-bound.' },
    ],
    recap: [
      'In GPT-2, previously computed keys and values stay valid when the model appends a new token.',
      'Prefill processes the prompt. During ordinary decoding, each new query attends to cached keys and combines their values.',
      'Longer sequences need more space for full attention. Small-batch decoding often hits the memory bandwidth limit.',
    ],
  },
  flashattention: {
    refs: [["Dao et al. 2022, FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", "https://arxiv.org/abs/2205.14135"], ["Dao 2023, FlashAttention-2", "https://arxiv.org/abs/2307.08691"], ["Milakov & Gimelshein 2018, Online normalizer calculation for softmax", "https://arxiv.org/abs/1805.02867"]],
    code: {
      lines: [
        '# standard: three kernels, S and P (N × N) go through HBM',
        'S = Q @ K.T / sqrt(d); P = softmax(S); O = P @ V',
        '# FlashAttention: one kernel; for each block of queries, stream K and V',
        'for i in query_blocks:                          # Q_i stays in SRAM',
        '    m, l, acc = -inf, 0, 0',
        '    for j in key_blocks:                        # K_j, V_j loaded into SRAM',
        '        s = Q[i] @ K[j].T / sqrt(d)             # one tile, never written out',
        '        m_new = max(m, s.max(-1))',
        '        p = exp(s - m_new)',
        '        l = exp(m - m_new) * l + p.sum(-1)',
        '        acc = exp(m - m_new) * acc + p @ V[j]',
        '        m = m_new',
        '    O[i] = acc / l                              # exactly softmax(S) @ V',
      ],
      at: { memory: [], standard: [0, 1], online: [7, 8, 9], tiles: [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], io: [2, 12] },
    },
    checks: [
      { phase: 'tiles', q: 'Does FlashAttention give a different (approximate) result from ordinary attention?', options: ['No: it is exact, only the order of operations changes', 'Yes: it drops small attention weights', 'Yes: it uses lower precision', 'Only for long sequences'], answer: 0, why: 'The online softmax rescales partial sums exactly; the output matches ordinary attention up to floating-point rounding.' },
      { phase: 'io', q: 'What does FlashAttention avoid storing?', options: ['The N × N score and weight matrices', 'The keys and values', 'The model weights', 'The output'], answer: 0, why: 'Each tile of scores lives only in SRAM, so attention’s memory grows with N rather than N².' },
    ],
    recap: [
      'Moving intermediate matrices between HBM and on-chip SRAM can cost more time than the arithmetic.',
      'FlashAttention computes attention in tiles held in SRAM, with an online softmax that rescales running sums.',
      'Tiling avoids writing the full N × N attention matrices to HBM. The result matches standard attention up to floating-point rounding.',
    ],
  },
  prefix: {
    refs: [["Kwon et al. 2023, Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM)", "https://arxiv.org/abs/2309.06180"], ["Zheng et al. 2024, SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention)", "https://arxiv.org/abs/2312.07104"], ["vLLM documentation, Automatic Prefix Caching", "https://docs.vllm.ai/en/latest/design/prefix_caching.html"]],
    code: {
      lines: [
        'key = SEED; keys = []',
        'for block in full_blocks(prompt_ids, 16):    # a block not yet full is not kept',
        '    key = hash(key, block); keys.append(key)',
        'found = 0',
        'for key in keys:                             # stop at the first key not in the cache',
        '    if key not in cache: break',
        '    found += 1',
        'found = min(found, (len(prompt_ids) - 1) // 16)  # vLLM always computes the last token',
        'prefill(prompt_ids[found * 16:])              # the rest is computed and its blocks are added',
      ],
      at: { shared: [8], blocks: [0, 1, 2], order: [3, 4, 5, 6], agent: [3, 4, 5, 6, 7, 8], save: [8] },
    },
    checks: [
      { phase: 'order', q: 'Two requests differ only in a timestamp on the first line of the system prompt. How much can the second reuse?', options: ['Almost nothing: every block after the timestamp has a new key', 'Everything but the timestamp', 'Half of the prompt', 'All of it'], answer: 0, why: 'A block’s key covers every token before it, so one changed token makes every later key new.' },
      { phase: 'blocks', q: 'Why is a block’s key a hash of the previous key and its own tokens, not of its own tokens alone?', options: ['So that equal keys mean the whole prefix up to that block is equal', 'To make the hash faster', 'Because blocks are stored in order', 'So that blocks can be evicted'], answer: 0, why: 'The KV of a block depends on every token before it, so two blocks with the same tokens after different prefixes hold different values.' },
    ],
    recap: [
      'A server can reuse cached blocks for an identical prompt prefix. The rest of the prompt still needs prefill.',
      'vLLM uses the block’s tokens and its parent hash to identify a prefix. SGLang’s RadixAttention organizes shared prefixes in a radix tree.',
      'When the task allows it, put stable instructions before changing fields. A timestamp near the start can shorten the reusable prefix.',
    ],
  },
  structured: {
    refs: [["Willard & Louf 2023, Efficient Guided Generation for Large Language Models (Outlines)", "https://arxiv.org/abs/2307.09702"], ["Dong et al. 2024, XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models", "https://arxiv.org/abs/2411.15100"], ["Geng et al. 2023, Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning", "https://arxiv.org/abs/2305.13971"]],
    code: {
      lines: [
        'state = automaton(schema).start',
        'while True:',
        '    logp = model(prompt + text)                  # one forward pass, as always',
        '    for tok in vocabulary:                        # the mask: which tokens keep the text valid',
        '        if not state.accepts(tok.text): logp[tok] = -inf',
        '    if not state.done: logp[END] = -inf          # stop only when the document is complete',
        '    tok = argmax(logp)                            # or sample from the renormalized rest',
        '    if tok == END: break',
        '    text += tok.text; state = state.feed(tok.text)',
      ],
      at: { ask: [2], grammar: [0, 8], mask: [3, 4, 5, 6], steps: [1, 2, 3, 4, 5, 6, 7, 8], truth: [6] },
    },
    checks: [
      { phase: 'mask', q: 'What does the mask do to a token the schema does not allow at this step?', options: ['Sets its probability to 0 before the pick', 'Lowers its probability a little', 'Asks the model again', 'Lets it through and fixes the text afterwards'], answer: 0, why: 'Its logit becomes −∞, so after the softmax it has probability 0 and the rest are renormalized.' },
      { phase: 'truth', q: 'GPT-2 small with the mask wrote valid JSON with the wrong values. Why?', options: ['The mask fixes only the format; the values are still the model’s guesses', 'The schema was wrong', 'Masking makes models less accurate', 'JSON cannot hold the right values'], answer: 0, why: 'The mask only removes tokens that would break the format. Among the allowed ones the model still picks what it thinks is likely, and GPT-2 small does not know the answer.' },
    ],
    recap: [
      'Asked for JSON in words, a model can still add a code fence or a sentence, and a program that parses the reply fails.',
      'Here the decoder tests possible continuations against a state machine and masks tokens that would violate its grammar.',
      'A valid JSON object can still contain incorrect values. Check the content separately.',
    ],
  },
  pagedattention: {
    refs: [["Kwon et al. 2023, Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM)", "https://arxiv.org/abs/2309.06180"]],
    code: {
      lines: [
        '# the KV cache as a pool of fixed-size blocks',
        'free = list(range(num_blocks)); block_table = {seq: [] for seq in running}',
        '# before writing token t of a sequence, make sure its block exists',
        'if t % BLOCK == 0: block_table[seq].append(free.pop())',
        'b = block_table[seq][t // BLOCK]; kv[b, t % BLOCK] = (k, v)',
        '# attention gathers the sequence\'s blocks through its table',
        'K = torch.cat([kv_k[b] for b in block_table[seq]])',
        '# sharing: forked sequences copy the table, not the blocks',
        'block_table[child] = list(block_table[parent]); ref[b] += 1 for each b',
        'if ref[b] > 1 and writing: b = copy_block(b); ref[b_old] -= 1',
      ],
      at: { waste: [], blocks: [0, 1, 2, 3, 4], kernel: [5, 6], share: [7, 8, 9], sim: [1, 3] },
    },
    checks: [
      { phase: 'blocks', q: 'With PagedAttention, how much KV memory can a request waste?', options: ['At most the unfilled part of its last block', 'Its maximum length minus its current length', 'Nothing at all', 'Half of its blocks'], answer: 0, why: 'Blocks are handed out one at a time as the sequence grows, so only the last, partly filled block has empty slots.' },
      { phase: 'share', q: 'Two samples share a prompt block that is only partly full. What happens when one of them writes its next token?', options: ['It copies the block first, then writes into its own copy', 'It overwrites the shared block', 'Both samples stop', 'The prompt is recomputed'], answer: 0, why: 'Copy-on-write: a block with a reference count above 1 is copied before it is changed, so the other sample still sees the original.' },
    ],
    recap: [
      'Reserving the maximum possible cache for every request can leave less space for concurrent requests.',
      'PagedAttention stores the cache in small blocks allocated on demand and found through a block table.',
      'Sequences can share blocks until a write requires a private copy. The space saved may let more requests run at once.',
    ],
  },
  batching: {
    refs: [["Yu et al. 2022, Orca: A Distributed Serving System for Transformer-Based Generative Models (OSDI)", "https://www.usenix.org/conference/osdi22/presentation/yu"], ["Agrawal et al. 2023, SARATHI: chunked prefills", "https://arxiv.org/abs/2308.16369"], ["Kwon et al. 2023, vLLM", "https://arxiv.org/abs/2309.06180"]],
    code: {
      lines: [
        '# static batching: run a batch to completion',
        'while batch: step(batch); batch = [r for r in batch if not r.done] or next_batch()',
        '# continuous batching: reschedule every iteration',
        'while True:',
        '    running = [r for r in running if not r.done]           # finished ones leave now',
        '    while waiting and len(running) < max_batch and fits(waiting[0]):',
        '        running.append(waiting.pop(0))                     # its prefill joins this step',
        '    step(running)                                          # one token for each',
        '# chunked prefill: cap the prompt tokens per step',
        'budget = 128; chunk = prompt[done:done + budget]',
      ],
      at: { why: [7], static: [0, 1], continuous: [2, 3, 4, 5, 6, 7], compare: [4, 5, 6], chunked: [8, 9] },
    },
    checks: [
      { phase: 'why', q: 'In this estimate, why does decoding a batch of 32 sequences take about as long per step as decoding one sequence?', options: ['Both read all the weights once, and that reading dominates the time', 'The GPU runs 32 copies of the model', 'Longer batches skip layers', 'It does not: it takes 32 times as long'], answer: 0, why: 'The estimate assumes that weight reads dominate both batches. Reading more KV cache data or doing more arithmetic can change the result.' },
      { phase: 'continuous', q: 'What does continuous batching change?', options: ['A finished request leaves and a waiting one joins after every step', 'Every request gets its own GPU', 'Requests are sorted by length first', 'The batch size grows every step'], answer: 0, why: 'Scheduling after each iteration lets a waiting request use a newly available slot without waiting for the whole batch.' },
    ],
    recap: [
      'Batching can increase throughput by spreading the cost of reading weights across many sequences.',
      'Static batching waits for a whole batch to finish. Continuous batching can refill slots after each step.',
      'Chunked prefill spreads a long prompt across steps. This can reduce delays for ongoing requests while delaying the new request’s first token.',
    ],
  },
  speculative: {
    refs: [["Leviathan et al. 2022, Fast Inference from Transformers via Speculative Decoding", "https://arxiv.org/abs/2211.17192"], ["Chen et al. 2023, Accelerating Large Language Model Decoding with Speculative Sampling", "https://arxiv.org/abs/2302.01318"], ["distilbert/distilgpt2, the draft model", "https://huggingface.co/distilbert/distilgpt2"]],
    code: {
      lines: [
        '# one round of greedy speculative decoding',
        'draft = []',
        'for _ in range(k): draft.append(small(ctx + draft).argmax())    # k cheap passes',
        'picks = large(ctx + draft).argmax(-1)[-k-1:]                     # one pass checks all k',
        'n = 0',
        'while n < k and draft[n] == picks[n]: n += 1',
        'ctx += draft[:n] + [picks[n]]                                    # at least one new token',
        '# sampling: accept x with probability min(1, p(x) / q(x))',
        'if random() < min(1, p[x] / q[x]): keep(x)',
        'else: x = sample(normalize(max(0, p - q))); stop',
      ],
      at: { idea: [2, 3], round: [1, 2, 3, 4, 5, 6], run: [6], sampling: [7, 8, 9], speedup: [3] },
    },
    checks: [
      { phase: 'round', q: 'The draft guesses 4 tokens and GPT-2 agrees with the first 2. How many tokens does the round add?', options: ['3: the 2 agreed guesses plus GPT-2’s own token', '2', '4', '1'], answer: 0, why: 'At the first disagreement GPT-2’s own choice is used, so a round always adds the accepted prefix plus one token.' },
      { phase: 'run', q: 'Does this greedy speculative run produce different text from greedy decoding with the target alone?', options: ['No: every token is checked by the large model', 'Yes: it mixes in the small model’s choices', 'Only in the first round', 'Only for long outputs'], answer: 0, why: 'The verifier keeps only the matching prefix and supplies the next token. With the same greedy choices, the output matches the target’s own sequence.' },
    ],
    recap: [
      'When weight reads dominate, a target model can check several proposed tokens for about the cost of decoding one.',
      'In greedy verification, keep the draft’s matching prefix and take the next token from the target.',
      'Speculative sampling preserves the target distribution with an acceptance test and a correction step. Speed depends on acceptance rates and drafting cost.',
    ],
  },
  quantization: {
    refs: [["Dettmers et al. 2022, LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale", "https://arxiv.org/abs/2208.07339"], ["Frantar et al. 2022, GPTQ", "https://arxiv.org/abs/2210.17323"], ["Lin et al. 2023, AWQ: Activation-aware Weight Quantization", "https://arxiv.org/abs/2306.00978"], ["Xiao et al. 2022, SmoothQuant", "https://arxiv.org/abs/2211.10438"]],
    code: {
      lines: [
        '# absmax, symmetric: one scale per group of weights',
        'q = 2 ** (bits - 1) - 1                          # 127 for int8, 7 for int4',
        'W = W.reshape(out_features, -1, group)            # groups of 128 along the input',
        'scale = W.abs().amax(dim=-1, keepdim=True) / q',
        'codes = torch.round(W / scale).clamp(-q, q).to(torch.int8)',
        '# at inference: dequantize on the fly (weight-only) and multiply in 16-bit',
        'y = x @ (codes * scale).reshape(out_features, -1).T',
      ],
      at: { formats: [], round: [0, 1, 3, 4], scales: [2, 3], outliers: [3], effect: [5, 6] },
    },
    checks: [
      { phase: 'scales', q: 'Why does int4 with one scale per matrix break GPT-2, while int4 in groups of 128 works?', options: ['One scale is set by the largest weight in the matrix, leaving most weights on one or two levels', 'Groups use more bits per weight', 'Per-tensor scales are stored in lower precision', 'The groups skip the largest weights'], answer: 0, why: 'With 15 levels spread over the range of the single largest weight, typical weights round to 0 or ±1 level; small groups set the grid by their own local maximum.' },
      { phase: 'outliers', q: 'Why are activations harder to quantize than weights?', options: ['A few dimensions are much larger than the rest, and they stretch the grid', 'Activations are always negative', 'Activations change size during training only', 'There are fewer activations than weights'], answer: 0, why: 'With one scale per vector, a single large value makes the step between levels large, so most ordinary values round to zero.' },
    ],
    recap: [
      'Ignoring scales and metadata, 8-bit and 4-bit weights use half and a quarter of the space required by 16-bit weights.',
      'A separate scale for each channel or group can reduce rounding error, at the cost of storing more scales.',
      'For the GPT-2 paragraph tested here, per-channel INT8 changes perplexity very little. The result depends on the model, text and quantization scheme.',
    ],
  },
  llama: {
    refs: [["Touvron et al. 2023, LLaMA", "https://arxiv.org/abs/2302.13971"], ["Llama Team 2024, The Llama 3 Herd of Models", "https://arxiv.org/abs/2407.21783"], ["Su et al. 2021, RoFormer (RoPE)", "https://arxiv.org/abs/2104.09864"], ["Zhang & Sennrich 2019, Root Mean Square Layer Normalization", "https://arxiv.org/abs/1910.07467"], ["Shazeer 2020, GLU Variants Improve Transformer (SwiGLU)", "https://arxiv.org/abs/2002.05202"], ["Ainslie et al. 2023, GQA", "https://arxiv.org/abs/2305.13245"]],
    code: {
      lines: [
        '# RMSNorm',
        'x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * self.weight',
        '# RoPE, inside attention: rotate each pair of q and k by position × θ',
        'q, k = apply_rotary_pos_emb(q, k, cos, sin)',
        '# GQA: 8 key/value heads serve 32 query heads',
        'k, v = repeat_kv(k, 4), repeat_kv(v, 4)',
        '# SwiGLU MLP',
        'y = self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))',
        '# the block, shaped like GPT-2\'s',
        'h = x + self.self_attn(self.input_layernorm(x))',
        'out = h + self.mlp(self.post_attention_layernorm(h))',
      ],
      at: { blocks: [8, 9, 10], rope: [2, 3], rms: [0, 1], swiglu: [6, 7], gqa: [4, 5] },
    },
    checks: [
      { phase: 'gqa', q: 'With 32 query heads and 8 key/value heads, how much smaller is the KV cache than with one key/value head per query head?', options: ['4 ×', '8 ×', '32 ×', 'The same size'], answer: 0, why: 'The cache stores keys and values only: 8 heads instead of 32 is 4 × less.' },
    ],
    recap: [
      'GPT-2 and Llama 3 both normalize the input to each residual branch.',
      'RoPE rotates queries and keys according to position. RMSNorm scales by the root mean square without subtracting the mean.',
      'SwiGLU gates the MLP, and GQA shares keys and values to shrink the KV cache.',
    ],
  },
  incontext: {
    refs: [["Brown et al. 2020, Language Models are Few-Shot Learners", "https://arxiv.org/abs/2005.14165"], ["Olsson et al. 2022, In-context Learning and Induction Heads", "https://arxiv.org/abs/2209.11895"], ["Zhao et al. 2021, Calibrate Before Use: Improving Few-Shot Performance of Language Models", "https://arxiv.org/abs/2102.09690"], ["Ouyang et al. 2022, Training language models to follow instructions (InstructGPT)", "https://arxiv.org/abs/2203.02155"], ["Qwen Team 2025, Qwen3 Technical Report", "https://arxiv.org/abs/2505.09388"]],
    code: {
      lines: [
        "examples = [('France', 'Paris'), ('Japan', 'Tokyo'), ('Italy', 'Rome')]",
        "prompt = ''.join(f'{c}: {a}\\n' for c, a in examples) + 'Egypt:'",
        'ids = tokenizer(prompt, return_tensors="pt").input_ids     # no training: the weights stay as they are',
        'probs = model(ids).logits[0, -1].softmax(-1)              # the next token after "Egypt:"',
        "probs[tokenizer(' Cairo').input_ids[0]]                   # 0.1% with no examples, 58% with one",
        '# an instruction-tuned model reads its chat template instead of examples',
        "text = tokenizer.apply_chat_template([{'role': 'user', 'content': question}],",
        '                                     add_generation_prompt=True, enable_thinking=False, tokenize=False)',
      ],
      at: { zero: [2, 3, 4], shots: [0, 1, 4], program: [0, 1], copy: [3], bias: [0, 1, 4], instruct: [5, 6, 7] },
    },
    checks: [
      { phase: 'shots', q: 'What happens to GPT-2’s weights when examples are added to the prompt?', options: ['Nothing: only the context changes', 'They are updated once per example', 'The last layer is fine-tuned on the examples', 'They are reset to their initial values'], answer: 0, why: 'In-context learning uses the same forward pass on a longer prompt; no gradient is computed and no weight changes.' },
      { phase: 'copy', q: 'From the last “:”, where does the copying head put most of its attention?', options: ['On the answers after the earlier colons, most on the latest', 'On the country names', 'On the first token', 'Evenly on every token'], answer: 0, why: 'It attends to the tokens that followed earlier copies of the current token, which is what an induction head does, and weights recent ones more.' },
    ],
    recap: [
      'Examples in a prompt can change a model’s prediction while its weights stay fixed.',
      'An induction head can attend to tokens that followed an earlier match. The choice and order of examples can bias the answer.',
      'On this question the instruction-tuned model answers without examples. Examples can still specify the task or the desired format.',
    ],
  },
  reasoning: {
    refs: [["Qwen Team 2025, Qwen3 Technical Report (thinking modes, Thinking Mode Fusion, budget control, distillation)", "https://arxiv.org/abs/2505.09388"], ["Wei et al. 2022, Chain-of-Thought Prompting Elicits Reasoning in Large Language Models", "https://arxiv.org/abs/2201.11903"], ["Wang et al. 2022, Self-Consistency Improves Chain of Thought Reasoning in Language Models", "https://arxiv.org/abs/2203.11171"], ["Muennighoff et al. 2025, s1: Simple test-time scaling (budget forcing)", "https://arxiv.org/abs/2501.19393"], ["Shao et al. 2024, DeepSeekMath (GRPO)", "https://arxiv.org/abs/2402.03300"]],
    code: {
      lines: [
        "msgs = [{'role': 'user', 'content': question}]",
        'off = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=False)',
        "#   ... '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n'    the empty think block, prefilled",
        'on = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=True, tokenize=False)',
        "#   ... '<|im_start|>assistant\\n'                             the model opens <think> itself",
        'model.generate(ids(off), do_sample=False)                                        # greedy: one answer token',
        'model.generate(ids(on), do_sample=True, temperature=0.6, top_k=20, top_p=0.95)   # <think> … </think> answer',
        '# budget forcing: keep the first n thought tokens, then close the thought with an instruction adapted from the Qwen3 report',
        "stop = '\\n\\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\\n</think>\\n\\n'   # the report writes '</think>.'",
        'probs = model(ids(on + thought[:n] + stop)).logits[0, -1].softmax(-1)          # the first answer token',
      ],
      at: { direct: [0, 1, 2, 5], think: [3, 4, 6], trace: [6], budget: [7, 8, 9], cost: [6], origin: [1, 3] },
    },
    checks: [
      { phase: 'think', q: 'What switches Qwen3’s thinking off?', options: ['An empty <think></think> block already written into the prompt', 'A second set of weights', 'A lower temperature', 'A shorter context window'], answer: 0, why: 'Both modes are one model. With the empty block prefilled, the next token is the answer; without it, the model writes <think> and a thought first.' },
      { phase: 'trace', q: 'While it writes “Wait, let me count again”, what is the model doing?', options: ['Predicting one next token at a time, as always', 'Running a separate checker on its answer', 'Searching over several answers in parallel', 'Updating its weights'], answer: 0, why: 'Every token of the thought is one sample from the next-token distribution. What it wrote earlier is in the context, so later tokens can build on it.' },
    ],
    recap: [
      'In thinking mode, this Qwen3 model generates a reasoning trace inside <think> tags and uses that text as context for its answer.',
      'An empty thinking block requests a direct reply in this template. Truncating a generated trace at different points can change the answer.',
      'Each extra reasoning token requires decoding and adds to the KV cache. Voting across samples also adds the cost of generating each sample.',
    ],
  },
  react: {
    refs: [["Yao et al. 2022, ReAct: Synergizing Reasoning and Acting in Language Models", "https://arxiv.org/abs/2210.03629"], ["Schick et al. 2023, Toolformer", "https://arxiv.org/abs/2302.04761"], ["Qwen Team 2025, Qwen3 Technical Report", "https://arxiv.org/abs/2505.09388"]],
    code: {
      lines: [
        'while True:',
        "    out = llm.generate(context, stop=['\\nObservation'])     # a Thought and an Action, then stop",
        '    context += out',
        "    name, arg = re.search(r'Action \\d+: (\\w+)\\[(.*)\\]', out).groups()",
        "    if name == 'finish': return arg",
        '    result = TOOLS[name](arg)                                # the program runs the tool, not the model',
        "    context += f'\\nObservation {k}: {result}\\nThought {k + 1}:'",
      ],
      at: { prompt: [], step: [1], observe: [1, 3, 5, 6], trace: [0, 1, 2, 3, 4, 5, 6], context: [2, 6], unstopped: [1] },
    },
    checks: [
      { phase: 'observe', q: 'Who runs the lookup?', options: ['The program around the model, after it stops the text', 'The model, inside its forward pass', 'The tokenizer', 'The KV cache'], answer: 0, why: 'The model only writes text naming a tool; the loop parses that text, calls the function and appends what it returns.' },
      { phase: 'unstopped', q: 'Why stop generation at “Observation”?', options: ['To let the program insert the tool result', 'To save memory', 'The model cannot write that word', 'To clear the KV cache'], answer: 0, why: 'If generation continues, the model can invent a plausible result. Stopping at the marker lets the program insert the actual observation.' },
    ],
    recap: [
      'Each round adds a Thought, an Action and the tool’s Observation to the ReAct trace.',
      'In this ReAct loop the host parses the model’s action, runs the tool and appends its result as the observation.',
      'Stopping at the observation marker gives the host a chance to insert the actual result. A cached prefix can save work on the next call.',
    ],
  },
  toolcalling: {
    refs: [["Schick et al. 2023, Toolformer: Language Models Can Teach Themselves to Use Tools", "https://arxiv.org/abs/2302.04761"], ["Qwen documentation, Function Calling", "https://qwen.readthedocs.io/en/latest/framework/function_call.html"], ["Willard & Louf 2023, Efficient Guided Generation for Large Language Models", "https://arxiv.org/abs/2307.09702"], ["JSON Schema", "https://json-schema.org"]],
    code: {
      lines: [
        "tools = [{'type': 'function', 'function': {'name': 'count_letter', 'parameters': {...}}}]",
        'text = tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True, enable_thinking=False, tokenize=False)',
        "out = generate(text)                    # '<tool_call>\\n{\"name\": \"count_letter\", \"arguments\": {...}}\\n</tool_call>'",
        "call = json.loads(re.search(r'<tool_call>(.*?)</tool_call>', out, re.S).group(1))",
        "jsonschema.validate(call['arguments'], schema)   # a malformed call never reaches the function",
        "result = FUNCTIONS[call['name']](**call['arguments'])",
        "messages += [{'role': 'assistant', 'tool_calls': [{'function': call}]}, {'role': 'tool', 'content': str(result)}]",
      ],
      at: { why: [], schema: [0, 1], call: [2], run: [3, 4, 5, 6], answer: [2, 6], constrain: [2] },
    },
    checks: [
      { phase: 'call', q: 'What does the model produce when it uses a tool?', options: ['Text: JSON between <tool_call> tags, which the program parses', 'A function call inside its own memory', 'A special vector the server decodes', 'Nothing; the server decides on its own'], answer: 0, why: 'The model only ever writes tokens. The call is text in an agreed format; running it is the program’s job.' },
      { phase: 'constrain', q: 'With constrained decoding, what happens to a token that cannot continue a valid call?', options: ['Its probability is set to zero before the next token is chosen', 'It is chosen less often', 'It is swapped for the nearest valid token afterwards', 'The whole call is retried'], answer: 0, why: 'Its logit is set to −∞, so after softmax it has probability zero and the remaining tokens are renormalised, as in a causal mask.' },
    ],
    recap: [
      'Qwen’s chat template puts each tool’s name, description and parameter schema into the system prompt.',
      'In this example the model generates a JSON call between <tool_call> tags. The host checks the arguments, runs the function and returns the result.',
      'Constraining the next token can enforce the call format. The host still needs to check whether the requested operation and arguments are appropriate.',
    ],
  },
  rag: {
    refs: [["Lewis et al. 2020, Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", "https://arxiv.org/abs/2005.11401"], ["Reimers & Gurevych 2019, Sentence-BERT", "https://arxiv.org/abs/1908.10084"], ["sentence-transformers/all-MiniLM-L6-v2, the embedding model used here", "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2"], ["Malkov & Yashunin 2016, HNSW approximate nearest neighbours", "https://arxiv.org/abs/1603.09320"], ["Kwon et al. 2023, Efficient Memory Management for Large Language Model Serving with PagedAttention", "https://arxiv.org/abs/2309.06180"]],
    code: {
      lines: [
        'embedder = SentenceTransformer("all-MiniLM-L6-v2")',
        'P = embedder.encode(passages, normalize_embeddings=True)       # once, ahead of time: (84, 384)',
        'q = embedder.encode(question, normalize_embeddings=True)       # (384,)',
        'scores = P @ q                                                  # cosine similarity, since both have length 1',
        'top = scores.argsort()[::-1][:3]',
        "context = '\\n'.join(f'[{i + 1}] {passages[j]}' for i, j in enumerate(top))",
        "answer = llm(f'Answer using only the context below.\\n\\nContext:\\n{context}\\n\\nQuestion: {question}')",
      ],
      at: { corpus: [1], embed: [0, 1, 2], map: [1], rank: [3, 4], prompt: [5, 6], answer: [6], miss: [3, 4, 6] },
    },
    checks: [
      { phase: 'rank', q: 'Why is the dot product enough to rank passages here?', options: ['Every vector was scaled to length 1, so the dot product is the cosine similarity', 'MiniLM outputs probabilities', 'The passages are sorted alphabetically first', 'Longer passages always score higher'], answer: 0, why: 'Cosine similarity divides the dot product by both lengths; when both lengths are 1, that division does nothing.' },
      { phase: 'miss', q: 'What changes when the retriever selects passages that do not answer the question?', options: ['The prompt includes those passages. The model’s weights stay the same.', 'Its weights were updated by the wrong passages', 'Its vocabulary shrank', 'Its temperature rose'], answer: 0, why: 'Retrieval changes the context for this request. To answer from that context, the model needs a passage that supports its claim.' },
    ],
    recap: [
      'This retriever encodes the question and each passage with the same model, then ranks passages by cosine similarity.',
      'The selected passages enter the prompt. The language model uses the added context without changing its weights.',
      'Check both the retrieved evidence and the answer. A relevant passage can rank too low, and the collection may lack the information altogether.',
    ],
  },
  mcp: {
    refs: [["Model Context Protocol, Specification (tools)", "https://modelcontextprotocol.io/specification/2025-06-18/server/tools"], ["Anthropic 2024, Introducing the Model Context Protocol", "https://www.anthropic.com/news/model-context-protocol"], ["Anthropic 2025, Equipping agents for the real world with Agent Skills", "https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills"], ["Anthropic 2025, Code execution with MCP", "https://www.anthropic.com/engineering/code-execution-with-mcp"]],
    code: {
      lines: [
        'tools = []',
        'for server in connected_servers:                 # each a separate program',
        "    tools += server.request('tools/list')        # name, description, inputSchema",
        'prompt = chat_template(messages, tools=tools)    # every schema, on every call',
        'reply = model.generate(prompt)',
        'for call in parse_tool_calls(reply):',
        "    result = server_of(call.name).request('tools/call', call)",
        '',
        'skills = [f"- {s.name}: {s.description}" for s in skill_folders]   # one line each',
        "# load_skill(name) returns the folder's SKILL.md as a tool result",
      ],
      at: { protocol: [1, 2, 6], schema: [2, 3], cost: [3], choice: [4, 5], skills: [8, 9], follow: [9] },
    },
    checks: [
      { phase: 'schema', q: 'Who sends tools/call to the MCP server?', options: ['The host’s MCP client, after the host parses the call', 'The model, directly', 'The server, on its own', 'The user'], answer: 0, why: 'The model proposes a tool call in its own format. The host parses the proposal and sends the request through an MCP client.' },
      { phase: 'skills', q: 'What does the prompt include for each skill before the host loads its instructions?', options: ['Its name and one line of description', 'Its whole instructions', 'Nothing at all', 'Its scripts and reference files'], answer: 0, why: 'Only the list of names and descriptions is in the prompt; the body is loaded with a tool call when a task needs it.' },
    ],
    recap: [
      'An MCP client uses tools/list to discover a server’s tools and tools/call to request execution.',
      'This host sends all listed tool definitions on each call. The resulting token cost depends on how many tools it exposes and how long their definitions are.',
      'A host can list skill names and descriptions first, then load the relevant SKILL.md instructions on demand.',
    ],
  },
  multiagent: {
    refs: [["Anthropic 2025, How we built our multi-agent research system", "https://www.anthropic.com/engineering/multi-agent-research-system"], ["Anthropic 2024, Building effective agents (orchestrator-workers)", "https://www.anthropic.com/engineering/building-effective-agents"], ["OpenAI Agents SDK, Handoffs", "https://openai.github.io/openai-agents-python/handoffs/"], ["Wu et al. 2023, AutoGen", "https://arxiv.org/abs/2308.08155"]],
    code: {
      lines: [
        'def ask_worker(model, question):                       # the orchestrator\'s one tool',
        "    worker = Agent(instructions=WORKER, tools=[lookup])     # a fresh, empty context",
        "    return worker.run(f'Model: {model}\\nQuestion: {question}')   # only the report comes back",
        '',
        'orchestrator = Agent(instructions=ORCHESTRATOR, tools=[ask_worker])',
        'answer = orchestrator.run(request)       # calls ask_worker once per piece, then answers from the reports',
      ],
      at: { single: [], split: [0, 4, 5], worker: [1, 2], reports: [2, 5], timeline: [5], cost: [1, 2] },
    },
    checks: [
      { phase: 'worker', q: 'What does a worker see of the user’s original request?', options: ['Only what the orchestrator wrote into its task', 'The whole request', 'The request and the other workers’ reports', 'Everything the orchestrator has read'], answer: 0, why: 'A worker receives its instructions and the delegated task. It has no access to the coordinator’s conversation beyond that handoff.' },
      { phase: 'cost', q: 'Why did the multi-agent run process more tokens than one agent?', options: ['Every worker reads its own instructions and fact sheet, and there are more model calls', 'Workers use a bigger model', 'The orchestrator reads every fact sheet', 'Reports are longer than fact sheets'], answer: 0, why: 'Splitting repeats the fixed costs (instructions, tool schemas) in every context and adds calls; in exchange each context stays small and the workers can run at once.' },
    ],
    recap: [
      'Here the coordinator sends each worker a task. The worker starts with its own instructions and that task.',
      'The workers return short reports. The coordinator does not receive their full tool results in this setup.',
      'The workers could run in parallel. In this example, both the total token count and the largest individual context grew after the split.',
    ],
  },
  context: {
    refs: [["Anthropic 2025, Effective context engineering for AI agents", "https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents"], ["Anthropic 2025, Managing context on the Claude Developer Platform", "https://www.anthropic.com/news/context-management"], ["Liu et al. 2023, Lost in the Middle: How Language Models Use Long Contexts", "https://arxiv.org/abs/2307.03172"]],
    code: {
      lines: [
        'messages = [system(SYSTEM), user(question)]',
        'answer = agent_loop(messages, tools)          # every tool result is appended',
        "messages = clear(messages, keep_last=1)       # old results become '[cleared]'",
        'summary = model(messages + [user(COMPACT)])   # or: the model writes a summary',
        'messages = [system(SYSTEM), user(summary)]    # and a fresh context starts from it',
        'answer = agent_loop(messages + [user(follow_up)], tools)  # it may read files again',
      ],
      at: { fill: [0, 1], read: [1], clear: [2, 5], compact: [3, 4, 5], cost: [5] },
    },
    checks: [
      { phase: 'fill', q: 'What does the model see at its next call?', options: ['Only what is in its context: prompt, tools, its turns and the tool results', 'Everything it has read in this session, stored in its weights', 'Only the last message', 'The files themselves, on disk'], answer: 0, why: 'A model keeps nothing between calls. Whatever the harness puts in the context is all it has.' },
      { phase: 'compact', q: 'After compaction, how can the agent get back a detail the summary left out?', options: ['Read the file again with a tool', 'It is still in the model’s memory', 'The summary keeps every detail', 'It cannot'], answer: 0, why: 'The summary replaces the old context. What it dropped can only come back through another tool call.' },
    ],
    recap: [
      'In this example, tool results took up 77% of the context on the second call.',
      'Clearing old tool results keeps the model’s own turns but drops what the tools said.',
      'Compaction replaces the context with the model’s summary; whatever the summary leaves out has to be read again.',
      'Here the agent gave an incorrect answer after clearing. After compaction it stopped without calling the tool that could recover the missing evidence.',
    ],
  },
  harness: {
    refs: [["Anthropic 2025, Effective harnesses for long-running agents", "https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents"], ["Anthropic 2025, Effective context engineering for AI agents", "https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents"], ["Yao et al. 2022, ReAct: Synergizing Reasoning and Acting in Language Models", "https://arxiv.org/abs/2210.03629"]],
    code: {
      lines: [
        "while not all_checked(read('PROGRESS.md')) and sessions < MAX:",
        "    messages = [system(ONE_ITEM), user(read('PROGRESS.md'))]    # every session starts empty",
        '    call = agent_loop(messages, tools, until="record_result")',
        '    ok = checker(call.item, call.bytes)                       # ordinary code, not the model',
        '    if ok: tick(call.item)',
        "    else: note(call.item, 'the check failed: ' + what_was_off)  # the next session's only clue",
      ],
      at: { file: [0, 1, 2, 3], first: [2], check: [3, 5], stuck: [1, 5], retry: [5], cost: [1] },
    },
    checks: [
      { phase: 'file', q: 'What does a new session know about the work done before it?', options: ['Only what the progress file says', 'Everything earlier sessions read', 'The last session’s context', 'Nothing at all'], answer: 0, why: 'Each session receives the system prompt and reads the file. Earlier observations must be recorded there if later sessions will need them.' },
      { phase: 'stuck', q: 'Why did sessions 5–7 record the same wrong value?', options: ['They read the same file and decoding was greedy, so the same input gave the same output', 'The checker was broken', 'The model remembered its earlier answer', 'The tools returned different sheets'], answer: 0, why: 'Each read the same file: the note only said the check failed, and greedy decoding turns the same tokens into the same reply.' },
    ],
    recap: [
      'The harness starts a fresh session for each attempt. A progress file carries results and error reports between sessions.',
      'An independent checker decides which items pass and records any errors in the progress file.',
      'The next session reads that file. A useful failure note identifies the input or calculation to revisit.',
    ],
  },
  backprop: {
    refs: [["Rumelhart, Hinton & Williams 1986, Learning representations by back-propagating errors", "https://www.nature.com/articles/323533a0"], ["Karpathy, micrograd (backprop in 100 lines)", "https://github.com/karpathy/micrograd"], ["PyTorch, A Gentle Introduction to torch.autograd", "https://pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html"]],
    code: {
      lines: [
        'logits = model(ids[:, :-1])',
        'loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten())',
        'loss.backward()                  # fills .grad of every parameter, last layer first',
        '# what it does for each linear layer y = x @ W + b, given dy = ∂L/∂y:',
        'W.grad += x.T @ dy               # summed over positions (and the batch)',
        'b.grad += dy.sum(0)',
        'dx = dy @ W.T                    # passed down to the layer below',
        '# check one weight numerically',
        'w[i] += eps; up = loss_fn(); w[i] -= 2 * eps; down = loss_fn(); w[i] += eps',
        'assert abs((up - down) / (2 * eps) - w.grad[i]) < 1e-6',
      ],
      at: { chain: [0, 1, 2], linear: [3, 4], down: [5, 6], blame: [2], depth: [2, 6], check: [7, 8, 9] },
    },
    checks: [
      { phase: 'linear', q: 'In dW = Xᵀ · dY, what is summed over?', options: ['The positions (and, in a batch, every example)', 'The output dimensions', 'The layers', 'Nothing: each weight sees one position'], answer: 0, why: 'A weight is used at every position, so its gradient adds up its blame from each of them; a batch simply adds more rows to X and dY.' },
      { phase: 'depth', q: 'What gives the gradient a direct path through all 12 blocks?', options: ['The identity branch of each residual addition', 'LayerNorm amplifies it', 'The learning rate compensates', 'The attention weights sum to 1'], answer: 0, why: 'For y = x + f(x), the Jacobian is I + J_f. The identity term carries a copy of the incoming gradient. The branch through f contributes as well.' },
    ],
    recap: [
      'Backpropagation applies the chain rule from the loss backwards and gets every weight’s gradient in one pass.',
      'For a linear layer, dW = Xᵀ · dY (summed over positions) and dX = dY · Wᵀ is passed down.',
      'Residual connections provide direct gradient paths. Central differences can check selected derivatives numerically.',
    ],
  },
  optimizer: {
    refs: [["Kingma & Ba 2014, Adam: A Method for Stochastic Optimization", "https://arxiv.org/abs/1412.6980"], ["Loshchilov & Hutter 2019, Decoupled Weight Decay Regularization (AdamW)", "https://arxiv.org/abs/1711.05101"], ["Touvron et al. 2023, Llama 2 (training hyperparameters)", "https://arxiv.org/abs/2307.09288"], ["Rajbhandari et al. 2020, ZeRO: Memory Optimizations Toward Training Trillion Parameter Models", "https://arxiv.org/abs/1910.02054"], ["Kimi Team 2025, Kimi K2: Open Agentic Intelligence (MuonClip)", "https://arxiv.org/abs/2507.20534"], ["DeepSeek-AI 2026, DeepSeek-V4 (Muon for most modules)", "https://arxiv.org/abs/2606.19348"], ["Jordan et al. 2024, Muon: An optimizer for hidden layers in neural networks", "https://kellerjordan.github.io/posts/muon/"], ["Liu et al. 2025, Muon is Scalable for LLM Training", "https://arxiv.org/abs/2502.16982"]],
    code: {
      lines: [
        'opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)',
        'sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=2000, num_training_steps=500_000)',
        'for batch in data:',
        '    loss = model(batch).loss; loss.backward()',
        '    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)',
        '    opt.step(); sched.step(); opt.zero_grad()',
        '# inside opt.step(), per weight: m = β1·m + (1−β1)·g;  v = β2·v + (1−β2)·g²',
        '#   w -= lr · (m̂ / (√v̂ + ε) + weight_decay · w)',
        '# Muon, for a hidden matrix: m = μ·m + g;  X = m / ‖m‖;  5 × X = a·X + b·(X Xᵀ)X + c·(X Xᵀ)²X;  w -= lr · X',
      ],
      at: { sgd: [3, 5], momentum: [6], adam: [0, 6, 7], decay: [0, 7], muon: [8], schedule: [1, 5], memory: [0, 6] },
    },
    checks: [
      { phase: 'adam', q: 'Why does Adam make faster progress along this example’s narrow valley?', options: ['It scales each coordinate using its history of squared gradients', 'It uses a larger learning rate', 'It computes the exact minimum', 'It ignores the steep direction'], answer: 0, why: 'Adam divides each corrected first moment by the square root of its corrected second moment plus ε. Here this helps in the direction with smaller gradients.' },
      { phase: 'memory', q: 'How many bytes per parameter does the mixed-precision Adam setup shown here use, excluding activations?', options: ['About 16: bf16 weights and gradients, fp32 master weights, m and v', 'About 2, the same as serving', 'About 4', 'About 64'], answer: 0, why: 'Here the weight, gradient, master weight and two Adam moments take 2 + 2 + 4 + 4 + 4 = 16 bytes. Inference also needs memory for activations and caches.' },
    ],
    recap: [
      'On this loss surface, gradient descent oscillates across the valley. Momentum accumulates updates along its length.',
      'Adam scales each weight’s step by its own gradient history; AdamW adds weight decay directly to the weights.',
      'Muon applies Newton–Schulz iterations to approximately orthogonalize a momentum update matrix.',
      'The example schedule uses a linear warmup followed by cosine decay. The mixed-precision setup stores about 16 bytes per parameter before activations.',
    ],
  },
  bpetrain: {
    refs: [["Sennrich, Haddow & Birch 2016, Neural Machine Translation of Rare Words with Subword Units", "https://arxiv.org/abs/1508.07909"], ["Radford et al. 2019, GPT-2 (byte-level BPE)", "https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf"], ["Karpathy, minbpe", "https://github.com/karpathy/minbpe"]],
    code: {
      lines: [
        'words = Counter(regex.findall(PAT, text))              # pre-split, counted',
        'vocab = {w: tuple(w.encode()) for w in words}          # every word as bytes',
        'merges = []',
        'for _ in range(num_merges):',
        '    pairs = Counter()',
        '    for w, n in words.items():',
        '        for a, b in zip(vocab[w], vocab[w][1:]): pairs[a, b] += n',
        '    best = max(pairs, key=pairs.get)',
        '    merges.append(best)                                # the rule, in order',
        '    vocab = {w: merge(s, best) for w, s in vocab.items()}',
      ],
      at: { bytes: [0, 1], count: [4, 5, 6], merge: [3, 7, 8, 9], vocab: [3], gpt2: [8] },
    },
    checks: [
      { phase: 'count', q: 'Why can’t this BPE trainer merge symbols across a pre-tokenization boundary?', options: ['It counts adjacent pairs separately inside each piece', 'Spaces are removed first', 'The merge list is sorted alphabetically', 'Bytes of different words are different'], answer: 0, why: 'The pre-tokenizer fixes the piece boundaries. Both training and encoding respect those boundaries.' },
      { phase: 'vocab', q: 'What does a larger vocabulary cost?', options: ['More rows in the embedding and output matrices', 'Longer sequences', 'Slower tokenizing only', 'Nothing'], answer: 0, why: 'Each vocabulary entry needs an input vector and an output score. Tied embeddings let both operations share one matrix. A full softmax can update output rows even for tokens absent from the input.' },
    ],
    recap: [
      'Byte-level BPE starts with symbols for all 256 byte values and repeatedly merges a frequent adjacent pair within the pre-tokenized pieces.',
      'The tokenizer uses merge ranks to decide which adjacent pair to combine next.',
      'A larger vocabulary can shorten sequences while increasing the size of the embedding matrix.',
    ],
  },
  scaling: {
    refs: [["Kaplan et al. 2020, Scaling Laws for Neural Language Models", "https://arxiv.org/abs/2001.08361"], ["Hoffmann et al. 2022, Training Compute-Optimal Large Language Models (Chinchilla)", "https://arxiv.org/abs/2203.15556"], ["Llama Team 2024, The Llama 3 Herd of Models", "https://arxiv.org/abs/2407.21783"]],
    code: {
      lines: [
        'E, A, B, alpha, beta = 1.69, 406.4, 410.7, 0.34, 0.28      # Chinchilla, approach 3',
        'def loss(N, D): return E + A / N**alpha + B / D**beta',
        'def flops(N, D): return 6 * N * D                        # forward + backward, per token',
        'C = 1e23',
        'N_best = min(np.logspace(8, 12, 2000), key=lambda N: loss(N, C / (6 * N)))',
        'D_best = C / (6 * N_best)                                # about 20 tokens per parameter',
      ],
      at: { size: [], tokens: [], fit: [0, 1], compute: [2, 3, 4, 5], models: [5] },
    },
    checks: [
      { phase: 'compute', q: 'In this fit, why can adding parameters raise the loss at a fixed compute budget?', options: ['The budget leaves too few training tokens for the larger model', 'Large models always overfit', 'Its learning rate is too low', 'It has too few layers'], answer: 0, why: 'C ≈ 6ND: a larger N leaves fewer tokens D, and the data term B/D^β grows faster than the size term falls.' },
      { phase: 'models', q: 'Why train Llama 3 8B on roughly 1,900 tokens per parameter when a common training-budget estimate suggests about 20?', options: ['A smaller model trained longer can be cheaper to serve at a target quality', 'The Chinchilla fit is wrong', 'Tokens are free', 'To reduce training compute'], answer: 0, why: 'The compute-optimal trade-off considers training alone. When a model serves many requests, inference costs can also influence the choice of size.' },
    ],
    recap: [
      'Loss falls as GPT-2 grows across these three measurements. A power-law fit describes the trend over the range shown.',
      'The Chinchilla study suggests scaling parameters and training tokens together. About 20 tokens per parameter is a rough guide. The fitted equation on this page gives different ratios at different budgets.',
      'GPT-3 and Llama 3 used very different numbers of training tokens per parameter. Model size affects inference cost as well as training cost.',
    ],
  },
  lora: {
    refs: [["Hu et al. 2021, LoRA: Low-Rank Adaptation of Large Language Models", "https://arxiv.org/abs/2106.09685"], ["Dettmers et al. 2023, QLoRA", "https://arxiv.org/abs/2305.14314"], ["Sheng et al. 2023, S-LoRA: Serving Thousands of Concurrent LoRA Adapters", "https://arxiv.org/abs/2311.03285"]],
    code: {
      lines: [
        'class LoRALinear(nn.Module):',
        '    def __init__(self, base, r=4):',
        '        self.base = base.requires_grad_(False)                          # W stays frozen',
        '        self.A = nn.Parameter(torch.randn(base.in_features, r) * 0.02)',
        '        self.B = nn.Parameter(torch.zeros(r, base.out_features))       # ΔW = A·B starts at 0',
        '    def forward(self, x):',
        '        return self.base(x) + (x @ self.A) @ self.B',
        '# after training: merge once, no extra cost',
        'base.weight.data += (A @ B).T',
      ],
      at: { idea: [0, 3, 4, 5, 6], count: [2, 3, 4], train: [6], rank: [4], merge: [7, 8] },
    },
    checks: [
      { phase: 'idea', q: 'Why does B start at zero?', options: ['So A·B = 0 and training starts from the unchanged pretrained model', 'To save memory', 'Because A is random and B must match it', 'So the rank starts at zero and grows'], answer: 0, why: 'With B = 0 the adapted layer computes exactly what the frozen layer does; the change grows only as training needs it.' },
      { phase: 'rank', q: 'When can low-rank adapters capture most of a full fine-tuning update?', options: ['When most of the update’s squared norm lies in a few singular directions', 'For any amount of training', 'Only for attention matrices', 'Only when r is larger than the matrix'], answer: 0, why: 'The decay of the singular values matters. In the two matrices shown, a low-rank approximation retains much more of the GPT-2 update than of the Qwen3 update.' },
    ],
    recap: [
      'LoRA freezes W and learns an update A · B with rank at most r. The number of trainable parameters depends on r and the matrices selected.',
      'Training only the adapters saves gradient and optimizer memory. The update can be merged into W before inference.',
      'A low-rank approximation fits some updates better than others. Compare the singular values of each update matrix.',
    ],
  },
  distill: {
    refs: [["Hinton et al. 2015, Distilling the Knowledge in a Neural Network", "https://arxiv.org/abs/1503.02531"], ["Sanh et al. 2019, DistilBERT (and distilgpt2)", "https://arxiv.org/abs/1910.01108"], ["Gemma Team 2024, Gemma 2: Improving Open Language Models at a Practical Size", "https://arxiv.org/abs/2408.00118"], ["Qwen Team 2025, Qwen3 Technical Report", "https://arxiv.org/abs/2505.09388"], ["DeepSeek-AI 2025, DeepSeek-R1", "https://arxiv.org/abs/2501.12948"]],
    code: {
      lines: [
        'with torch.no_grad():',
        '    p = F.softmax(teacher(x) / T, dim=-1)           # the teacher’s distribution',
        'z = student(x)',
        'log_q = F.log_softmax(z / T, dim=-1)',
        'kl = (p * (p.log() - log_q)).sum(-1).mean()        # KL(p ‖ q), per token',
        'ce = F.cross_entropy(z.flatten(0, 1), y.flatten())  # the one-hot label',
        'loss = alpha * ce + (1 - alpha) * T * T * kl',
        'loss.backward(); opt.step()                         # only the student learns',
      ],
      at: { hard: [1, 5], temp: [1, 3], match: [3, 4, 6, 7], text: [4], today: [0, 1] },
    },
    checks: [
      { phase: 'hard', q: 'What does the teacher’s distribution give the student that the label does not?', options: ['How plausible every other word is, not only which one was right', 'The right word, more reliably', 'A shorter training run, since the label is skipped', 'The teacher’s weights'], answer: 0, why: 'The label says only that floor came next. The teacher also says that bed, couch and ground were nearly as likely, and that most words were not: a ranking the student can learn from at every position.' },
      { phase: 'today', q: 'A lab wants to distill a model behind an API that returns only text. Which route is open?', options: ['Fine-tune the student on text the teacher writes', 'Match the teacher’s logits with a KL loss', 'Neither: distillation needs the teacher’s weights', 'Copy the teacher’s attention layers'], answer: 0, why: 'Matching logits needs the teacher’s probabilities over a shared vocabulary. Text is all a student needs for sequence-level distillation, which is how DeepSeek’s R1-Distill models were made.' },
    ],
    recap: [
      'The student in this example learns from the teacher’s distribution over the next token as well as the observed target.',
      'A temperature T above 1 flattens the teacher’s distribution; the loss is a KL divergence scaled by T², often mixed with the label loss.',
      'Comparing token distributions directly requires aligned vocabularies. Training on generated text lets the student use its own tokenizer.',
    ],
  },
  dpo: {
    refs: [["Ouyang et al. 2022, Training language models to follow instructions with human feedback (InstructGPT)", "https://arxiv.org/abs/2203.02155"], ["Rafailov et al. 2023, Direct Preference Optimization", "https://arxiv.org/abs/2305.18290"], ["Schulman et al. 2017, Proximal Policy Optimization", "https://arxiv.org/abs/1707.06347"]],
    code: {
      lines: [
        'def logp(model, prompt, answer):              # Σ log p of the answer tokens',
        '    logits = model(prompt + answer).logits[len(prompt) - 1:-1]',
        '    return logits.log_softmax(-1).gather(-1, answer[:, None]).sum()',
        'r_w = beta * (logp(policy, x, y_w) - logp(ref, x, y_w))    # implicit rewards',
        'r_l = beta * (logp(policy, x, y_l) - logp(ref, x, y_l))',
        'loss = -F.logsigmoid(r_w - r_l)',
        'loss.backward(); opt.step()                   # ref is frozen; only the policy moves',
      ],
      at: { pairs: [0, 1, 2], reward: [], rl: [], dpo: [3, 4, 5], run: [5, 6], effect: [3, 4] },
    },
    checks: [
      { phase: 'dpo', q: 'At the first step, when the policy equals the reference, what is the DPO loss?', options: ['ln 2 ≈ 0.693, since both implicit rewards are 0', '0', '1', 'It depends on the answers'], answer: 0, why: 'Both log-ratios are 0, so the margin is 0 and −log σ(0) = ln 2.' },
      { phase: 'rl', q: 'With a small positive β, where does the optimal policy concentrate probability in this example?', options: ['Piled onto the highest-scoring token', 'Where they started', 'Spread evenly over all tokens', 'On the token GPT-2 liked most'], answer: 0, why: 'At the optimum the probability of each token is proportional to π_ref · exp(r / β). A small positive β amplifies reward differences. A larger β keeps the policy closer to the reference.' },
      { phase: 'effect', q: 'In this run, how did the margins mostly grow?', options: ['The rejected answers’ probabilities fell far', 'The chosen answers became near-certain', 'The reference model changed', 'β grew'], answer: 0, why: 'In this run the chosen log probabilities moved only slightly, while the rejected log probabilities fell by tens of nats. Both changes can widen the margin.' },
    ],
    recap: [
      'Each preference pair records a prompt, a chosen answer and a rejected answer.',
      'A common RLHF pipeline fits a reward model and optimizes a policy with PPO and a KL penalty. DPO uses a classification loss on preference pairs and a reference model.',
      'DPO’s loss compares log-probability ratios to a frozen reference; it can widen the gap by pushing rejected answers down.',
    ],
  },
  sft: {
    refs: [["Ouyang et al. 2022, Training language models to follow instructions with human feedback (InstructGPT)", "https://arxiv.org/abs/2203.02155"], ["Wei et al. 2021, Finetuned Language Models Are Zero-Shot Learners (FLAN)", "https://arxiv.org/abs/2109.01652"], ["Qwen Team 2025, Qwen3 Technical Report", "https://arxiv.org/abs/2505.09388"]],
    code: {
      lines: [
        "ids = tokenizer.apply_chat_template([{'role': 'user', 'content': q}, {'role': 'assistant', 'content': a}])",
        'labels = ids.clone()',
        'labels[:n_prompt] = -100                     # prompt and template: masked',
        'logits = model(ids[:-1]).logits',
        'loss = F.cross_entropy(logits, labels[1:], ignore_index=-100)   # the answer only',
        'loss.backward(); opt.step()',
      ],
      at: { chat: [0], grade: [1, 2, 3, 4], before: [5], sharp: [4], untrained: [2] },
    },
    checks: [
      { phase: 'grade', q: 'Which targets contribute to the SFT loss in this example?', options: ['Only the answer’s tokens (and its end marker)', 'Every token of the conversation', 'Only the user’s question', 'Only special tokens'], answer: 0, why: 'The loss mask excludes the prompt and role markers. Those tokens still provide context for predicting the answer.' },
      { phase: 'sharp', q: 'Why is the model’s loss higher on this example answer after post-training?', options: ['It assigns low probability to some of the author’s wording', 'The answer is wrong', 'It forgot English', 'Its vocabulary changed'], answer: 0, why: 'On this prompt, the post-trained model averages 0.12 nats per token on its own answer. Low probabilities where the example uses different words raise its mean loss.' },
    ],
    recap: [
      'In this chat example, supervised fine-tuning uses next-token cross-entropy on the assistant’s reply and its end marker.',
      'The chat template identifies each speaker. In this example the post-trained model answers the question directly.',
      'Masking a target removes its own loss term. The token can still influence predictions that follow.',
    ],
  },
}

/** Every question, option, explanation and recap line, by page (for the translation harvest). */
export const learnTexts = (): Record<string, string[]> =>
  Object.fromEntries(Object.entries(LEARN).map(([k, l]) => [k, [...l.checks.flatMap((c) => [c.q, ...c.options, c.why]), ...l.recap]]))

/** Give a page's player its code drawer, questions and recap. */
export function teach(player: Player, page: keyof typeof LEARN) {
  const l = LEARN[page]
  player.checks = l.checks
  player.recap = l.recap
  player.setCode(l.code)
  player.setRefs(l.refs ?? [])
}
