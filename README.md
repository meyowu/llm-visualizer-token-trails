<p align="center"><a href="https://tokentrails.org/"><img src="public/favicon.svg" alt="Token Trails logo" width="72" height="72"></a></p>

<h1 align="center">Token Trails</h1>

<p align="center"><b>Follow the tokens through AI systems.</b><br>
Watch GPT-2 predict the next token, then explore how language models learn, serve requests and use tools.</p>

<p align="center">
  <a href="https://tokentrails.org/"><b>▶ tokentrails.org</b></a> ·
  <a href="https://tokentrails.org/explore/">Explore</a> ·
  <a href="https://tokentrails.org/zh/explore/">中文</a> ·
  <a href="https://tokentrails.org/models/?compare=1">Compare models</a> ·
  <a href="https://tokentrails.org/glossary/">Glossary</a>
</p>

<p align="center"><a href="https://tokentrails.org/"><img src="docs/screenshots/home.png" alt="Token Trails home page showing GPT-2's next-token probabilities and the five topic collections." width="100%"></a></p>

## Try it in your browser

What comes after **“The cat sat on the”**? Change the prompt in [Next-token prediction](https://tokentrails.org/start/) and see how the probabilities change. Then follow the [forward pass](https://tokentrails.org/anatomy/) through GPT-2's 12 blocks. For a closer look at dot products, matrix multiplication and softmax, start with [Matrix operations](https://tokentrails.org/foundations/).

- Pause, scrub or pick a step in **Flow**. Open **Code** to see the lines for that step, or **Sources** to read the references. **Copy link** shares the current step.
- Press <kbd>/</kbd> to search topics, terms and models. The [bilingual glossary](https://tokentrails.org/glossary/?term=Softmax) links 121 definitions to interactive examples.
- Filter the [38-model library](https://tokentrails.org/models/) by organization, architecture or context length. Compare two models to see how their layers, parameter counts and KV caches differ.

## 45 demos in five collections

| Collection | Demos | What you can explore |
| --- | ---: | --- |
| [Inside the model](https://tokentrails.org/explore/?g=0) | 7 | Trace tokens through embeddings, LayerNorm, attention, the MLP and sampling. |
| [Architectures](https://tokentrails.org/explore/?g=1) | 12 | Compare the original Transformer, LLaMA, Mixtral, DeepSeek, BERT, T5, vision models, Mamba and diffusion models. |
| [Training](https://tokentrails.org/explore/?g=2) | 9 | Train a BPE tokenizer, follow a gradient through backpropagation, and see how SFT, RLHF, DPO, LoRA and distillation change a model. |
| [Serving](https://tokentrails.org/explore/?g=3) | 8 | Watch the [KV cache](https://tokentrails.org/serving/kv-cache/) grow, then explore FlashAttention, PagedAttention, batching, speculative decoding and quantization. |
| [Agents](https://tokentrails.org/explore/?g=4) | 9 | Follow a tool call, retrieve context with RAG and trace how agents use MCP, skills and handoffs. |

Select a screenshot to open that step in the player.

<table>
  <tr>
    <td width="50%"><a href="https://tokentrails.org/anatomy/?phase=stack"><img src="docs/screenshots/forward-pass.png" alt="GPT-2's logit lens shows the leading prediction after successive blocks."><br><b>Forward pass</b></a><br>How does the prediction change from block to block?</td>
    <td width="50%"><a href="https://tokentrails.org/anatomy/attention/?phase=scores"><img src="docs/screenshots/attention.png" alt="A highlighted query row and key column produce one attention score."><br><b>Attention</b></a><br>Trace one cell of QKᵀ back to the two vectors that produced it.</td>
  </tr>
  <tr>
    <td><a href="https://tokentrails.org/models/gpt2/?b=deepseek-v3&amp;phase=layers"><img src="docs/screenshots/architecture-diff.png" alt="Layer layouts of GPT-2 small and DeepSeek-V3, with attention and MLP rows."><br><b>Model comparison</b></a><br>Compare GPT-2 small's 12 layers with DeepSeek-V3's 61.</td>
    <td><a href="https://tokentrails.org/training/dpo/?phase=rl"><img src="docs/screenshots/rlhf.png" alt="A toy reward model shifts the distribution over six candidate tokens."><br><b>RLHF and DPO</b></a><br>See how a reward signal shifts next-token probabilities.</td>
  </tr>
  <tr>
    <td><a href="https://tokentrails.org/agents/react/?phase=trace"><img src="docs/screenshots/react.png" alt="A Qwen3-1.7B trace with two lookups and a calculator call."><br><b>ReAct loop</b></a><br>Follow Qwen3-1.7B as it looks up two layer counts and subtracts them.</td>
    <td><a href="https://tokentrails.org/zh/training/sft/?phase=grade"><img src="docs/screenshots/sft-zh.png" alt="The Chinese SFT view highlights the answer tokens that contribute to the loss."><br><b>Supervised fine-tuning · 中文</b></a><br>See which tokens contribute to the training loss.</td>
  </tr>
</table>

## Where the numbers come from

The [export scripts](scripts/) run checkpoints offline and save activations, gradients, token probabilities and agent traces as [JSON](src/data/). The browser draws those results without downloading model weights. The model library reads architecture information from checkpoint configurations and tensor shapes.

Some views use smaller examples so every multiplication fits on screen. The attention demo shows the toy dimensions alongside GPT-2's full shapes. The RLHF example starts from GPT-2 probabilities and uses illustrative rewards.

<details>
<summary>Watch five tokens travel through GPT-2</summary>

Each lane follows one token. Attention mixes the lane colours, and the bars show the probabilities for the next token. In this example, GPT-2 picks “floor”.

<a href="https://tokentrails.org/anatomy/"><img src="docs/screenshots/home.webp" alt="Five tokens pass through GPT-2's twelve blocks and the most likely continuation, floor, joins the prompt." width="100%"></a>
</details>

## Run it locally

Use **Node.js 24** and npm. The tests and static build also need Chrome or Chromium. Set `CHROME` to the browser executable if it isn't on a standard path.

```bash
npm ci
npm run dev       # http://localhost:5173
```

```bash
npm run typecheck
npm test          # Node and headless Chrome regression tests
npm run build     # Type-check and generate both languages in dist/
```

Every push to `main` triggers the [GitHub Pages workflow](.github/workflows/deploy.yml). The build opens every page in Chrome and writes its text, metadata and links into the static HTML. The hosted site uses [Cloudflare Web Analytics](https://www.cloudflare.com/web-analytics/). See [CLAUDE.md](CLAUDE.md) for the project layout and data export instructions.

## License

The code is licensed under [MIT](LICENSE). The explanatory text, translations, drawings and logo are licensed under [CC BY-NC 4.0](LICENSE-CONTENT.md). You can share and adapt that content for non-commercial use with credit. Fonts and model-derived data keep their [own licenses](NOTICE.md).

Made by **Zhehao Wu** · [zhehao075@gmail.com](mailto:zhehao075@gmail.com)
