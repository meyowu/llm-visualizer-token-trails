<p align="center"><a href="https://tokentrails.org"><img src="public/favicon.svg" alt="Token Trails logo" width="80" height="80"></a></p>

<h1 align="center">Token Trails</h1>

<p align="center"><b>Follow the tokens through AI systems.</b><br>
Interactive animations showing how language models turn text into predictions, from GPT-2’s forward pass to modern architectures, training, serving and agents.</p>

<p align="center"><a href="https://tokentrails.org"><b>▶ tokentrails.org</b></a> · English / 中文 · runs in the browser, nothing to install</p>

<p align="center"><a href="https://tokentrails.org"><img src="docs/screenshots/home.webp" alt="Opening animation: five tokens pass through GPT-2's twelve blocks with attention-blended colours and produce the next-token probabilities, appending floor." width="100%"></a></p>

## What's inside

**46 pages in five parts**, each a short animation you can pause, scrub and step through, plus an architecture page for each of 38 models:

| | |
| --- | --- |
| **Inside the model** | GPT-2 small step by step: tokenizer, embedding, LayerNorm, attention, MLP and sampling. |
| **Training** | Next-token loss, backprop, optimizers (Adam to Muon), live BPE training, scaling laws, SFT, RLHF & DPO, LoRA and knowledge distillation. |
| **Architectures** | The 2017 Transformer, LLaMA, Mixtral, DeepSeek-V3, BERT, T5, ViT, CLIP, DiT and Mamba compared with GPT-2, plus masked diffusion language models and hybrid long-context attention. Includes a 38-model library from GPT-2 to 2026 read directly from Hugging Face checkpoints, with side-by-side diffs. |
| **Serving** | KV cache, FlashAttention, PagedAttention, prefix caching, continuous batching, speculative decoding, structured output and quantization. |
| **Agents** | In-context learning, reasoning models (thinking and budget forcing), the ReAct loop, tool calling, MCP & Skills, RAG, multi-agent handoffs, context engineering and a long-running harness. |

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/forward-pass.png" alt="Forward pass: GPT-2 small activations with the logit lens after every block."><br><sub><b>Forward pass</b>: GPT-2 small, block by block</sub></td>
    <td width="50%"><img src="docs/screenshots/attention.png" alt="Attention: Q times K transposed, animated cell by cell, with the formula of the highlighted cell."><br><sub><b>Attention</b>: every matrix product, cell by cell</sub></td>
  </tr>
  <tr>
    <td><img src="docs/screenshots/architecture-diff.png" alt="A model page: GPT-2 small compared with DeepSeek-V3, layer by layer."><br><sub><b>Model library</b>: 38 checkpoints inspected alone or diffed</sub></td>
    <td><img src="docs/screenshots/rlhf.png" alt="RLHF: GPT-2's next-token probabilities moving toward high reward while staying near the reference."><br><sub><b>RLHF &amp; DPO</b>: preference tuning computed live in the page</sub></td>
  </tr>
  <tr>
    <td><img src="docs/screenshots/react.png" alt="ReAct: a Qwen3-1.7B trace using a lookup tool and a calculator."><br><sub><b>ReAct loop</b>: Qwen3-1.7B calling lookup and calculator tools</sub></td>
    <td><img src="docs/screenshots/sft-zh.png" alt="SFT in Chinese: only the answer tokens contribute to the loss."><br><sub><b>SFT</b> (Chinese): loss masked to answer tokens only</sub></td>
  </tr>
</table>

## Where the data comes from

Activations, gradients, token probabilities and agent traces are exported offline from open checkpoints: GPT-2 (small to large), BERT, T5, ViT, CLIP, DiT, Mamba, distilgpt2, MiniLM and Qwen3-1.7B, along with the configs and safetensors headers of 38 open models. The browser runs no heavy inference; the scripts in [`scripts/`](scripts) generate the JSON bundles each page draws. Cell-by-cell matrix animations use small dimensions so every entry fits on screen and display GPT-2’s full shapes alongside.

## Run it locally

```bash
npm install
npm run dev     # http://localhost:5173
npm run build   # typecheck, then a static build in dist/ (opens every page in Chrome to write its text in)
```

Every push to `main` is built and deployed to [tokentrails.org](https://tokentrails.org) by [GitHub Actions](.github/workflows/deploy.yml). The site counts visits with [Cloudflare Web Analytics](https://www.cloudflare.com/web-analytics/), which sets no cookies and collects no personal data. How the code is organised, and how to add a page or regenerate the data, is in [CLAUDE.md](CLAUDE.md).

## License

Code under [MIT](LICENSE). The explanatory content (text, translations, drawings, logo) under [CC BY-NC 4.0](LICENSE-CONTENT.md): free to share and adapt for non-commercial use, with credit. Fonts and model-derived data keep their own licenses ([NOTICE.md](NOTICE.md)).

Made by **Zhehao Wu** · [zhehao075@gmail.com](mailto:zhehao075@gmail.com)
