# Open-model architectures: a comparison

> **Supports:** [L10](../course/ROADMAP.md#milestones) · **Builds:** [Architecture 01](../exercises/architecture-survey/README.md) · **Prerequisites:** [L2](02-transformer.md) for every component named here; [L10 §1](10-frontier.md#1-dense-versus-mixture-of-experts) for mixture-of-experts layers; [inference and serving §3](inference-serving.md#3-kv-cache-memory) for cache arithmetic

The L2 note teaches normalization, position encoding, attention heads and the MLP one at a time. A released model is one particular combination of them. This note lays the open model families side by side, using the papers in which each family describes its own architecture, so that you can read a new model's config or report and see at once which choices are standard and which are its own.

Everything in the tables was read from the cited paper's HTML version on December 4, 2026, at the section given. The figures were not cross-checked against the PDFs, so open the cited table before relying on a number. A cell that says *not stated* means the paper's architecture section does not say; it does not mean the model lacks the feature.

## What you should be able to do

- State the decoder recipe that most open models share, and name the paper section that introduced each part to that lineage.
- For a given model, list the choices on which it departs from that recipe and say what each changes: parameters, cache size, compute per token or training stability.
- Tell apart what a paper states, what it inherits by saying "same as" an earlier model, and what it leaves out.
- Read total and active parameters, expert counts and routing from a mixture-of-experts report, and say which number governs memory and which governs compute.
- Explain what looping a block of layers saves and what it does not, and name the prior work the idea comes from.
- Explain how an attention design can be shaped by where the KV cache is stored, and separate a design that is specified from a systems claim that is measured.
- Say what a config file records and what has to come from the paper or the code.

## Core ideas

### 1. The shared recipe

The first LLaMA paper ([Touvron et al., 2023](https://arxiv.org/abs/2302.13971v1), §2.2) fixed three departures from the original Transformer that most open models have kept since:

| Choice | What LLaMA §2.2 states | L2 section |
|---|---|---|
| Normalization | RMSNorm on the **input** of each sub-layer (pre-normalization) | [LayerNorm, RMSNorm and pre-norm](02-transformer.md#layernorm-rmsnorm-and-pre-norm) |
| MLP | SwiGLU, with hidden width $\tfrac{2}{3} \cdot 4d$ in place of $4d$ | [The MLP and gated MLPs](02-transformer.md#the-mlp-and-gated-mlps) |
| Position | Rotary embeddings applied at every layer; absolute position embeddings removed | [Position information](02-transformer.md#position-information) |

Llama 2 ([v2](https://arxiv.org/abs/2307.09288v2), Table 1 and Appendix A.2.1) added grouped-query attention for its two largest sizes. Pre-norm RMSNorm, RoPE, a gated MLP and grouped KV heads together are the baseline against which the rest of this note describes differences. Your P04 decoder starts simpler, with learned absolute positions and a plain MLP, and the L2 extensions bring it to this recipe.

### 2. The axes on which families differ

| Axis | Variants in the papers below | What it changes |
|---|---|---|
| KV heads | Multi-head (one KV head per query head); grouped-query; multi-query (one KV head) | Key and value projection parameters, and KV-cache size by the factor $h / h_{kv}$ |
| Attention pattern | Full causal; sliding window; local and global layers interleaved; keys and values compressed to a latent | How far a layer sees, and how many positions a layer must keep in its cache |
| Normalization placement | Input of each sub-layer; input and output; output only | Training stability; not parameter count in any meaningful amount |
| Attention-logit control | None; soft-capping with $\tanh$; RMSNorm on queries and keys (QK-norm) | Bounds the size of attention scores |
| RoPE base | 10,000; 500,000; different bases for local and global layers | Longest wavelength, and so how positions far apart are distinguished |
| MLP | SwiGLU; GeGLU; a mixture of experts in place of the MLP | Parameters; for MoE, the gap between total and active parameters |
| Bias terms | None; biases only on the query, key and value projections | A small number of parameters; a detail that breaks a reimplementation if missed |
| Embeddings | Input and output tied or untied | $V \cdot d$ parameters, which is a large share of a small model |
| Vocabulary | From 32,000 to more than 250,000 tokens | Embedding size and tokens per character of text |

### 3. Dense families side by side

| Model and paper | Normalization | Position | Attention | MLP | Also stated | Not stated in the architecture section |
|---|---|---|---|---|---|---|
| LLaMA — [2302.13971v1](https://arxiv.org/abs/2302.13971v1) §2.2 | Pre-norm RMSNorm | RoPE | Multi-head | SwiGLU, $\tfrac{2}{3} \cdot 4d$ | Table 2 sizes from 6.7B (width 4096, 32 layers) to 65.2B | Vocabulary, context length, biases, tying |
| Llama 2 — [2307.09288v2](https://arxiv.org/abs/2307.09288v2) §2.2, Table 1 | Pre-norm RMSNorm | RoPE | GQA for the 34B and 70B sizes only | SwiGLU | Context 4k; vocabulary 32k | Biases, tying |
| Llama 3 — [2407.21783v3](https://arxiv.org/abs/2407.21783v3) §3.2, Table 3 | *not restated* | RoPE, base 500,000 | GQA with 8 KV heads at every size | SwiGLU | Vocabulary 128,000; 8B is 32 layers, width 4096, 32 heads; context 8K extended to 128K | Normalization (says it "does not deviate significantly" from Llama 2), biases, tying |
| Mistral 7B — [2310.06825v1](https://arxiv.org/abs/2310.06825v1) §2, Table 1 | *not stated* | *not stated* | GQA (32 heads, 8 KV heads) with a 4096-token sliding window and a rolling-buffer cache | Hidden width 14336 | Width 4096, 32 layers, vocabulary 32,000 | Normalization, activation, position encoding |
| Gemma — [2403.08295v4](https://arxiv.org/abs/2403.08295v4) §2, Table 1 | Pre-norm RMSNorm | RoPE | Multi-query for 2B (1 KV head), multi-head for 7B | Approximated GeGLU | Embeddings shared between input and output; vocabulary 256,128; context 8192 | Biases |
| Gemma 2 — [2408.00118v3](https://arxiv.org/abs/2408.00118v3) §2, Table 1 | RMSNorm on input **and** output of each sub-layer | RoPE | GQA; layers alternate a 4096-token sliding window with global attention; logits soft-capped | Approximated GeGLU | Soft cap 50.0 in attention and 30.0 on the final logits; tied embeddings | Biases |
| Gemma 3 — [2503.19786v1](https://arxiv.org/abs/2503.19786v1) §2 | Pre- and post-norm RMSNorm | RoPE; base raised to 1M on global layers, 10k on local | GQA; five local layers (span 1024) per global layer; QK-norm replaces soft-capping | *not stated* | 128K context (32K for 1B); SigLIP vision encoder on the larger sizes | Activation, tying, biases; the vocabulary is given as 256k in §2 and 262k in §2.2 |
| Qwen — [2309.16609v1](https://arxiv.org/abs/2309.16609v1) §2.3 | Pre-norm RMSNorm | RoPE | Multi-head | SwiGLU | Untied embeddings; biases removed except on the QKV projections; vocabulary about 152K | — |
| Qwen2 — [2407.10671v4](https://arxiv.org/abs/2407.10671v4) §2.2.1, Table 1 | Pre-norm RMSNorm | RoPE | GQA | SwiGLU | QKV bias kept; embeddings tied for 0.5B and 1.5B, untied for 7B and 72B; 7B is 28 layers, width 3584, 28 heads, 4 KV heads | — |
| Qwen2.5 — [2412.15115v2](https://arxiv.org/abs/2412.15115v2) §2, Table 1 | Pre-norm RMSNorm | RoPE | GQA | SwiGLU | Same architecture as Qwen2; seven open sizes from 0.5B to 72B | — |
| Qwen3 (dense) — [2505.09388v1](https://arxiv.org/abs/2505.09388v1) §2, Table 1 | Pre-norm RMSNorm | RoPE | GQA; QK-norm added | SwiGLU | QKV bias **removed**; six dense sizes from 0.6B to 32B; vocabulary 151,669 | — |
| Phi-3-mini — [2404.14219v4](https://arxiv.org/abs/2404.14219v4) §2 | *inherited* | *inherited* | *inherited* | *inherited* | 3.8B parameters, 32 layers, width 3072, 32 heads; "similar block structure as Llama-2"; vocabulary 32,064 | Everything inside the block is by reference to Llama 2 |
| SmolLM2 1.7B — [2502.02737v1](https://arxiv.org/abs/2502.02737v1) §4, Table 6 | *not stated* | RoPE, base 10,000 | 32 heads | SwiGLU, hidden width 8192 | 24 layers, width 2048; tied embeddings; vocabulary 49,152; follows the Llama 2 architecture | Normalization, KV heads, biases |
| OLMo 2 — [2501.00656v3](https://arxiv.org/abs/2501.00656v3) §2.1, Tables 1 and 3 | RMSNorm on the **output** of attention and MLP | RoPE, base 500,000 | Multi-head for 7B and 13B, GQA for 32B; QK-norm | SwiGLU, about $\tfrac{8}{3}d$ | No bias terms anywhere; training data and code released with the weights | Tying |

Three things to notice in this table.

**The recipe is stable.** From 2023 to 2025 no dense family here replaced RMSNorm, RoPE or the gated MLP. The changes are at the edges: fewer KV heads, a bound on attention logits, a different RoPE base, and where the normalization sits.

**Attention patterns changed for memory, not for quality.** Sliding windows and local layers limit how many positions a layer must cache. Section 4 of the [inference note](inference-serving.md#4-fragmentation-and-pagedattention) and your Lab B calculator assume every layer keeps every position; for Gemma 2 and 3 that overstates the cache, because local layers need only their window.

**The right-hand column is long.** Several papers describe their block by pointing at an earlier model. Section 9 below is about reading those.

### 4. Mixture-of-experts and latent-attention families

| Model and paper | Total / active parameters | Experts per layer | Attention | Also stated |
|---|---|---|---|---|
| Mixtral 8x7B — [2401.04088v1](https://arxiv.org/abs/2401.04088v1) abstract, §2.1, Table 1 | 47B / 13B | 8, top-2 by a softmax over the selected router logits | 32 heads, 8 KV heads; "same architecture as Mistral 7B" | Experts are SwiGLU blocks; context 32k |
| Qwen2 57B-A14B — [2407.10671v4](https://arxiv.org/abs/2407.10671v4) Table 1 | 57B / 14B | 64 routed with 8 active, plus 8 shared | GQA | Per-expert intermediate size 2,560 |
| Qwen3 235B-A22B — [2505.09388v1](https://arxiv.org/abs/2505.09388v1) §2, Table 2 | 235B / 22B | 128 with 8 active; **no** shared experts | GQA (64 heads, 4 KV heads); QK-norm | Global-batch load-balancing loss; 94 layers |
| DeepSeek-V2 — [2405.04434v5](https://arxiv.org/abs/2405.04434v5) §2.1, §3.1.2 | 236B / 21B | 160 routed with 6 active, plus 2 shared | Multi-head latent attention (MLA) | 60 layers, width 5120; three balance losses; context 128K |
| DeepSeek-V3 — [2412.19437v2](https://arxiv.org/abs/2412.19437v2) §2, §4.2 | 671B / 37B | 256 routed with 8 active, plus 1 shared; sigmoid routing scores | MLA | 61 layers, width 7168; a routing bias balances load in place of most of the auxiliary loss; a multi-token-prediction head used in training and dropped at inference |
| Kimi K2 — [2507.20534v2](https://arxiv.org/abs/2507.20534v2) §2.3, Table 2 | 1.04T / 32B | 384 with 8 active, plus 1 shared | MLA with 64 heads | 61 layers, width 7168; MuonClip optimizer |
| gpt-oss-120b — [2508.10925v1](https://arxiv.org/abs/2508.10925v1) §2 | 116.8B / 5.1B | 128 with 4 active | GQA (64 heads, 8 KV heads); layers alternate a 128-token band with full attention | Pre-norm RMSNorm; gated SwiGLU; RoPE; 36 layers, width 2880; weights quantized to about 4.25 bits |

**Total versus active.** Active parameters are what one token passes through, so they set compute per token. Total parameters must all be in memory, so they set the memory needed to hold the model. A model with 671B total and 37B active parameters needs the memory of a 671B model and the per-token compute of a much smaller one. [L10 §1](10-frontier.md#1-dense-versus-mixture-of-experts) works an example.

**Multi-head latent attention.** DeepSeek-V2 §2.1.2 stores, for each token and layer, one low-rank latent from which that layer's keys and values are reconstructed, in place of the keys and values themselves. With the dimensions the paper gives (128 heads of width 128, a KV compression dimension of 512, and a 64-dimensional key that carries position separately because, as §2.1.3 says, RoPE does not survive the compression):

$$\text{standard cache per token per layer} = 2 \cdot 128 \cdot 128 = 32{,}768 \text{ elements}, \qquad \text{latent cache} = 512 + 64 = 576 \text{ elements}.$$

That arithmetic is mine, from the stated dimensions. Check it against the paper's own comparison table before quoting it. The cost is extra projection work at each step to turn the latent back into keys and values. Grouped-query attention and MLA are two answers to the same problem: GQA keeps fewer heads at full width, MLA keeps one compressed vector.

### 5. Released in 2026

By 2026 nearly every large open release is a mixture of experts, and the differences between models have moved into the attention layers. These rows were read on December 4, 2026 at the depth shown; treat them as a reading map, not as verified specifications.

| Model and source | Total / active | What the source states about the block | Read at |
|---|---|---|---|
| Step 3.5 Flash — [2602.10604v2](https://arxiv.org/abs/2602.10604v2) §2.2 | 196B / 11B | 45 layers; 288 routed experts with 8 active, plus 1 shared; three sliding-window layers (window 512) per full-attention layer; GQA with 8 KV heads; RoPE | Architecture section |
| GLM-5 — [2602.15763v2](https://arxiv.org/abs/2602.15763v2) §2.1 | 744B / 40B | 80 layers; 256 experts; MLA; a sparse attention design taken from DeepSeek | Architecture section, in part |
| Arcee Trinity Large — [2602.17004](https://arxiv.org/abs/2602.17004) §2 | 400B / 13B | 60 layers, width 3072; 256 routed experts with 4 active, plus 1 shared; three sliding-window layers per global layer; QK-norm; GQA (48 heads, 8 KV heads); SwiGLU | Architecture section |
| Nemotron 3 Super — [2604.12374](https://arxiv.org/abs/2604.12374) §2.1 | 120.6B / 12.7B | 88 layers interleaving Mamba-2 state-space layers and MoE layers with a few global attention layers; no positional embeddings | Architecture section |
| DeepSeek-V4 — [2606.19348](https://arxiv.org/abs/2606.19348) §2 | 1.6T / 49B (Pro) | Compressed sparse attention with a sliding-window branch; multi-query attention with shared keys and values in place of MLA; RoPE on part of the head dimensions | Architecture section, in part; the configuration table was not reached |
| MiniMax-M2 — [2605.26494v2](https://arxiv.org/abs/2605.26494v2) §2.1 | 229.9B / 9.8B | 62 layers, width 3072; 256 experts with 8 active; full attention with GQA (48 heads, 8 KV heads); RoPE | Architecture section |
| Mellum 2 — [2605.31268](https://arxiv.org/abs/2605.31268) §2.2, Table 2 | 12B / 2.5B | 28 layers, width 2304; 64 experts with 8 active, no shared expert; three of four layers use a 1,024-token window; QK-norm; pre-norm RMSNorm; RoPE base 500,000; untied embeddings | Architecture section; the most complete block specification of this group |
| Gemma 4 — [2607.02770v2](https://arxiv.org/abs/2607.02770v2) §2 | Dense sizes to 31B, and a 26B MoE with 3.8B active | Local and global layers at 5:1; QK-norm; pre- and post-norm RMSNorm; RoPE on part of the dimensions of global layers | Architecture section, in part |
| Kimi K3 — [2607.24653v2](https://arxiv.org/html/2607.24653v2) §2 | 2.8T / 104B | The course's main case study; see [L10 §6–§7](10-frontier.md#6-kimi-delta-attention-kda) | [P14 brief](../exercises/attention-alternatives/README.md) |

Patterns across the group:

- **A few global layers among many cheap ones.** Step 3.5 Flash, Trinity, Mellum 2 and Gemma 4 all interleave short-window layers with occasional full-attention layers. Nemotron 3 and Kimi K3 put a recurrent or state-space layer in the cheap position instead. The [hybrid memory arithmetic in L10 §7](10-frontier.md#7-hybrid-architectures) applies to all of them.
- **QK-norm has become common** (Gemma 3 and 4, Qwen3, OLMo 2, Trinity, Mellum 2).
- **Active fractions are small.** Active parameters are between about 3% and 21% of the total in every MoE row above.

Some widely used 2026 releases published weights and a model card without an architecture paper; the Qwen 3.5 to 3.8 releases are in that group, with layer layouts given on their model cards. For those, the config and card are the only primary sources, and Architecture 01's `not found` column will be longer.

### 6. Looped depth: the same layers applied more than once

A **looped** Transformer runs a block of layers several times on the hidden state. With $L$ distinct layers in the looped block and $R$ passes, the model has the parameters of $L$ layers and performs $R \cdot L$ layer applications:

$$h_0 = P(x), \qquad h_{r+1} = F_\theta(h_r) \ \text{for } r = 0, \dots, R-1, \qquad \hat{y} = G(h_R).$$

$F_\theta$ is the shared block. $P$ and $G$ are ordinary, unshared layers before and after it; several released models loop only a middle section and keep such a prelude and coda.

**What it saves and what it does not.** Parameters, and so weight memory, follow $L$. Compute per token follows $R \cdot L$: every pass costs a full forward through the block. A looped model is therefore smaller to store than an unshared model of the same effective depth, and no cheaper to run.

**Where the idea comes from.** Sharing weights across depth is older than its current name. [Universal Transformers](https://arxiv.org/abs/1807.03819) (Dehghani et al., July 2018) applied one block recurrently over depth with adaptive halting. [ALBERT](https://arxiv.org/abs/1909.11942) (2019) shared parameters across the layers of BERT to cut its size. [Deep Equilibrium Models](https://arxiv.org/abs/1909.01377) (2019) treated a weight-tied network of unbounded depth as a fixed-point problem. The phrase "looped transformer" appears in [Giannou et al.](https://arxiv.org/abs/2301.13196) (January 2023), which is the earliest use found for this note, and was carried to trained models by [Yang et al.](https://arxiv.org/abs/2311.12424) later that year. What changed in 2025 and 2026 is scale: [Ouro](https://arxiv.org/abs/2510.25741) pretrained looped language models, and several labs then shipped models with a looped section. No single 2026 lab invented it.

**Released looped models.** The layouts below come from a secondary source, Sebastian Raschka's [architecture gallery](https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing/), read December 4, 2026. They were not checked against each model's own report, so confirm a layout there before citing it.

| Model | Maker | Layout as the gallery describes it |
|---|---|---|
| Ouro-Thinking 2.6B | ByteDance | Up to four passes, with a learned exit gate |
| Nanbeige 4.2 3B | Nanbeige LLM Lab | The whole 22-layer stack run twice: 44 layer applications |
| Inkling 2 Mini | Thinking Machines Lab | 24 layers, with layers 7–18 run three times: 48 applications |
| GLM-5.4 | Z.ai | 78 layers, with layers 27–54 run twice: 106 applications |

Not every lab chose to loop. StepFun's [Step 5 Preview write-up](https://platform.stepfun.com/blog/inside-step-5-preview) (October 2026) names looped and recurrent transformers as one answer to the difficulty of training very deep stacks and says it scaled the unshared depth to 92 blocks instead.

**Design questions a looped model must answer,** as organized by a November 2026 survey ([Le et al., v2](https://arxiv.org/abs/2611.35712v2)):

- **How strict is the sharing?** Every parameter shared, or small per-pass corrections added.
- **Does the block know which pass it is on?** Some designs re-inject the input at each pass or condition on progress through the loop.
- **When does it stop?** A fixed $R$, or an exit rule: a learned exit probability, or a test on how much the output distribution changed between passes.
- **What happens to the KV cache?** Position $t$ now has keys and values at every pass of every looped layer. Keeping all of them multiplies the cache by $R$ for those layers. The survey describes designs that keep one cache per pass and designs that reuse the keys and values of a single pass. Check this before applying the Lab B formula to a looped model.

**Evidence, with its limits.** The survey reports a comparison from Saunshi et al. (2025) in which 12 layers looped twice scored higher on a mathematics benchmark than an unshared 24-layer model (34.3 against 29.3) and had worse perplexity (7.90 against 7.40). It also reports that for one looped model, raising the number of passes from 8 to 32 raised a benchmark score from 58.5% to 65.2% while throughput fell from 726 to 201 tokens per second. All of these are the survey's reports of other authors' numbers. The survey's own conclusion is that whether sharing helps depends on which resource is constrained and which metric is used.

### 7. Moving the KV cache off accelerator memory: a case study

**High-bandwidth memory (HBM)** is the memory packaged with an accelerator. It holds the weights and, while a request is being served, that request's KV cache. A long session keeps its cache for as long as it lasts, so on a machine serving many long sessions the cache, and not arithmetic, limits how many requests can run at once. [Inference and serving §2–§3](inference-serving.md#2-why-decode-is-memory-bandwidth-bound) gives the background.

MiniMax's M4 report, [*MiniMax-M4: Scaling Model Intelligence Under Compute Constraints*](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf) (a PDF in the model's repository, dated December 3, 2026, with no version number or arXiv listing), is built around that constraint. It is used here as a case study in designing attention for the memory hierarchy. Everything below is the report's own account, read December 4, 2026.

**The model** (abstract, §4.2): 2.74T total and 66B active parameters; 68 layers, the first four dense; 384 routed experts with 4 active, plus one shared; hidden size 7,168; a one-million-token context.

**The attention layer** (§2.1; the report calls it MSA2, a revision of the [MSA](https://arxiv.org/abs/2606.13392) design the same lab published in June 2026). Four choices each make the cache smaller or easier to place:

| Choice | What the report states | Why it matters for memory |
|---|---|---|
| One shared key–value vector | 128 query heads and one KV head; each token caches a single 256-dimensional vector per layer that serves as both key and value | The per-token cache is small and has a fixed, simple layout |
| Block-sparse reads | Tokens are grouped into blocks of 16; each query reads 128 selected blocks, a fixed 2,048 tokens whatever the context length | What a step must *read* stops growing with context |
| A compressed index | A separate small indexer scores blocks from four compressed keys per block | Choosing blocks is cheap, and the index is small enough to stay in fast memory |
| Selection two layers ahead | The blocks layer $n$ will read are chosen from the output of layer $n-2$ | There is time to fetch those blocks from slower storage before they are needed |

**The storage tier** (§3.3.2; the report calls it MFlashKV). The full history is not discarded: complete per-token keys and values are kept, on local or remote SSD. Accelerator memory holds the compressed index, some pinned blocks and a cache of recently used blocks. With 16-token blocks, 256 dimensions and 8-bit values, one block is 4,096 bytes, which §3.1 notes is exactly one 4 KiB SSD page.

This is the block table of [inference and serving §4](inference-serving.md#4-fragmentation-and-pagedattention) with one more idea added: a block's physical location can be a slower tier, and the attention rule is designed so that the engine knows early which blocks to bring back.

**Size, by my own arithmetic from those dimensions** (the report gives no such figure): $256$ bytes per token per layer $\times\ 68$ layers $\approx 17.4$ KB per token, so about 17 GB of keys and values for one session at one million tokens.

**What the report shows and what it does not.**

| Claim | Evidence in the report | Missing |
|---|---|---|
| The attention kernel is faster than the earlier design | Kernel throughput ratios (Fig. 6), stated as excluding the indexer and block selection | End-to-end timing that includes them |
| The model serves efficiently on accelerators with less HBM | One throughput point on an accelerator that the report lists with half the HBM of the comparison system (Fig. 1b), compared with other models' figures taken from a third-party benchmark | The same harness for both sides; the context length and batch of the run; whether SSD offload was active in it |
| Most of the cache can live on SSD | The design in §3.3.2 and the page-alignment fact | Any measurement: bytes per token, share of the cache on SSD, hit rate in accelerator memory, read latency, the effect on latency of a late read. The report defers these to a companion paper that was not public when this note was written |
| Sparse attention does not cost quality | Benchmark scores for the whole model | An ablation against full attention, or over block size and lookahead distance |

Weights and code had not been released at the time of reading, so none of this had been independently reproduced. The report is a clear example of a **design** claim that is well specified and a **systems** claim that is not yet supported; keep the two apart in a ledger.

### 8. What a config file tells you

A `config.json` lists sizes and switches: layer count, width, query heads, KV heads, MLP width, vocabulary size, a RoPE base, sometimes a window size, whether embeddings are tied, and for MoE the expert counts. From those you can compute parameters and cache size.

It does not record the order of operations. Whether normalization is applied to a sub-layer's input, output or both, how the MLP gate is wired, whether queries and keys are normalized, and which layers are local are properties of the model code, selected by the architecture name in the config. The paper is where a family explains those choices, and section 9 shows the papers do not always state them either. When paper and config are both silent, the model code at a pinned revision is the last primary source.

### 9. Stated, inherited and missing

Go back to the right-hand column of the table in section 3. An architecture section does one of three things with each component:

- **States it.** Gemma 2 §2 gives the soft-cap values and the formula. You can cite it.
- **Inherits it.** Phi-3 says its block is similar to Llama 2. Mixtral says it has the architecture of Mistral 7B, and the Mistral 7B paper itself does not state its normalization, activation or position encoding. Llama 3 says it does not deviate significantly from Llama 2. To fill in the block you follow the chain back, and you should record that your entry is inherited and from where.
- **Leaves it out.** Bias terms and embedding tying are missing from most of these papers. DeepSeek-V2 defers "tiny details" to an earlier model.

Papers also contain slips. Gemma 3 gives its vocabulary as 256k in one section and 262k in another. Neither number is yours to choose between; record both and check the tokenizer.

This is the same habit as the [claim ledger](10-frontier.md#11-reading-a-frontier-report-with-a-claim-ledger): every entry carries its source and how it was established.

## Common failures

| Symptom | Likely cause | How to check |
|---|---|---|
| Parameter count is off by about $V \cdot d$ | Embeddings assumed tied when they are untied, or the reverse | Compare with and without one embedding matrix; read the tying field or the paper's table |
| Count slightly too low on a Qwen2-family model | QKV biases omitted | Add one bias vector per query, key and value projection, each as wide as that projection's output, and recheck |
| Attention parameters too high | Key and value projections sized with query heads | Use $h_{kv} \cdot d_h$ for the key and value output widths |
| KV-cache estimate far above what the paper reports | Every layer counted as full attention in a model with local or latent layers | Count local layers at their window and latent layers at their latent size |
| Memory estimate for an MoE model far too low | Active parameters used where total parameters belong | Memory follows total; compute per token follows active |
| A card says "RMSNorm, pre-norm" for a model whose paper does not say so | Inherited through "same as" without recording the chain | Tag the entry with the paper it actually came from |
| Two sources give different vocabulary sizes | Special or control tokens counted in one and not the other, or a slip in the paper | Record both; check the tokenizer at the pinned revision |
| A looped model's compute estimated from its parameter count | Parameters follow distinct layers; compute follows layer applications | Multiply the looped block's cost by its number of passes |
| KV cache of a looped model computed as if each layer ran once | Each pass of a looped layer may keep its own keys and values | Find the model's stated cache rule for passes before using the Lab B formula |
| A design choice is credited with a model's quality | The paper changed several things at once | Look for an ablation that holds the rest fixed; if there is none, say so |

## Check yourself

1. From memory, draw the LLaMA block and mark the three places where it differs from the original Transformer block.
2. Llama 3's 8B model has 32 layers, 32 query heads, 8 KV heads and head width 128. Compute its KV-cache elements per token. What would it be with 32 KV heads?
3. Gemma 2 alternates a 4096-token window with global attention. At a context of 8192 tokens, what fraction of the full-attention KV cache does it need? State your assumption about which layers are local.
4. Qwen2 keeps a bias on the query, key and value projections and Qwen3 removes it. Write the change in parameter count for one layer, in terms of your own symbols.
5. OLMo 2 normalizes the output of each sub-layer and LLaMA normalizes the input. Write both block equations. In which one does the attention sub-layer read the residual stream without normalizing it first?
6. For DeepSeek-V3, which number tells you how much memory the weights need at a given precision, and which tells you roughly how much arithmetic one token costs?
7. Using the dimensions in section 4, recompute the MLA and standard cache sizes for 61 layers. At what context length does the standard cache exceed one gigabyte in 16-bit floats? And the latent cache?
8. Mixtral's paper says it has the architecture of Mistral 7B. List the block properties you would still not know after reading both papers.
9. Pick one row of the 2026 table. Which of its fields could you confirm from a config file alone, and which would need the paper?
10. A model has 24 layers and runs layers 7–18 three times. How many layer applications does one token cost? How many layers of parameters does it store? If every pass keeps its own keys and values, how many layer-caches does a position have?
11. Using the M4 dimensions in section 7, recompute the cache per token and per one-million-token session. How many 16-token blocks does one layer hold at that length, and what fraction of them does one query read?
12. Write one claim-ledger row for the statement that most of M4's cache can live on SSD. What single measurement would you ask for first?
13. Three of the 2026 models interleave cheap layers with a few global ones. For one of them, write the cache size as a function of context length and compare it with an all-global model of the same depth.

## Going deeper

| Source | Read | Why |
|---|---|---|
| [LLaMA](https://arxiv.org/abs/2302.13971v1) (Touvron et al., 2023) | §2.2 | The shared recipe in one page |
| [Llama 2 v2](https://arxiv.org/abs/2307.09288v2) | §2.2, Table 1, Appendix A.2.1 | GQA introduced to the family, with its ablation |
| [The Llama 3 Herd of Models v3](https://arxiv.org/abs/2407.21783v3) | §3.2, Table 3 | A full size table; what a paper inherits without restating |
| [Mistral 7B](https://arxiv.org/abs/2310.06825v1) | §2 | Sliding-window attention and the rolling-buffer cache |
| [Mixtral of Experts](https://arxiv.org/abs/2401.04088v1) | §2.1, Table 1 | The smallest clear MoE description |
| [Gemma v4](https://arxiv.org/abs/2403.08295v4), [Gemma 2 v3](https://arxiv.org/abs/2408.00118v3), [Gemma 3](https://arxiv.org/abs/2503.19786v1), [Gemma 4 v2](https://arxiv.org/abs/2607.02770v2) | §2 and Table 1 of each | One family changing its attention pattern, normalization and logit control across four releases |
| [Qwen](https://arxiv.org/abs/2309.16609v1), [Qwen2 v4](https://arxiv.org/abs/2407.10671v4), [Qwen2.5 v2](https://arxiv.org/abs/2412.15115v2), [Qwen3](https://arxiv.org/abs/2505.09388v1) | §2.3; §2.2.1 and Table 1; §2 and Table 1; §2 and Tables 1–2 | The most explicit statements of bias and tying choices; per-size tables to check your parameter function against |
| [Phi-3 v4](https://arxiv.org/abs/2404.14219v4) | §2 | A block defined by reference to another model |
| [SmolLM2](https://arxiv.org/abs/2502.02737v1) | §4, Appendix A Table 6 | A small model with a complete size table |
| [2 OLMo 2 Furious v3](https://arxiv.org/abs/2501.00656v3) | §2.1, §3.3 | Reordered normalization and QK-norm, each with a stability argument; data and code are released |
| [DeepSeek-V2 v5](https://arxiv.org/abs/2405.04434v5) | §2.1 (MLA), §2.2 (DeepSeekMoE) | Latent attention derived step by step |
| [DeepSeek-V3 v2](https://arxiv.org/abs/2412.19437v2) | §2.1.2, §2.2, §4.2 | Load balancing through a routing bias; multi-token prediction |
| [Kimi K2 v2](https://arxiv.org/abs/2507.20534v2) | §2.3, Table 2 | A trillion-parameter MoE whose table sits beside DeepSeek-V3's |
| [gpt-oss model card](https://arxiv.org/abs/2508.10925v1) | §2 | A compact, complete block description with quantized weights |
| [Step 3.5 Flash v2](https://arxiv.org/abs/2602.10604v2), [Arcee Trinity Large](https://arxiv.org/abs/2602.17004), [Mellum 2](https://arxiv.org/abs/2605.31268) | The architecture section of each | 2026 sliding-window and global hybrids with full configuration tables |
| [Nemotron 3 Super](https://arxiv.org/abs/2604.12374), [DeepSeek-V4](https://arxiv.org/abs/2606.19348), [GLM-5 v2](https://arxiv.org/abs/2602.15763v2), [MiniMax-M2 v2](https://arxiv.org/abs/2605.26494v2) | The architecture section of each (optional) | State-space hybrids and compressed attention; read in part for this note |
| [Kimi K3 v2](https://arxiv.org/html/2607.24653v2) | §2 | The course's main frontier case study, in [L10](10-frontier.md) |
| [Looped Transformers: Architecture, Training, and Inference v2](https://arxiv.org/abs/2611.35712v2) (Le et al., 2026) | The formulation, and the sections on exit rules and KV caching | A survey that organizes the design space of section 6 |
| [Universal Transformers](https://arxiv.org/abs/1807.03819), [Looped Transformers as Programmable Computers](https://arxiv.org/abs/2301.13196), [Ouro](https://arxiv.org/abs/2510.25741) | Abstract and model section of each (optional) | The origin of depth sharing, the origin of the name, and the first large pretrained looped language models |
| [MiniMax-M4 technical report](https://github.com/MiniMax-AI/MiniMax-M4/blob/main/docs/MiniMax_M4_Technical_Report.pdf) (December 3, 2026, unversioned) and [MSA](https://arxiv.org/abs/2606.13392) | §2.1, §3.1, §3.3.2 of the report; the MSA paper for the earlier design | Section 7's case study; pin a repository commit when citing, since the file has no version |

Next: [Architecture 01](../exercises/architecture-survey/README.md) has you rebuild three of these rows from the config and the paper.
