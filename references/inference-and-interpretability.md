# Reading list — Inference, latent features and J-space

Compiled October 3, 2026 from the agreed [Inference 01](../exercises/inference/README.md) and [Interpretability 01](../exercises/interpretability/README.md) lessons. Sources were checked during course preparation on October 3. October 6 update: use these as on-demand references for the practical activities in the lesson guides. The earlier reading timeboxes below are optional reference budgets, not prerequisites or extra assignments; current activity budgets are in those guides.

These readings fit inside the existing ten-hour investigation. Times are estimates, not recorded study time. Your progress tracker owns the schedule, tasks and progress.

## 1. KV-cache foundations

**[How caching works — Hugging Face](https://huggingface.co/docs/transformers/en/cache_explanation)**

- Read: attention matrices, the cache explanation and attention-mask discussion.
- Time: 15 minutes within the memory-accounting session.
- Focus: which tensors can be reused when one token is appended, and which must be computed again?
- Takeaway to explain: prefill versus incremental decoding, with a small tensor-shape drawing.

## 2. PagedAttention and vLLM

**[Efficient Memory Management for Large Language Model Serving with PagedAttention — Kwon et al. (2023), v1](https://arxiv.org/abs/2309.06180v1)**

- Read: skim §§2–3 as needed; focus on §§4.1–4.3 and Figures 4–7.
- Time: 30 minutes reading plus 15 minutes for a short paper card and feedback.
- Focus: how do logical token blocks map to noncontiguous physical KV-cache storage?
- Paper card: the problem, your own block-mapping drawing, and one limitation or unresolved question.
- Optional: §6 evaluation, only if time remains. Report its speedups as author-reported results, not your measurements.

## 3. SGLang and shared-prefix reuse

**[SGLang: Efficient Execution of Structured Language Model Programs — Zheng et al., v2](https://arxiv.org/html/2312.07104v2)**

- Read: skim §2 for context, then focus on §3.
- Time: 30 minutes reading plus 15 minutes for a short paper card and feedback.
- Focus: how can several branching calls reuse a common token prefix?
- Paper card: the problem, your own prefix-tree drawing, and one limitation or unresolved question.
- Optional: §§6.1 and 6.3. Leave §§4–5 for later. Historical comparisons do not establish a current package ranking.

## 4. Neurons, distributed features and SAE latents

Start with **[Decomposing language models into understandable components — Anthropic](https://www.anthropic.com/research/decomposing-language-models-into-understandable-components)**, then read **[Towards Monosemanticity: Decomposing Language Models With Dictionary Learning — Bricken et al. (2023)](https://transformer-circuits.pub/2023/monosemantic-features/index.html)**.

- Read: the short overview, then the paper's introduction and **Problem Setup**, especially **Features as a Decomposition**. Skim one feature example.
- Time: 15 minutes overview + 25 minutes paper + 20 minutes drawing/explanation = 60 minutes.
- Focus: why is an individual neuron not necessarily an interpretable concept? How does a sparse autoencoder decompose an activation vector?
- Takeaway to explain: neuron activation versus distributed feature versus SAE latent. An SAE latent belongs to a separately trained analysis model; it is not automatically an original LLM neuron.
- Save: one sketch and one limitation of assigning a human-readable label to a feature.

## 5. J-space, the Jacobian lens and causal evidence

Start with **[A global workspace in language models — Anthropic (2026)](https://www.anthropic.com/research/global-workspace)**, then read **[Verbalizable Representations Form a Global Workspace in Language Models — Gurnee et al. (2026)](https://transformer-circuits.pub/2026/workspace/index.html)**.

- Overview selection: **How we found the J-space** and **Claude thinks in its J-space** — 10 minutes.
- Paper selection: the introduction's **The Jacobian Lens and the J-space**, the multi-hop internal-reasoning example, and **Limitations** — 20 minutes. Defer full Methods derivations.
- Visualization: **[Neuronpedia J-lens demo](https://www.neuronpedia.org/jlens)** → **Multi-Hop Reasoning** — 20 minutes. Compare **Versus Logit-Lens** only if time remains.
- Reflection: 10 minutes to record your prediction, the observed readout, the published intervention/result and one limitation.
- Total: 60 minutes, including the demo and reflection.

Keep the distinction explicit: **J-space** names the studied representations; **J-lens** names the probing method. Seeing a word in a readout is weaker evidence than showing that a controlled intervention changes the answer. The lens is approximate and incomplete, not an exhaustive transcript of reasoning. Label published demo outputs as demo-provided evidence, not a locally reproduced experiment.

## 6. Neuron steering — L13/P18, outside the Inference 01 budget

**[neuron-explorer at commit `7ec363d`](https://github.com/lyramakesmusic/neuron-explorer/tree/7ec363d2d9686802a1b4aa7c6d8a2627b1759159)** (MIT; read November 28, 2026)

- What it is: a steering-first explorer for Qwen3.5-4B. Every MLP neuron in a layer is pushed up and down on a few prompts and ranked against random-direction controls, alongside logit, R, J++ and S lens rows, direct-path connections and top web-text contexts.
- Read: the README for the views and sweep design; `research_log.md` for the dose calibration and control checks; `explorer/agent_methodology.md` (optional) for a workflow that tries to break a neuron's label.
- Focus: which views show what a neuron responds to, which show what it writes, and which control separates a neuron's effect from that of any push of the same size?
- Use: the audit component of [Interpretability 02](../exercises/interpretability/neuron-steering.md), after you have built the same checks on your own decoder. The brief lists what the repository ships and what needs a GPU sweep.
- Label its results author-reported for one model. It does not train SAEs or use activation patching.

## 7. Serving engines — P19/P20, outside the Inference 01 budget

Read December 4, 2026. vLLM's latest release was v0.34.0 (November 16, 2026) and SGLang's was v1.0.0 (December 4, 2026). Pin a release at activation and match the documentation to it.

**Engine documentation, for [Inference 03](../exercises/inference/engine-hands-on.md):**

- vLLM: [quickstart](https://docs.vllm.ai/en/stable/getting_started/quickstart/), [installation](https://docs.vllm.ai/en/stable/getting_started/installation/), [architecture overview](https://docs.vllm.ai/en/stable/design/arch_overview.html), [prefix-caching design](https://docs.vllm.ai/en/stable/design/prefix_caching/) and [production metrics](https://docs.vllm.ai/en/stable/usage/metrics/).
- SGLang: [install](https://docs.sglang.io/docs/get-started/install.md), [quickstart](https://docs.sglang.io/docs/get-started/quickstart.md), [radix cache eviction policies](https://docs.sglang.io/docs/advanced_features/radix_eviction_policy.md) and the [router guide](https://docs.sglang.io/docs/advanced_features/dp_dpa_router_guide.md).
- Focus: which part of the engine owns which state, and which counters would confirm or refute a prediction about prefix reuse?

**A production engine to read, not to run: [DeepInfer @ `68f0edb`](https://github.com/deepseek-ai/DeepInfer/tree/68f0edbe7f273b2465303b014a5b763b0d3643df)** (Apache-2.0; DeepSeek-AI; read December 4, 2026 at the commit of December 2, 2026)

- What it is, in its README's words: the inference framework behind DeepSeek's production service, released with offline inference for one model, DeepSeek-V4.1-Flash. The README says it was originally built primarily on vLLM.
- What the release leaves out, also per the README: a KV cache system, the disaggregation of vision encoding, prefill and decode into separate deployments, and load balancing across replicas. So it shows an engine core, not a whole service.
- Hardware: the README lists NVIDIA SM100 GPUs and Huawei Ascend 950 NPUs, on Linux. It is not a laptop or single-GPU route, and nothing in the course asks you to run it.
- Read: the [deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/doc/inference_deployment_qa.md) for how a large service splits prefill from decode and why; then, for the [Inference 03](../exercises/inference/engine-hands-on.md) source map, the engine core under `csrc/engine/` (`scheduler.hpp`, `block_allocator.cpp`, `block_manager.hpp`, `sequence.hpp`) and `deepinfer/worker/`. Those paths come from the repository's file listing; the files were not read for this list.
- Focus: which of your P19 components appear here under the same names, and which features in its README (batch-invariant inference, deterministic sampling) correspond to the token-for-token invariant you tested?
- Label its throughput, cost and scale figures author-reported.

**Small from-scratch engines, to compare with your own after [Inference 02](../exercises/inference/serving-engine.md).** Each is a complete implementation of what P19 asks you to write, so read them only after your component passes its checks.

| Repository | What its README says it is | Runs on | Use |
|---|---|---|---|
| [nano-vllm @ `bb823b3`](https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8) (MIT) | A lightweight vLLM implementation built from scratch, about 1,200 lines of Python; offline generation only, with prefix caching, tensor parallelism and compilation | Depends on `flash-attn` and `triton`, which points to an NVIDIA GPU; the README states no hardware requirement | Read `engine/scheduler.py` and `engine/block_manager.py` beside your scheduler and paged store |
| [mini-sglang @ `9a91cfa`](https://github.com/sgl-project/mini-sglang/tree/9a91cfafe754aa85daee49998176275667eb58f2) (MIT) | A compact implementation of SGLang, about 5,000 lines of Python, with a radix cache, chunked prefill and an OpenAI-compatible server | Linux with the NVIDIA CUDA toolkit; the README says macOS and Windows are not supported | Read its radix cache if you chose the tree design for prefix reuse |
| [tiny-llm @ `d979564`](https://github.com/skyzh/tiny-llm/tree/d979564cf581c87d628971a66839413b745c516a) (Apache-2.0) | A course for building a small vLLM with Qwen on Apple silicon using MLX arrays; one week covers continuous batching and paged KV | Apple silicon | An alternative exercise sequence. The repository ships a reference solution, so it cannot serve as assessed work as it stands |

The file names for nano-vllm come from its repository listing; their contents were not read for this list. Star counts and benchmark numbers in these READMEs are author-reported.

## Optional later — outside the current reading budget

| Material | Start with | Purpose |
|---|---|---|
| [Toy Models of Superposition — Elhage et al. (2022)](https://transformer-circuits.pub/2022/toy_model/index.html) | **Background & Motivation** and **Demonstrating Superposition** | Geometric intuition for representing more features than dimensions |
| [FlashAttention — Dao et al. (2022)](https://arxiv.org/abs/2205.14135) | Abstract, introduction and algorithm overview | Distinguish attention memory-traffic optimization from KV-cache allocation/reuse |
| [Official Jacobian-lens implementation](https://github.com/anthropics/jacobian-lens) | README, then Methods alongside code after autograd/Jacobian foundations | Prepare a later bounded reproduction; pin revisions before execution |
| [SGLang request tutorial](https://docs.sglang.io/docs/basic_usage/send_request) and [vLLM automatic prefix caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/) | One request example and the prefix-cache explanation | Deferred package comparison; match moving documentation to the release used |

## How to use this list

Begin with the current code, hand simulation or visual example. Consult the relevant selection to explain a mechanism or verify a claim, then use it to improve the artifact and record one uncertainty. Keep notes and progress in the existing project owner. Reading completion alone does not establish mastery; the lesson guides contain the learner exercises and review criteria.
