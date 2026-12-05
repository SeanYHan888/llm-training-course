# Source guide

Checked September 28, 2026. This is a selective reading map, not a requirement to finish every resource. Teaching questions and experiments are our own curriculum design. Recheck moving docs and select exact sections before a lesson.

The [syllabus](../course/SYLLABUS.md) assigns reading purposes to each module and defines the lesson contract. Use references to answer a concrete implementation or evidence question. Offer exact sections and a short timebox when useful; reading is optional support by default. Source-based claim investigations still need the relevant original evidence, which can be inspected alongside the artifact. This guide owns source roles and provenance, while the syllabus owns instructional placement. A student-suggested source enters through [idea intake](../course/IDEAS.md); it does not automatically expand the required reading list.

The [study notes](../notes/README.md) are the in-repo explanation for every module; each ends with a "Going deeper" table of exact sections from the sources below. Papers stay as version-pinned links rather than local copies.

## Focused reading lists

- [Inference, latent features and J-space](inference-and-interpretability.md) — reference links and selected sections to support the current simulations and visual investigations.
- [Linear attention, Kimi KDA and K3](../exercises/attention-alternatives/README.md) — build sequence, checks and versioned primary references for P14.
- [Self-improvement loops](../exercises/self-improvement/README.md) — build sequence, checks and source roles for P16–P17; the full table is in the [L12 note](../notes/12-self-improvement.md#going-deeper).
- [Serving engines](inference-and-interpretability.md#7-serving-engines--p19p20-outside-the-inference-01-budget) — engine documentation and small from-scratch engines for P19–P20.
- [Open-model architectures](../notes/model-architectures.md#going-deeper) — the papers and reports in which each open model family describes its architecture, for L10.
- [Neuron steering](../exercises/interpretability/neuron-steering.md) — build sequence, checks and the pinned neuron-explorer commit for L13/P18.

## Course sources

| Source | Role | Read when / question |
|---|---|---|
| [CS336 Spring 2026](https://cs336.stanford.edu/) | Main training backbone | L2–L10: connect architecture, data, optimization and systems |
| [CS336 basics assignment](https://github.com/stanford-cs336/assignment1-basics) | Optional original assignment / component specification | L2/L3 after prerequisites; pin a course-compatible commit and inspect current rules |
| [PyTorch basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) | Foundation bridge | L0/L1: tensors → data → model → autograd → optimization → save/load |
| [PyTorch autograd](https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html) | Mechanism reference | L1: what graph is recorded, which tensor gets gradients, what backward does |
| [Hugging Face LLM course](https://huggingface.co/learn/llm-course/chapter1/1) | Ecosystem bridge | L2/L5: model/tokenizer/dataset concepts; selected sections only |
| [Datasets processing](https://huggingface.co/docs/datasets/process) | Data API reference | L3/L5: inspect map/filter/split operations and retain provenance |
| [Transformers chat templates](https://huggingface.co/docs/transformers/chat_templating) | Input-contract reference | L5: inspect the exact serialized conversation and special tokens |
| [TRL documentation](https://huggingface.co/docs/trl/index) | Practical trainer/source route | L5–L7: see [ecosystem review](training-ecosystem.md) |
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Original architecture context | L2: distinguish original encoder–decoder design from our decoder-only model |
| [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) | Scaling-law case | L4/L8: which compute/data assumptions support an allocation rule? |
| [LoRA](https://arxiv.org/abs/2106.09685) and [QLoRA](https://arxiv.org/abs/2305.14314) | Efficient adaptation mechanisms | L5: distinguish trainable adapters, frozen base and quantized storage |
| [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) | Objective/assumptions | L6: derive the preference objective and connect it to actual tensors |
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | Evaluation tooling | L4/L11: inspect task config, prompting, scoring and raw results |
| [Transformers are RNNs, ICML 2020](https://proceedings.mlr.press/v119/katharopoulos20a.html) | Linear-attention foundation | P14: compare a causal feature-map reference with a recurrent state implementation; this is a different attention rule from softmax |
| [Kimi Linear v2](https://arxiv.org/html/2510.26692v2) | Kimi Delta Attention (KDA) mechanism | P14: §2.2 delta-rule foundations, §3 fine-grained gating, §4 hybrid architecture; optional kernel material later |
| [Kimi K3 v2](https://arxiv.org/html/2607.24653v2) | Recurring frontier-report case study | P14: §2.1 mechanism claim ledger; revisit §3 pretraining with L3/L4, §4 post-training with L5–L7, §5 systems with L8/L9, and §6 evaluation with L4/L10 |
| [Inkling 2 Small: Announcement](https://thinkingmachines.ai/news/inkling-2-small/) and [Model Card](https://thinkingmachines.ai/model-card/inkling-2-small/) (Thinking Machines Lab, Nov 2026) | Companion frontier-report case study (optional) | L10/L11 alongside Kimi K3: compare 594B-A17B MoE / SWA:FA / Block AttnRes choices, omitted pretraining data recipe, mixed RL and launch-blocking customizability evals |
| [End-to-End 4-Bit Training](https://thinkingmachines.ai/blog/end-to-end-4-bit-training/) (Thinking Machines Lab, Nov 2026) | Low-precision training recipe (optional) | L8/L10: NVFP4 MoE forward, MXFP8 backward with stochastic re-quantization and quantized communication; author-reported Blackwell speedups |
| [Score Centering Stabilizes Off-policy Reinforcement Learning v1](https://arxiv.org/abs/2609.20807v1) (Marek & Ryabinin, 2026) | Train/inference mismatch in online RL (optional) | L7/L10: drift from train/inference mismatch and additive score-centering correction |
| [Overtrained Language Models Are Harder to Fine-Tune](https://proceedings.mlr.press/v267/springer25a.html) (Springer et al., ICML 2025) | Pretraining–adaptation trade-off (optional) | L3/L5: catastrophic overtraining and increased parameter sensitivity under extended pretraining |
| [Sharpness-Aware Pretraining Mitigates Catastrophic Forgetting v1](https://arxiv.org/abs/2605.02105v1) (Watts et al., ICML 2026) | Loss-landscape flatness and plasticity (optional) | L3/L5/L8: SAM, large learning rates and shorter annealing for reduced forgetting under fine-tuning and quantization |
| [Pushing Frontiers in Open LM Post-Training](https://natolambert.com/slides/2026/cornell-post-training/talk) (Lambert, Cornell slides, Nov 2026) | Post-training landscape and RL compute overview (optional) | L7/L8/L10: Slides 7–10 (2022–2026 recipes and MOPD), Slides 12–14 (RL GPU-hours vs. FLOPs caveat and hidden RL sinks), Slides 15–18 (post-post-training) |
| [MiMo-V2-Flash Technical Report v2](https://arxiv.org/abs/2601.02780v2) (Xiaomi LLM-Core Team et al., 2026) | Multi-teacher on-policy distillation (optional) | L7/L10: specialist post-training merged into a single student via MOPD; pair with [RLHF Book Ch. 3](https://rlhfbook.com/c/03-training-overview#canonical-training-recipes) |
| [Never Give Up (NGU) v1](https://arxiv.org/abs/2609.13443v1) (Noukhovitch et al., 2026) | Zero-variance GRPO groups and compute allocation (optional) | L7/L4: dynamic rollout-batch expansion on all-wrong prompts and keeping RL compute comparisons fair |
| [The Art of Scaling RL Compute for LLMs v1](https://arxiv.org/abs/2510.13786v1) (Khatri et al., 2025) | RL scaling laws (optional) | L4/L7: predicting large-scale RL runs from smaller experiments |
| [RewardBench 2 v2](https://arxiv.org/abs/2506.01937v2) (Malik et al., 2025) | Reward-model evaluation benchmark (optional) | L6: evaluating reward models beyond overall accuracy |
| [Olmo Hybrid v4](https://arxiv.org/abs/2604.03444v4) (Merrill et al., 2026) | Hybrid recurrent/attention companion study (optional) | L10/P14: theory-to-practice companion alongside Kimi Linear and Kimi K3 |
| [Two Perspectives on Recursive Self-Improvement v1](https://arxiv.org/abs/2610.14625v1) (Zhou et al., Oct 2026) and the [awesome-rsi index](https://github.com/Prism-Shadow/awesome-rsi) | RSI taxonomy and paper index | L12: which design dimension does a method change, and what does its benchmark hold out? The index has no stated license; link only |
| [PostTrainBench v2](https://arxiv.org/abs/2603.08640v2) (Rank et al., Mar 2026) and [autoresearch](https://github.com/karpathy/autoresearch) (MIT) | Automated training research under a fixed budget | L12/P16: what is frozen, what is the budget, and how did agents reach the evaluator? Author-reported results; running either needs a GPU allocation |
| [RRSI v3](https://arxiv.org/abs/2609.24972v3) (Xia et al., 2026), [GDPevo v1](https://arxiv.org/abs/2608.03764v1) (Zhou et al., 2026), [Darwin Gödel Machine v3](https://arxiv.org/abs/2505.22954v3) (Zhang et al.) | Self-improvement claim-ledger cases (optional) | L12/P17: evolution-split versus held-out gain, attribution of test gains, selection data versus headline data. Harness-level systems; build work belongs to an agent-systems course |
| [Holdout Reuse](https://arxiv.org/abs/1506.02629) (Dwork et al.), [Expert Iteration](https://arxiv.org/abs/1705.08439) (Anthony et al.), [STaR](https://arxiv.org/abs/2203.14465) (Zelikman et al.), [The Curse of Recursion](https://arxiv.org/abs/2305.17493) (Shumailov et al.) | Mechanisms behind the L12 controls | L12: why selection overfits a reused split; distilling verified outputs into weights; what unfiltered self-training loses |
| [Shared RSI Community: concepts](https://club.penguin.ooo/roadmap/concepts/) and [RFC-0002 Evaluation](https://club.penguin.ooo/rfcs/rfc-0002-evaluation/) | Community framing and reporting format (optional) | L12: harness-level versus weight-level evolution; per-attempt records, pass@k and cost fields. Draft community documents, not peer-reviewed |
| [neuron-explorer @ `7ec363d`](https://github.com/lyramakesmusic/neuron-explorer/tree/7ec363d2d9686802a1b4aa7c6d8a2627b1759159) (MIT) | Steering-first neuron explorer for Qwen3.5-4B | L13/P18: audit one neuron label against its lens, connection and steering views; `research_log.md` for the author's controls. Results are author-reported for one model |

The neuron-explorer repository was read at commit `7ec363d` on November 28, 2026. The serving-engine documentation and repositories for P19–P20 and the family papers in the architecture comparison note were read December 4, 2026; that note records, per row, how much of each paper was read. The linear-attention proceedings page, Kimi Linear v2 and Kimi K3 v2 section routes above were checked October 7, 2026; the Inkling 2 Small publications, Score Centering v1, Springer et al. (ICML 2025), Watts et al. (arXiv:2605.02105v1) and Cornell post-training reading-list entries were checked November 28, 2026. The L12 self-improvement entries (arXiv records, repository READMEs and the community pages) were also checked November 28, 2026 at abstract/README level; full-text section routes are selected at activation. Paper versions are selected references; runnable package/source revisions remain to be pinned at lab activation.

## CS336 integration

Use the current course's basics, systems, scaling, data, and alignment/reasoning strands as references. Our route inserts foundation remediation and evaluation practice, spreads work into bounded projects, and gives DPO more weight because it connects to your research. Original assignment rules restrict directly AI-solved work; use learner implementations and conceptual feedback. Stanford dates, compute access, grading infrastructure and credit do not transfer to this course. Source: [course content and policy](https://cs336.stanford.edu/).

## Source-reading method

Start from one question and one pinned call path. For L5: dataset row → template/tokenizer → collator/masks → forward/loss → backward/update → save/reload. For L6: pair → policy/reference log-probabilities → objective → gradients. For L7: prompt → rollout → reward → grouping/advantage → objective → update. Identify actual symbols in the installed source at lesson preparation; avoid memorizing unstable internal filenames.

## Pins at activation

Record source URL, access date, course year/paper version, Git commit, Python and package versions, model/tokenizer revision, dataset revision, backend and device. Keep a lockfile with each runnable project. The website's current docs are not a tested dependency matrix. No environment has been selected yet.
