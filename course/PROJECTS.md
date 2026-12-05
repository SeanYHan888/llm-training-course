# Bounded project options

These are proposed slices, not active tasks. Each produces a useful artifact and is sized to finish in about three weeks at the learner's chosen pace. Estimates are focused learner hours and are already included in milestone forecasts; divide by your weekly hours to plan dates. Revise scope if actual work exceeds the estimate.

The [schedule](SCHEDULE.md) budgets project work alongside reading and assessment. Use the hours the learner gives the project when choosing its window. Student ideas may substitute a deliverable through [idea intake](IDEAS.md) only when the same required criteria and assessment standard remain covered. A module may span several execution projects; a project can contribute to several milestones.

| Slice | Milestone | Deliverable | Initial hours |
|---|---|---|---|
| P01 | L0/L1 | Shape/gradient diagnostic and one small learner-written training loop | 6–9 |
| P02 | L2 | Tokenizer round-trip and segmentation investigation | 6–9 |
| P03 | L2 | Tiny causal-attention computation with shape/mask tests | 6–9 |
| P04 | L2/L3 | Integrate understood components into a tiny decoder and overfit one batch | 6–9 |
| P05 | L3 | Reproducible small-corpus run and checkpoint-resume comparison | 6–9 |
| P06 | L3/L4 | Data-quality or leakage audit with one controlled comparison | 6–9 |
| P07 | L5 | One SFT example traced through template, collator, masks and loss | 4–6 |
| P08 | L5 | Bounded adapter run, reload and held-out comparison | 6–9 |
| P09 | L6 | Toy DPO objective, pinned source comparison and prior-paper connection | 6–9 |
| P10 | L7 | Reward/verifier audit and hand-traced policy update | 4–6 |
| P11 | L7 | Small online-RL run with fixed rollout/token/time limits | 6–9 |
| P12 | L8 | Resource budget and one measured optimization | 6–9 |
| P13 | L9 | Tiny multiprocess equivalence and restart test | 6–9 |
| P14 | L10 | Linear attention → Kimi KDA recurrence → K3 mechanism/claim investigation | 6–9 |
| P15a | L11 | Capstone question, frozen protocol and baseline | 6–9 |
| P15b | L11 | One treatment/ablation and failure analysis | 6–9 |
| P15c | L11 | Reproduction package and oral defense | 6–9 |
| P16 | L12 | Bounded multi-generation recipe search on the learner's trainer with split roles, a generation ledger and an equal-budget control | 6–9 |
| P17 | L12 | Verifier-filtered self-training on a toy task with a no-verifier arm, plus one self-improvement claim-ledger row | 6–9 |
| P18 | L13 (elective) | Hooks and lens check on the learner's decoder, the same hooks ported to GPT-2 small for a neuron steering sweep with random-direction controls, and one audited neuron label from a published explorer | 6–9 |
| P19 | Inference (elective) | A small serving engine around the learner's decoder: batched decode, a paged KV store, a continuous-batching scheduler and prefix reuse, each checked token-for-token against single-request decoding | 6–9 |
| P20 | Inference (elective) | One production engine run under a fixed workload with controlled cache state, and a map from the learner's P19 components to that engine's source at a pinned release | 6–9 |

The bounded deliverable may be an intermediate component with its own tests/report. It is not a promise to complete a full Stanford assignment in nine hours. Start with a component whose immediate prerequisites can be demonstrated through a small attempt; teach missing foundations in context before dependent operations. P11 requires a working generation backend; P12's GPU claims require suitable hardware. CPU demonstrations retain narrower labels.

At activation, record the project in the learner's tracker with outcome, deliverable, the learner's chosen start/target finish and weekly hours, acceptance checks and compute cap. Do not turn the whole months-long course into one dated execution project.

## Transformer implementation route

P03 and P04 form the [Transformer workshop](../exercises/transformer/README.md), two bounded stages:

- **P03: Single-head to multi-head attention** — estimated 8 focused hours. Begin with one head, then implement four heads at fixed model width, with causality, reference-equivalence and gradient checks.
- **P04: Tiny decoder-only Transformer** — estimated 9 focused hours after attention and training-loop readiness. Integrate embeddings, one decoder block, vocabulary projection, shifted loss and greedy generation; overfit one fixed batch.

At 3 hours/week each stage takes about three weeks. Single-head attention can start inside [Inference 01](../exercises/inference/README.md) Lab A; reuse that work and count it once. Pin the runtime before execution. Instructor scaffolding is not completed learner work.

## P14 — Linear attention, Kimi KDA and K3

Use the [workshop brief](../exercises/attention-alternatives/README.md) to specialize P14's existing attention-mechanism investigation. Budget nine focused hours: two and a half for linear attention, one for a parallel scan over the gated recurrence, two and a half for KDA, one for a K3 claim ledger and two for setup, review and repair. The nine hours are included in L10's 15–25 hours; broader report study and final defense use its remaining allocation.

Entry evidence: working causal attention and KV-cache comparisons with explained shapes; use L2/L3 evidence for the report's training context. Begin with tiny fixed inputs and one head on CPU. At three hours/week the slice takes about three weeks; choose dates at activation after readiness. If prerequisites or repair exceed the budget, split the slice into separately bounded deliverables before activation. Full KDA layers, fused kernels and model training are outside this slice.

## P16–P17 — Self-improvement loops

Use the [workshop brief](../exercises/self-improvement/README.md). Each slice is budgeted at eight focused hours inside L12's 20–30; the rest covers the study note, repair and the milestone defense.

P16 entry evidence: a reproducible small-corpus run (P05) and a frozen evaluation with a measured noise floor (P06). P17 entry evidence: a fine-tuning run on a dataset the learner assembled (P07–P08) and a tested verifier (P10). Both run on CPU with tiny models and a scripted proposer. A language-model proposer costs API money and needs its own authorization; GPU-scale automated research is outside these slices. **Capstone fold.** The L11 capstone is one of these loops, chosen at P15a activation. For the chosen loop the workshop components map onto the capstone slices and are not repeated as a separate P16 or P17:

| Capstone slice | From the chosen loop |
|---|---|
| P15a — question, frozen protocol, baseline | Frozen harness and split roles; baseline and noise floor (P16) or task, verifier and seed model (P17) |
| P15b — treatment and failure analysis | The loop itself and its control arms; the selection–test gap or per-difficulty analysis |
| P15c — reproduction package and defense | Ledger, manifest and a fresh variation; defends L11 and the loop's L12 criteria together |

The other loop remains an eight-hour standalone slice. The capstone keeps its full P15 budget and rubric; the fold removes about eight hours of duplicated loop work from the course total.

## P18 — Neuron steering investigation

Elective: P18 and L13 are outside the core forecast. Use the [workshop brief](../exercises/interpretability/neuron-steering.md). Budget nine focused hours: two for activation hooks, a lens check and a steering-equivalence check on the learner's decoder, one for porting them to GPT-2 small, one and a half for per-neuron activation statistics and top contexts, two for a steering sweep with random-direction controls, one and a half for auditing one neuron label in [neuron-explorer](https://github.com/lyramakesmusic/neuron-explorer/tree/7ec363d2d9686802a1b4aa7c6d8a2627b1759159) and one for setup, review and repair. The nine hours are included in L13's 15–25 hours; reading-level SAE/J-lens work and the milestone defense use the rest.

Entry evidence: a working decoder (P04) for the first component and L4 comparison habits for the sweep. Everything runs on CPU; pin the `transformers` version and GPT-2 revision at activation. Loading Qwen3.5-4B in the explorer is optional and depends on local memory; the explorer's GPU sweep is outside this slice. At three hours/week the slice takes about three weeks; choose dates at activation after readiness.

## P19–P20 — Serving engines

Elective: both slices are outside the core forecast and belong to the inference elective, which has no milestone ID. They add 12–18 hours if taken.

P19 uses the [serving-engine brief](../exercises/inference/serving-engine.md). Budget nine focused hours: two each for the batched decode loop, the paged KV store, the scheduler and prefix reuse, and one for setup, review and repair. Entry evidence: a decoder with cached decoding that matches its uncached reference (P04 and [Inference 01](../exercises/inference/README.md) Labs A–B) and the Lab C hand traces. Everything runs on CPU with tiny tensors. P19 is the allocator and prefix simulator that Inference 01 left for a later lab.

P20 uses the [engine hands-on brief](../exercises/inference/engine-hands-on.md). It absorbs Inference 01's deferred Lab D and its optional engine experiment; count that work once. Entry evidence: P19's scheduler and paged store, so that there is something of the learner's own to map onto the engine's source. Running a production engine depends on hardware the engine supports, and a GPU run needs an authorized allocation and a bounded run plan under the [compute plan](../operations/COMPUTE.md). Until then the source-mapping half can proceed and the measured half stays pending.

Where criteria match, P19 can supply L2 cache evidence and L8 memory-accounting evidence, counted once. Serving evidence can also count toward a related serving or agent-systems course.
