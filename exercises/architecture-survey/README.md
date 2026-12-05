# Architecture 01 — Read an open model from its config

Selected December 4, 2026 as a four-hour exercise inside L10's existing hours. It is not a new project or milestone. This is a future workshop brief, not an active assignment or completed learner artifact. Begin from the learner's own decoder and their Lab B memory calculator in the private `work/` folder; the learner writes the assessed code and cards.

## Question

Given only a released model's configuration file and its paper, can you say exactly what its decoder block computes, how many parameters it has and how large its KV cache is — and which of those statements came from the config, which from the paper and which you could not confirm?

The [L2 note](../../notes/02-transformer.md) taught each component on its own. Released models are particular combinations of those components. The [architecture comparison note](../../notes/model-architectures.md) lays the main open families side by side; this exercise has you rebuild three of those rows yourself from primary sources instead of trusting the table.

## Build sequence and checks

| Component | Small observable implementation goal | Evidence to inspect | Estimated hours |
|---|---|---|---:|
| Architecture cards | Choose three open models from three different families, at least one of them a mixture-of-experts or otherwise non-standard design. For each, fill a card from its `config.json` and its paper | One card per model; every entry tagged `config`, `paper §…`, `code` or `not found`; at least one entry per card that the config alone could not answer | 1 |
| Parameter count from the config | Write a function that takes the config fields of a dense decoder and returns its parameter count, with one term per component | Your count against the count published with the weights, at a stated tolerance; each remaining difference explained by a named term (tied or untied embeddings, biases, norm weights) or recorded as unexplained | 1.5 |
| KV cache from the config | Feed each model's layer count, KV heads and head width into your Lab B calculator | Bytes per token of context for each model at one stated dtype; the effect of KV heads versus query heads shown on one model; a note on any model whose cache your formula does not describe | 0.5 |
| One difference, traced | Pick one design choice on which two of your models differ, and write a claim-ledger row for the paper that introduced or justified it | Exact section, the evidence the authors give, the comparison conditions, and whether an ablation isolates that choice | 1 |

Four hours come from the part of L10's 15–25 hours that P14 does not use. The learner picks the pace and dates at activation.

## Mechanisms to learn through the builds

**The card.** Use these fields, and leave a field `not found` instead of guessing: model and revision; paper and version; layers, width, query heads, KV heads, head width; normalization type and where it is applied; position encoding and any stated base or scaling; attention pattern (full, sliding window, alternating, latent); MLP type and hidden width; bias terms; vocabulary size; whether input and output embeddings are tied; trained context length; for MoE, experts per layer, experts used per token, and total versus active parameters.

A config file records sizes and switches. It does not record the order of operations inside the block, so normalization placement, the exact MLP gating and anything a family treats as fixed usually has to come from the paper or the model code. Finding out which fields are missing is part of the exercise.

**Reading configs without downloading weights.** A `config.json` is a few kilobytes and can be read in the browser or fetched on its own. The parameter count is published with the weights' metadata on the model page, so no weight download is needed. Some model repositories ask you to accept a license before any file is visible. Whether to accept is your decision; several families publish configs without that step, and three of those are enough for this exercise.

**The parameter count.** Start from your own decoder: write its count term by term and check it against `sum(p.numel() for p in model.parameters())` in your code. Then generalize one term at a time — grouped KV heads shrink the key and value projections, a gated MLP has three matrices, untied embeddings count the vocabulary twice. The [L2 note](../../notes/02-transformer.md) has each formula. Run your function on a real config only after it reproduces your own model exactly. Restrict the function to dense decoders; for an MoE model, compute total and active parameters by hand for one layer and compare with what the paper reports.

**The KV cache.** The Lab B formula assumes every layer stores keys and values for every position at full head width. Check that assumption for each model. A sliding-window layer needs only its window, and a latent-attention design stores something other than per-head keys and values. Say what your formula would overstate, and by how much if the paper gives the numbers.

**The traced difference.** Use the ledger fields from the [L10 note](../../notes/10-frontier.md#11-reading-a-frontier-report-with-a-claim-ledger). A design choice that appears in a released model is evidence that it worked well enough in that recipe. It is not evidence that the choice caused the model's quality, unless the paper holds everything else fixed.

## Assessment and activation

Use [the assessment rubric](../../course/ASSESSMENT.md). Inspect the count function and its check against the learner's own decoder; ask the learner to draw one model's block from memory of their card and to explain one field they could not confirm. For transfer, hand the learner a config from a family they did not choose and ask for its parameter count and cache size before they look anything up. These artifacts can supply L10 evidence for active versus total parameters and for reading a report against its primary source; the L2 component formulas are assessed in L2.

Entry evidence: a working decoder whose parameter count the learner can state term by term (P04), and the Lab B memory calculator. Everything is reading and arithmetic on CPU; nothing is trained and no weights are downloaded.

Before activation, inspect the learner's tracker, choose dates, and pin the model revisions and paper versions the cards will cite.
