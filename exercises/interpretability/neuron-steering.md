# Interpretability 02 — Neuron steering: your decoder, then GPT-2 small

Selected November 28, 2026 for the elective milestone L13 and its project P18; neither is part of the core forecast. This is a future workshop brief, not an active assignment or completed learner artifact. Begin from the learner's decoder in their private `work/` code. Review that code before preparing interfaces and TODOs for the next component; the learner writes the assessed implementations.

## Question

What does one MLP neuron respond to, what does it write, and which experiment would show that its label is wrong?

[Interpretability 01](README.md) looked at published pictures. Here you produce the evidence yourself: first the instrumentation on your own decoder, where you can check every tensor by hand, then the investigation on GPT-2 small, which is deep and wide enough to have something to find. You then use the same standard to audit one claim in a published tool, [neuron-explorer](https://github.com/lyramakesmusic/neuron-explorer/tree/7ec363d2d9686802a1b4aa7c6d8a2627b1759159).

## Build sequence and checks

| Component | Small observable implementation goal | Evidence to inspect | Estimated hours |
|---|---|---|---:|
| Hooks and checks on your decoder | Capture the residual stream and MLP hidden activations at every layer of your decoder; apply the final norm and unembedding to each layer's residual; push one neuron two ways | Captured tensor shapes; captures unchanged after the forward pass; the last-layer lens reproduces the model's own logits at a stated tolerance; "add to the neuron's activation" and "add the scaled column to the MLP output" agree | 2 |
| Port to GPT-2 small | Load the pinned model, find its residual, MLP hidden and down-projection sites, and rerun the same checks | The same three checks pass on the new model; a note on what differed from your decoder (module names, weight orientation, bias, tied unembedding) | 1 |
| Read side | For a handful of GPT-2 neurons in one layer, compute activation extremes by sign over a fixed text sample and list the strongest contexts | A table of extremes per neuron; mid-range activations inspected alongside the top ones; one neuron whose contexts do not share a single pattern, or a statement that none was found in the sample | 1.5 |
| Write side | Push each chosen neuron up and down at several doses through its down-projection direction; repeat with random directions of matched norm | Next-token KL against dose; each neuron's rank within the random-direction controls; the dose at which generation breaks down | 2 |
| Published-tool audit | Open one neuron in neuron-explorer at the pinned commit and write an evidence ledger for its label | Ledger rows tied to the view each one comes from; one test that could falsify the label; every row marked author-provided or locally measured | 1.5 |
| Setup, review and repair | Review current code, pin the runtime and model revision, repair a consequential failure and perform a fresh variation | Correctness, understanding, transfer and limits under the course rubric | 1 |

Nine hours make up P18 inside L13's 15–25 hours. The rest of L13 covers the reading-level SAE and J-lens material (Interpretability 01, counted once if already done), the study note and the milestone defense. At three hours/week the slice takes about three weeks; the learner picks the pace and dates at activation.

## Mechanisms to learn through the builds

Start from the [study note](../../notes/interpretability.md): §1 for hooks and the residual sum, §5 for the lens, §7 for interventions and §9 for neuron steering, doses and controls.

For the lens check, the last layer is the test: a lens that does not reproduce the model's logits there has a bug, and nothing it shows at earlier layers can be trusted. A decoder with one block has only two residual states to read, which is enough to test the code and too little to study. That is why the investigation moves to GPT-2 small.

GPT-2 small (12 layers, width 768, 3,072 MLP neurons per layer, GELU without gating) was chosen on November 28, 2026 because it runs on a laptop CPU and its MLP matches the algebra in §9 of the note. It is not your code, so do not assume its layout matches yours: locate each site yourself and let the three checks tell you whether you found the right tensors. Porting your hooks to it is also the unfamiliar-code transfer the rubric asks for.

For the read side, a neuron is one coordinate of the MLP hidden activation (`[B, T, d_ff]`). Split the statistics by sign when the activation function allows negative values, since the two signs can respond to different things. Fix the text sample and record its source. GPT-2's training data is not public in a form you can check against, so say that the sample may overlap it.

For the write side, adding `δ` to neuron `n`'s activation changes the MLP output by `δ · W_down[:, n]`. Verify that on your decoder and again on GPT-2 before sweeping. Express every dose as a fraction of the median residual norm leaving that layer, so that pushes are comparable across neurons and layers. Random directions with the same norm are the baseline: any push that size changes the output, so a neuron's effect counts only as far as it stands out from the controls. Keep prompts, doses, seeds and decoding fixed across neurons and controls.

Zeroing a neuron and removing its output direction from the MLP output are different interventions, because other neurons also write along that direction. Say which one you ran.

## Using neuron-explorer

[neuron-explorer](https://github.com/lyramakesmusic/neuron-explorer/tree/7ec363d2d9686802a1b4aa7c6d8a2627b1759159) (MIT) applies the same idea to every MLP neuron of a layer in Qwen3.5-4B: each neuron is pushed up and down on a few prompts, the rollouts are kept, and units are ranked against random-direction controls. It also shows logit, R, J++ and S lens rows, direct-path connections between neurons and top web-text contexts. Facts below were read from the repository at commit `7ec363d` (November 1, 2026); recheck them at activation.

- **What ships.** About 200 MB of index caches under `explorer/cache/`: steer-lens, logit-lens, R, J++ and S lens indices, direct-path connections and the map layout. `runs/` (steered rollouts), `stats/` and the FineFineWeb contexts are not in the repository. They come from the sweep.
- **Running the explorer.** `uv sync`, then `uv run python explorer/server.py` serves `http://localhost:8791`. It loads Qwen3.5-4B locally (MPS, CUDA or CPU) for live steered chat, lens and inference over your own text. The README states no memory requirement, and whether the server starts without the model is unverified. Confirm disk and memory before downloading weights.
- **The sweep is out of scope.** It needs a CUDA GPU pod and a steering fork of vLLM. Do not run it for P18. A GPU run needs its own bounded plan under the [compute plan](../../operations/COMPUTE.md).
- **Leave the Claude tab off for the audit.** It drives the `claude` CLI with file tools and a shell in your home folder, and it would write the interpretation you are being assessed on.
- **If the explorer cannot run on your machine,** audit one finding in the repository's `research_log.md` instead: state the claim, the control it reports and what you would need to reproduce it.

`explorer/agent_methodology.md` is a useful optional read on breaking a label on purpose (matched near-miss texts, blind maximum, closing with next-token log-probabilities). `research_log.md` records the author's calibration and control checks. Treat both as author-reported observations about one model.

Create the evidence ledger when the audit starts, with these fields: neuron (layer and index) and commit; the label in your words; read-side evidence and its view; write-side evidence and its view, with dose; control or baseline shown; what would falsify the label; what you measured locally, if anything; conclusion and remaining uncertainty. Do not fill in results before looking.

## Assessment and activation

Use [the assessment rubric](../../course/ASSESSMENT.md). Inspect the lens check, the hook-equivalence check and the control comparison; ask the learner to trace one push from the neuron's activation to a changed logit and to explain what each view can and cannot establish. Select an unfamiliar modification at review. Substantially coached work needs a fresh independent variation. These artifacts can demonstrate L13's instrumentation, intervention and evidence criteria; the reading-level SAE/J-lens criteria and the milestone defense are assessed separately.

Entry evidence: a working decoder (P04) for the first component, and L4 comparison habits for the sweep. A trained P05 checkpoint is no longer required. If you have one, repeating the read side on it is an optional comparison, not part of the nine hours.

Before activation, inspect the learner's tracker and prerequisite code, choose dates, record the nine-hour allocation, and pin Python, PyTorch, the `transformers` version, the GPT-2 small model revision and the neuron-explorer commit. The learner's current environment has PyTorch but `transformers` still has to be installed; that setup counts against the budget. Everything runs on CPU. Downloading Qwen3.5-4B is optional and decided by the learner. If the budget is insufficient, split the deliverable before assigning dates.
