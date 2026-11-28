# Self-improvement loops: recipe search → verified self-training

Selected November 28, 2026 for L12/P16–P17 at the learner's request. This is a future workshop brief, not an active assignment or completed learner artifact. Both slices start from code the learner has already written: P16 from the P05 training run and P06 evaluation, P17 from the P07–P08 fine-tuning path and the P10 verifier. Review those artifacts before preparing interfaces and TODOs; the learner writes the assessed implementations in their private `work/` folder.

Concepts are in the [L12 study note](../../notes/12-self-improvement.md). No loop code is provided here or there.

## P16 — Recipe search over your own trainer

The loop proposes changes to a training recipe, trains under a fixed budget, scores the result and keeps the better candidates. The proposer is a script (random perturbations of a parent recipe), so this is an improvement loop with a fixed improver. Saying so plainly is part of the deliverable.

| Component | Small observable implementation goal | Evidence to inspect | Estimated hours |
|---|---|---|---:|
| Frozen harness | Declare evolution, selection and test roles for your data; declare which recipe fields the loop may change; fix a per-candidate budget in steps or tokens; hash the evaluator and test files | A written protocol dated before the first loop run; a hash check that fails when a test file is edited | 1.5 |
| Baseline and noise floor | Run the unmodified recipe with several seeds under the per-candidate budget | Selection-split mean and standard deviation; the smallest gain you will report | 1 |
| The loop | Parent → `K` mutated candidates → train → score on selection data → keep the best → repeat for `G` generations, appending every candidate to a ledger | A ledger with recipe, seed, budget used, score and status for every candidate, including failures; a per-generation curve | 2.5 |
| Controls | Spend the same total budget on (a) random search with `G·K` candidates and (b) the baseline recipe trained for the whole budget; then open the test split once | Test scores for the loop's winner and both controls; the selection–test gap; a reseeded rerun of the winner | 1.5 |
| Review, repair and a fresh variation | Review against the rubric and change one unfamiliar thing | Correctness, understanding, transfer and limits | 1.5 |

Questions the artifact must answer, in the learner's words:

1. Is the per-generation gain larger than the noise floor, and does it shrink across generations?
2. How much of the selection-split gain survives on the test split?
3. Does the loop beat random search at equal candidate count, and the long baseline at equal compute?
4. Which recipe fields ended up changed, and does the winner still win with new seeds?
5. Which of the three claims in the study note does this evidence support?

Keep `G` and `K` small enough that the whole experiment, controls included, fits the compute cap recorded at activation. Predict the total number of training runs before starting.

## P17 — Verifier-filtered self-training

The loop samples outputs from a tiny model, keeps those a verifier accepts, fine-tunes on them and repeats. The model's own outputs become its training data, so this loop is self-referential.

| Component | Small observable implementation goal | Evidence to inspect | Estimated hours |
|---|---|---|---:|
| Task and verifier | Choose a toy task with a programmatic correctness check and a difficulty knob (for example, an arithmetic or sequence-transformation task with a length parameter); write the verifier and its test table | A verifier test table with accepted and rejected edge cases; frozen test prompts stratified by difficulty | 1.5 |
| Seed model | Train a tiny model on a small seed set until it solves some, but not most, of the held-out prompts | Test accuracy overall and by difficulty at generation 0; a pilot showing the kept fraction is neither near zero nor near one | 1.5 |
| Generations | Sample on a prompt pool → verify → add kept pairs → fine-tune → evaluate, for several generations with a fixed per-generation budget | Per-generation log: fraction kept, kept samples by difficulty, distinct kept outputs, test accuracy overall and by difficulty | 2.5 |
| Arms | Repeat with (a) the verifier removed and (b) a verifier with an injected false-positive rate | Curves for the three arms on the same test prompts; a hand-labelled sample of kept pairs from the noisy arm | 1.5 |
| Claim ledger | Fill one ledger row for a published self-improvement result, using the fields in the study note | A learner-authored row with source locations and the field that could not be filled | 1 |

Questions the artifact must answer:

1. Where did test accuracy rise: on difficulties the seed model already partly solved, or beyond them?
2. What entered the training data that was not in the seed set, and what put it there?
3. What changed first in the no-verifier arm?
4. How did the wrong share of kept data vary with difficulty in the noisy arm? Compare with your prediction.
5. Show from your code which quantity plays the role of the reward, and what a GRPO update would do differently with the same samples.

The seed-model stage is a pilot: if the kept fraction is near zero or near one, change the task difficulty or seed size before running generations, and record the change. Do not write results into the log before running the loop.

## Boundaries

These hold for both slices and are checked at review.

- The loop's code cannot write to evaluator files or test data, and the hash check runs every generation.
- The test split is opened by a separate final script, once per arm.
- Per-candidate and total budgets are enforced by the harness. A candidate that exceeds its budget is recorded as a failure.
- Every candidate is logged, including crashes.
- The generation count or stopping rule is written down before the first run.

A language-model proposer (an assistant that reads the ledger and suggests the next recipe) is an optional extension to P16. It costs API money, so it needs a concrete spending authorization and its own cap first, and its instructions and model revision go in the run evidence. Running autoresearch or PostTrainBench themselves needs a GPU allocation and is outside these slices.

## Sources by role

| Question while building | Source |
|---|---|
| How do fixed-budget automated training loops frame the task? | [autoresearch README](https://github.com/karpathy/autoresearch); [PostTrainBench v2](https://arxiv.org/abs/2603.08640v2) |
| Why does repeated selection inflate the score? | [Holdout Reuse](https://arxiv.org/abs/1506.02629) (Dwork et al.); [L4 note](../../notes/04-evaluation.md#contamination-and-leakage) |
| What does a population-based recipe search look like? | [Population Based Training](https://arxiv.org/abs/1711.09846) (Jaderberg et al.) |
| What is the precedent for training on verified own outputs? | [Expert Iteration](https://arxiv.org/abs/1705.08439) (Anthony et al.); [STaR](https://arxiv.org/abs/2203.14465) (Zelikman et al.) |
| What should the no-verifier arm show? | [The Curse of Recursion](https://arxiv.org/abs/2305.17493) (Shumailov et al.) |
| Which paper should I audit for the ledger row? | [awesome-rsi](https://github.com/Prism-Shadow/awesome-rsi) index; [RSI survey v1](https://arxiv.org/abs/2610.14625v1) for the taxonomy |
| How do others record attempts and cost? | [RFC-0002 Evaluation](https://club.penguin.ooo/rfcs/rfc-0002-evaluation/) (draft community document) |

## Assessment and activation

Use [the assessment rubric](../../course/ASSESSMENT.md). Inspect the frozen protocol's date against the ledger, the hash check, the controls and the test-split access. Ask the learner to trace one candidate from proposal to ledger row and one kept sample from generation to gradient. Select an unfamiliar modification at review; candidates include a test file made reachable from the loop, a selection split shrunk to a few examples, a wall-clock budget replacing a step budget, and a verifier that accepts a malformed answer. Substantially coached work needs a fresh independent variation. These artifacts can demonstrate L12 and contribute L4 and L7 evidence, counted once.

Before activation, inspect the learner's tracker and prerequisite code, choose dates, record the eight-hour allocation for the slice and a compute cap, and pin Python/PyTorch. Activate P16 and P17 separately; one execution project is active at a time. One of the two loops is delivered as the L11 capstone (P15a–P15c) instead of as its own slice; see the [project catalog](../../course/PROJECTS.md#p16p17--self-improvement-loops) for the mapping. Choose which at P15a activation. If the pilot or prerequisites exceed the budget, split the deliverable before assigning dates.

Sources checked November 28, 2026 at abstract and README level. Results quoted from them elsewhere in the course are author-reported.
