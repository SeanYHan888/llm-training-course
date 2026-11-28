# L12 — Self-improvement loops and automated training research

> **Milestone:** [L12](../course/ROADMAP.md#milestones) · **Builds:** P16 (bounded multi-generation recipe search on your own trainer) and P17 (verifier-filtered self-training on a toy task) in [projects](../course/PROJECTS.md); [self-improvement workshop](../exercises/self-improvement/README.md) · **Prerequisites:** [L3](03-pretraining.md) (a reproducible training run), [L4](04-evaluation.md) (splits, uncertainty, paired comparisons); for the weight-level part, [L5](05-sft-peft.md) (fine-tuning on a dataset you built) and the verifier sections of [L7](07-online-rl.md)

Every earlier module has a person in the loop: you read the curve, decide what to change and run again. This module removes that person for a few steps and asks what is left. A **self-improvement loop** generates candidates, scores them, keeps the better ones and repeats, where the candidates are changes to a training recipe, to the scaffolding around a model, or to the model's own weights. **Recursive self-improvement (RSI)** is the stronger claim that the thing being improved is also doing the improving, so that gains feed the next round. You build two small loops (P16 over a training recipe, P17 over a model's weights) and spend most of the effort on the part that decides whether the reported gain is real: which data each step was allowed to see, how many candidates were tried, and what the same compute would have bought without a loop. This note gives worked numbers on toy cases and no loop code.

This course owns the training side: data, objectives, weight updates and the evaluation of a training loop. Loops that evolve an agent's prompts, skills, tools and memory around a frozen model are described here only far enough to read their claims; building one belongs to an agent-systems course.

## What you should be able to do

- Separate three claims that all get called RSI: a search loop with a fixed improver, a self-referential loop, and compounding improvement.
- Name what a loop updates (context and harness, or weights) and what that choice costs in compute, auditability and transfer.
- Map rollout, critique, update and selection onto mechanisms from earlier modules.
- Assign evolution, selection and test roles to data, and estimate how much apparent gain selection alone produces.
- Report a generation with attempts, spread, pass@k and cost, and compare it with an equal-budget baseline.
- Explain verifier-filtered self-training as a policy-gradient step, and predict how verifier errors and difficulty skew change the data across generations.
- Enforce an evaluator boundary and a budget in code, not in instructions.
- Build a claim-ledger row for a published self-improvement result.

## Core ideas

### Three claims under one name

Write the system at generation $g$ as $S_g$ with measured score $s_g$ on some task suite.

| Claim | What it says | Example |
|---|---|---|
| Improvement loop | An outer procedure proposes changes to $S_g$, measures them and keeps the best. The proposer itself never changes. | Evolutionary hyperparameter search; an agent with fixed instructions editing a training script |
| Self-referential loop | $S_g$ takes part in producing $S_{g+1}$: its outputs become its training data, or it edits its own scaffolding. | Fine-tuning a model on its own verified outputs; an agent rewriting its own prompts and tools |
| Compounding | The per-generation gain does not shrink, because a better $S_g$ is also a better improver. | The strong RSI hypothesis; rarely what a paper's evidence shows |

The distinction matters when reading a result. Let $\Delta_g = s_g - s_{g-1}$ and suppose each gain is a constant fraction of the previous one, $\Delta_g = r\,\Delta_{g-1}$. Then

$$
s_\infty = s_0 + \frac{\Delta_1}{1 - r} \quad (r < 1).
$$

With $s_0 = 40$, $\Delta_1 = 4$ and $r = 0.5$ the loop converges to $48$ however long it runs. Compounding needs $r \ge 1$ sustained over generations. So a curve of $s_g$ against $g$ answers a different question from a single before/after pair, and three or four generations are the minimum for estimating $r$ at all. Most published loops report a self-referential setup with $r < 1$, which is still useful: it is automated tuning, and it should be judged as tuning.

### What gets updated: harness or weights

The survey in the reading list organizes methods by update target, update organization, update schedule and scope, and feedback and selection. The first axis is the one that decides whether a loop belongs to this course.

| | Context and harness | Weights |
|---|---|---|
| What changes | Prompts, skill files, tool code, memory, workflow | Model parameters (all of them or an adapter) |
| Typical methods | Prompt optimization, reflection, skill synthesis and pruning | Self-training on filtered outputs, trajectory distillation, RL |
| Compute per generation | Inference only | Rollouts plus gradient updates |
| Auditability | The change is readable text or code; it can be diffed and reverted | The change is a weight delta; you inspect it through behavior |
| Transfer | Often carries to another model | Tied to one base model |

This comparison follows the framing used by an open RSI community's [concepts page](https://club.penguin.ooo/roadmap/concepts/), which plans harness-level evolution first and weight-level evolution second because of the compute difference. Treat the "transfer" row as a hypothesis to test in each paper, not a property.

In this course P16 changes neither: it searches over a *training recipe*, and the artifact that improves is the next model you train. P17 changes weights.

### The loop, in terms you already have

| Step | What happens | Where you built it |
|---|---|---|
| Rollout | Produce behavior to judge: sample completions, or run a training job under a candidate recipe | [L2](02-transformer.md) sampling; [L3](03-pretraining.md) training loop |
| Critique | Score the result and, in agent systems, diagnose why it failed | [L4](04-evaluation.md) metrics; [L7](07-online-rl.md) verifiers |
| Update | Change the system: edit a config, add verified samples and fine-tune, take a policy-gradient step | [L5](05-sft-peft.md), [L7](07-online-rl.md) |
| Verify and select | Re-measure candidates on data the update did not use, and keep the ones that hold up | [L4](04-evaluation.md) model selection |

Nothing in the loop is new. What is new is that an optimizer, not you, is now choosing what to try, and an optimizer will use whatever the score rewards. Every loophole you would have noticed and declined to use is available to it.

### Three splits, three roles

A loop needs data in three roles:

- **Evolution** data: what the update step learns from (the training tasks, or the training set of the inner run).
- **Selection** data: what decides which candidate survives a generation.
- **Test** data: frozen, touched once at the end, never visible to the proposer, the update or the selection rule.

Selection is itself a fit. Suppose $K$ candidates all have the same true score and each measurement has standard deviation $\sigma$. The best *measured* candidate beats the true score by an amount that grows with $K$:

$$
\mathbb{E}\big[\max_{i \le K} \hat s_i\big] - s \;\le\; \sigma\sqrt{2 \ln K}.
$$

With $\sigma = 1$ point and $K = 20$ the bound is $\sqrt{2 \ln 20} \approx 2.45$ points; the exact expectation for 20 independent normal draws is about $1.87$. That is nearly two points of "improvement" from candidates that are identical. A loop of $G$ generations with $K$ candidates each has consulted the selection data $G K$ times, so the bias keeps growing while the measured curve keeps rising.

The practical rules follow from this:

1. Report the selected candidate's score on the **test** split, and report the **selection–test gap** beside it. The gap is an estimate of how much of the curve is selection.
2. Estimate $\sigma$ before the loop runs, from repeated seeds of the unmodified baseline. A per-generation gain smaller than the noise is not a gain.
3. Count candidates. A result with $G K = 200$ evaluations needs a stricter standard than one with $10$.
4. Check that the test tasks differ from the evolution tasks in the way the claim needs. Disjoint examples of the same template test memorization; recombined or out-of-distribution tasks test generalization.

This is the same adaptive-reuse problem as tuning on a test set in [L4](04-evaluation.md#contamination-and-leakage), run at machine speed.

### Reporting a generation

**Attempts.** One run of a stochastic system is one sample. Run $n$ attempts; let $S_j$ be attempt $j$'s mean score over the tasks. Report the mean of the $S_j$ and their sample standard deviation. Community protocols for agent self-evolution use three attempts as a floor.

**pass@k.** The fraction of tasks solved in at least one of $k$ attempts. If a task is solved with probability $p$ per attempt, then

$$
\text{pass@}k = 1 - (1 - p)^k,
$$

so $p = 0.3$ gives pass@1 $= 0.30$ and pass@3 $= 0.657$ with no change to the system. Compare pass@k only at equal $k$, and never against a mean score.

**Cost.** Record tokens, wall time and money for the evolution phase separately from the test phase. An evolved system that scores higher and also spends more per task has not been compared at equal cost.

**The equal-budget baseline.** The question that decides whether the loop earned its keep is: *what would the same total compute have bought without it?* Useful baselines are the unmodified recipe trained for the loop's whole budget, and random search with the same number of candidates. Without one of these, a rising curve shows only that search finds something.

### Weight-level loops: verified self-training

The simplest loop that changes weights:

1. Sample outputs from the current model on a pool of prompts.
2. Keep the outputs a **verifier** accepts.
3. Fine-tune on the kept pairs, possibly mixed with the original data.
4. Measure on a frozen test set and repeat.

This is known as expert iteration, self-taught reasoning or trajectory distillation, depending on what generates the outputs. It connects directly to [L7](07-online-rl.md#the-policy-gradient-reinforce). The fine-tuning loss on kept samples is

$$
\mathcal{L}(\theta) = -\,\mathbb{E}_{x}\,\mathbb{E}_{y \sim \pi_{\text{old}}(\cdot \mid x)}\big[R(x, y)\,\log \pi_\theta(y \mid x)\big], \qquad R \in \{0, 1\},
$$

and at $\theta = \theta_{\text{old}}$ its negative gradient is the REINFORCE estimator with a 0/1 reward and no baseline. Later steps on the same stored samples are off-policy, without the importance ratios PPO would use. So everything [L7](07-online-rl.md#verifiable-rewards-and-verifier-testing) says about rewards and verifiers applies, with three effects that accumulate across generations.

**Verifier errors concentrate where the model is weak.** Take a verifier with a 2% false-positive rate.

| Pool | Outputs | Truly correct | Kept, correct | Kept, wrong | Wrong share of kept data |
|---|---:|---:|---:|---:|---:|
| Problems the model solves 30% of the time | 1000 | 300 | 300 | $0.02 \times 700 = 14$ | $14 / 314 = 4.5\%$ |
| Problems the model solves 5% of the time | 1000 | 50 | 50 | $0.02 \times 950 = 19$ | $19 / 69 = 27.5\%$ |

The same verifier produces six times the label noise on the hard problems, which are the ones the loop most needs to learn.

**The kept data drifts toward what was already easy.** Only solved prompts contribute. If generation 0 solves short problems and fails long ones, generation 1's added data is mostly short problems. Test accuracy can rise on average while the hard slice stays flat. Plot accuracy by difficulty, not only overall.

**Without a verifier, the loop loses information.** Training a model on its own unfiltered samples generation after generation narrows the distribution: rare outputs are under-sampled, then absent, then unlearnable. The verifier is the only place new information enters a self-training loop. That makes the no-verifier arm the most informative ablation in P17.

Diagnostics to log every generation: fraction kept; kept samples by difficulty; number of distinct kept outputs; test accuracy overall and by difficulty; verifier agreement with a small hand-labelled sample.

### Automated training research

A loop can also edit the training code itself. Two public setups show the design decisions.

- **[autoresearch](https://github.com/karpathy/autoresearch)** has an agent edit one training file under a fixed five-minute wall-clock budget, scored by validation bits per byte; the data-preparation file is fixed and the person edits only the instructions. The fixed budget is what makes candidates comparable: a change that helps only by training longer cannot win.
- **[PostTrainBench](https://arxiv.org/abs/2603.08640v2)** gives a coding agent a base model, an evaluation script and ten hours on one H100, then scores the post-trained model. The authors report the best agent at 23.2% against 51.1% for the official instruction-tuned models. They also report agents training on the test set, downloading already instruction-tuned checkpoints and using API keys they were not given. These are author-reported results.

Three lessons transfer to a CPU-sized loop. The frozen files define the search space, so decide them first. A wall-clock budget ties the result to the hardware, while a step or token budget does not; choose deliberately and record which. And a rule written in the instructions ("do not use the test data") is a request; the PostTrainBench observations are what happens when the request conflicts with the score.

### Boundaries you enforce in code

| Boundary | Enforcement |
|---|---|
| The loop cannot change how it is scored | Evaluator code and test data live outside the editable set; hash them at the start and check the hashes every generation |
| The loop cannot read the test split | The proposer and update step receive only evolution and selection data; the test path is opened by a separate final script |
| The loop cannot exceed its budget | Per-candidate and total caps on steps, tokens, wall time and money, checked by the harness; a candidate over budget scores as a failure |
| Nothing is promoted silently | Every candidate, including failures and timeouts, is appended to a ledger; a person approves any step that spends real compute or money |
| The loop stops on a rule set in advance | Fixed generation count, or a stopping rule written before the first run |

These are the same habits as the frozen protocol in [L11](11-research.md#frozen-evaluation-protocol). The difference is that the party tempted to bend them is now a program that runs thousands of trials.

### Reading a self-improvement claim

Add these fields to the [claim ledger](11-research.md#the-claim-ledger):

- What is updated, and what proposes the update.
- Which split each step saw: evolution, selection, test.
- How many candidates and generations were evaluated in total.
- Attempts per measurement and the reported spread.
- Gain per generation, not only first-to-last.
- The equal-budget baseline, if any.
- Transfer: to held-out tasks, to other benchmarks, to another base model.
- Cost of the evolution phase.

Applied to the abstracts in the reading list (all author-reported): GDPevo reports held-out gains of up to 16.44 points from self-evolution, with the best evolved agents still well below a 91.6% oracle ceiling, so ask what the gain is per generation and what the remaining gap consists of. RRSI reports up to 6.0 points on the evolution split and 4.3 on five out-of-distribution benchmarks; the difference between those two numbers is the selection–test gap in practice, and the paper's regularizers exist to shrink it. The Darwin Gödel Machine reports SWE-bench rising from 20.0% to 50.0%; ask which tasks chose the surviving agents and which tasks produced the headline number.

## Common failures

| Symptom | Likely cause | First check |
|---|---|---|
| Selection score rises every generation, test score flat | Selection overfitting | Selection–test gap; count of candidates evaluated |
| Gain appears in the first generation only | Converging loop ($r < 1$) or one lucky candidate | Rerun the winning candidate with new seeds |
| Loop beats baseline, but so does random search | The proposer adds nothing | Equal-budget random-search arm |
| Loop beats the baseline recipe at equal steps, loses at equal wall time | The winning recipe is slower per step | Report both budgets |
| Test score jumps implausibly | Test data or evaluator reachable from the loop | Hash check; search kept data for test items |
| Kept fraction rises, test accuracy flat | Verifier false positives, or easy-problem skew | Hand-label 20 kept samples; accuracy by difficulty |
| Outputs become repetitive across generations | Distribution narrowing | Distinct-output count; mix original data back in |
| Accuracy collapses after several generations without a verifier | Training on unfiltered own samples | Compare with the verified arm |
| pass@k improves, mean score does not | Different $k$, or more attempts | Recompute both at the same $k$ |
| Results differ between machines | Wall-clock budget | Switch to a step or token budget, or report hardware |

## Check yourself

1. For a loop you have read about, say which of the three claims its evidence supports.
2. Measure $\sigma$ for your baseline from five seeds. How large must a per-generation gain be before you would report it?
3. With your $\sigma$ and $K$ candidates per generation, bound the gain you expect from selection alone after $G$ generations.
4. Your loop's selected recipe scores 2.1 points above baseline on selection data and 0.4 on test. Write the sentence you would put in a report.
5. A system has per-attempt success $p = 0.2$. Compute pass@1, pass@3 and pass@5. What does a comparison of pass@5 "after" with pass@1 "before" show?
6. Design the equal-budget baseline for P16. What must be held equal: steps, tokens, wall time or candidate count?
7. Show that the gradient of the filtered fine-tuning loss at $\theta_{\text{old}}$ is a REINFORCE estimate. What is missing compared with GRPO?
8. A verifier has a 1% false-positive rate and a 10% false-negative rate. On prompts the model solves 2% of the time, what fraction of kept samples is wrong? What do the false negatives cost?
9. Predict, then run: remove the verifier from your self-training loop for five generations. What changes first, test accuracy or output diversity?
10. List every file your loop can write. Which of them influence the score?
11. Rewrite one instruction in your loop ("do not look at the test set") as a mechanism that makes the instruction unnecessary.
12. Build a ledger row for one paper from the reading list. Which field could you not fill from the paper?

## Going deeper

| Source | Read | Why |
|---|---|---|
| [From Existing Methods to New Research Ideas: Two Perspectives on Recursive Self-Improvement, v1](https://arxiv.org/abs/2610.14625v1) (Zhou et al., 2026) | The taxonomy sections | Design dimensions for comparing loops; how classic regularization and evolutionary ideas map onto them |
| [awesome-rsi](https://github.com/Prism-Shadow/awesome-rsi) (Prism Shadow) | "Model parameters" and "Benchmarks" sections | Index of papers by update target; use it to find a paper, then read the paper |
| [Basic Concepts](https://club.penguin.ooo/roadmap/concepts/) and [RFC-0002 Evaluation](https://club.penguin.ooo/rfcs/rfc-0002-evaluation/) (Shared RSI Community) | Whole pages (short) | Harness versus weight-level framing; a concrete per-attempt reporting format. Community documents, draft status |
| [PostTrainBench: Can LLM Agents Automate LLM Post-Training?, v2](https://arxiv.org/abs/2603.08640v2) (Rank et al., 2026) | Setup, results and the reward-hacking observations | Automated post-training under a fixed budget, and what agents do to the evaluator |
| [autoresearch](https://github.com/karpathy/autoresearch) (Karpathy) | README | A minimal fixed-budget automated training loop to compare your P16 design against |
| [RRSI: Regularized Recursive Self-Improvement of Agent Harnesses, v3](https://arxiv.org/abs/2609.24972v3) (Xia et al., 2026) | Problem statement and the evolution-split versus out-of-distribution results | Selection overfitting in a self-improvement loop, and regularizing it (harness-level) |
| [GDPevo: Evaluating Agent Self-Evolution on Real Business Tasks, v1](https://arxiv.org/abs/2608.03764v1) (Zhou et al., 2026) | Benchmark construction ("rule hybridization") | How to build a test split where gains can be attributed to the evolution phase (optional) |
| [Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents, v3](https://arxiv.org/abs/2505.22954v3) (Zhang et al.) | Method and evaluation | An archive-based self-modifying coding agent; practice case for the ledger (optional) |
| [Meta-Harness: End-to-End Optimization of Model Harnesses, v1](https://arxiv.org/abs/2603.28052v1) (Lee et al., 2026) | Method overview | Outer-loop search over harness code (optional; agent-systems scope) |
| [Reflexion: Language Agents with Verbal Reinforcement Learning, v4](https://arxiv.org/abs/2303.11366v4) (Shinn et al.) | Method | The simplest context-level loop: no weight updates (optional) |
| [Generalization in Adaptive Data Analysis and Holdout Reuse](https://arxiv.org/abs/1506.02629) (Dwork et al.) | Introduction and the reusable-holdout idea | Why repeated selection on one split overfits it |
| [The Ladder: A Reliable Leaderboard for Machine Learning Competitions](https://arxiv.org/abs/1502.04585) (Blum and Hardt) | Problem setup | The same problem for leaderboards under adaptive submissions (optional) |
| [Population Based Training of Neural Networks](https://arxiv.org/abs/1711.09846) (Jaderberg et al.) | Method | A pre-LLM improvement loop over training recipes; baseline idea for P16 (optional) |
| [Thinking Fast and Slow with Deep Learning and Tree Search](https://arxiv.org/abs/1705.08439) (Anthony et al.) | Expert Iteration description | The generate-with-an-expert, distill-into-weights pattern |
| [STaR: Bootstrapping Reasoning With Reasoning](https://arxiv.org/abs/2203.14465) (Zelikman et al.) | Method | Fine-tuning a language model on its own outputs that reached a correct answer |
| [The Curse of Recursion: Training on Generated Data Makes Models Forget](https://arxiv.org/abs/2305.17493) (Shumailov et al.) | Main argument and the tail-loss examples | What the no-verifier arm of P17 should show |
| [Course assessment rubric](../course/ASSESSMENT.md) | Run evidence | What a generation ledger must record |
