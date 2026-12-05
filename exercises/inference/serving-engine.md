# Inference 02 — Build a small serving engine on your decoder

Selected December 4, 2026 as an elective inference project (P19). It is outside the core forecast. This is a future workshop brief, not an active assignment or completed learner artifact. Begin from the learner's decoder and cached-decoding code in their private `work/` folder. Review that code before preparing interfaces and TODOs for the next component; the learner writes the assessed implementations.

## Question

What does a serving engine have to keep track of so that many requests can share one model, and how do you show that none of that bookkeeping changed a single output token?

[Inference 01](README.md) had you cache one sequence and trace paging and prefixes by hand. Here you turn those hand traces into a running engine around your own decoder: several requests decode together, their keys and values live in fixed-size blocks, a scheduler admits and retires requests between steps, and a later request reuses a cached prefix. [Inference 03](engine-hands-on.md) then runs a production engine and maps your components onto its source.

## One invariant

Every component below is an optimization, so each one has the same acceptance check:

> For every request, the generated token ids equal those of your single-request, uncached greedy decode of the same prompt.

That must hold for any batch composition, arrival order, block size and cache state. Write the single-request reference first and keep it unchanged for the whole project. Compare logits as well as tokens, at a stated tolerance: batched and unbatched arithmetic can differ in the last bits, and a near-tie in the logits can then flip an argmax. If that happens, record the two logits and decide whether it is rounding or a bug before changing any tolerance.

## Build sequence and checks

| Component | Small observable implementation goal | Evidence to inspect | Estimated hours |
|---|---|---|---:|
| Batched decode loop | Hold several requests with different prompt lengths; one `step()` advances every running request by one token, each with its own cache and position counter; a finished request leaves the batch | Token ids equal the single-request reference for every request; logits agree at a stated tolerance; changing a padded slot changes no output; each request's position counter equals the number of tokens it has been fed | 2 |
| Paged KV store | Replace per-request contiguous caches with one preallocated pool of fixed-size blocks, a free list and a block table per request | Identical tokens for at least three block sizes, including a block size of one; allocated blocks equal the sum of `ceil(length / block_size)` over running requests; every block is back on the free list when all requests finish; at most `block_size − 1` empty slots per request | 2 |
| Scheduler | Waiting and running queues with arrival times in steps; admit a waiting request when enough blocks are free; run the same workload under static batching and continuous batching | Per-request tokens identical under both policies; step counts match a timeline you drew by hand first; time to first token and completion time per request, in steps; what happens when the pool is exhausted, stated and tested | 2 |
| Prefix reuse | Keep finished requests' prompt blocks and let a later request reuse its longest cached prefix, with reference counts; choose a block-hash chain or a radix tree | Identical tokens with reuse on and off; reused and newly prefilled token counts equal your [Lab C](README.md#lab-c--paging-and-prefixes-by-hand) hand trace for the same four requests; changing one middle token reuses only the positions before it; no shared block is ever written | 2 |
| Setup, review and repair | Review current code, pin the runtime, repair a consequential failure and perform a fresh variation | Correctness, understanding, transfer and limits under the course rubric | 1 |

Nine hours make up P19. At three hours/week the slice takes about three weeks; the learner picks the pace and dates at activation. If the budget is insufficient, stop after the scheduler and move prefix reuse into its own slice.

## Mechanisms to learn through the builds

Start from the [study note](../../notes/inference-serving.md): §1 and §3 for prefill, decode and cache shapes, §4 for blocks and block tables, §5 for prefix reuse, §6 for scheduling and §9 for how these pieces fit together in an engine.

For the batched loop, the new problem is that sequences have different lengths. Decide where padding goes and which mask keeps a real token from attending to it, then prove the mask works by perturbing the padded values. Positions are per request, not per batch row: a request that joins at step 40 still starts at position 0.

For the paged store, a request's logical block `j` holds positions `j·b` to `j·b + b − 1`, and its block table maps `j` to any physical block. Your attention code needs contiguous keys and values, so each step you gather the request's blocks into one tensor before calling it. That gather copies memory. A production engine avoids the copy with an attention kernel that reads through the block table, which is what PagedAttention's kernel is for. Your engine therefore demonstrates the bookkeeping and its correctness. It does not demonstrate the speed, and it will probably run slower than your contiguous cache. Say so in your notes.

For the scheduler, write the workload as data before you run it: for each request an arrival step, a prompt and a number of tokens to generate. Draw the static and continuous timelines by hand, then let the engine reproduce them. Count time in steps. A wall-clock timing of a tiny model on CPU mostly measures Python overhead, so report it only with that label and never as a prediction about GPU serving. Chunked prefill is an optional extension: split a long prompt across steps and check the invariant again.

For prefix reuse, a cached key or value at a position is valid for a new request only if every token up to and including that position is the same, at the same positions. The two designs differ in how they find the match. A block-hash chain identifies each full block by its own tokens together with the identity of the block before it, so lookup is one hash per block and only full blocks are shared. A radix tree stores token runs on edges and walks from the root to the longest match, so it can share a partial run. Pick one and state what the other would have done differently on your four requests. Give every block a reference count. A block with a count above one is read-only: decide what happens when a request must write into a shared, partly filled block, and test that case directly. Eviction when the pool fills is optional; if you add it, a block in use by a running request must never be evicted.

## Reference implementations

Read these only after your own component passes its checks; they are complete implementations of what this project asks you to write. Version pins are selected at activation.

- [PagedAttention paper, v1](https://arxiv.org/abs/2309.06180v1), §§4.1–4.4, and the [SGLang paper, v2](https://arxiv.org/html/2312.07104v2), §3 — the mechanisms, as in Inference 01.
- A small from-scratch engine is listed in the [reading list](../../references/inference-and-interpretability.md#7-serving-engines--p19p20-outside-the-inference-01-budget) for comparison after the build.

## Assessment and activation

Use [the assessment rubric](../../course/ASSESSMENT.md). Inspect the invariant check and one accounting check per component; ask the learner to trace one request from arrival to its last token, naming the blocks it held and when each was freed; select an unfamiliar modification at review (for example a different block size with a workload that exhausts the pool, or a request that shares a prefix with one that is still running). Substantially coached work needs a fresh independent variation. These artifacts can supply L2 cache evidence and L8 memory-accounting evidence where the criteria match, counted once; serving evidence can also count toward a related serving or agent-systems course.

Entry evidence: a working decoder with cached decoding that matches its uncached reference (P04 and Inference 01 Labs A–B), and the Lab C hand traces. Everything runs on CPU with tiny tensors and no downloads.

Before activation, inspect the learner's tracker and prerequisite code, choose dates, record the nine-hour allocation and pin Python and PyTorch. Keep one project active at a time.
