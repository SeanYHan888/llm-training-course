# Inference 03 — Run a production engine and map it to yours

Selected December 4, 2026 as an elective inference project (P20). It is outside the core forecast. This is a future workshop brief, not an active assignment or completed learner artifact. It absorbs the deferred Lab D and the optional engine experiment of [Inference 01](README.md); do that work here and count it once. The learner writes the assessed map, predictions and measurements.

## Question

Where do the parts of your own engine live inside a production one, and can you predict from its documented design what a controlled experiment on it will show?

[Inference 02](serving-engine.md) gave you a scheduler, a paged KV store and prefix reuse that you wrote yourself. A production engine has the same parts, plus the kernels, processes and safeguards that make them fast and safe. This project reads one engine's source with your own code as the key, then runs that engine and tests two predictions.

## Build sequence and checks

| Component | Small observable goal | Evidence to inspect | Estimated hours |
|---|---|---|---:|
| Source map | At one pinned release, find where the engine schedules a step, allocates and frees KV blocks, and identifies a reusable prefix. Set each beside your P19 component | A table: your component, the engine's file and class or function at the pinned tag, one thing it does that yours does not, one design difference; one place where the documentation and the source disagree, or a statement that you found none | 2 |
| Install and first request | Start the engine in a pinned, isolated environment with one small model and send one request with fixed sampling settings | Engine version, model and tokenizer revision, device and dtype recorded; the same request twice returns the same tokens; the token count of your prompt from the tokenizer | 1.5 |
| Prefix-cache experiment | Predict, from the engine's documented block or tree design, how many prompt tokens a second request will reuse. Then run shared-prefix and unique-prefix requests with the cache cold and warm | Your written prediction, made before the run; the engine's own cache counters before and after; time to first token per condition with sample size; how you controlled or failed to control cache state | 2 |
| Concurrency experiment | Run the same workload at concurrency 1 and 4 | Running and waiting request counts, time to first token, and output tokens per wall second, per condition; a comparison with your P19 step timeline that says what the timeline could and could not predict | 1 |
| Setup, review and repair | Pin the runtime, repair a consequential failure and perform a fresh variation | Correctness, understanding, transfer and limits under the course rubric | 1.5 |

Eight hours make up P20. At three hours/week the slice takes about three weeks; the learner picks the pace and dates at activation. The source map needs no installation and can be done first. If no supported hardware is available, the source map is the deliverable and the three measured components stay pending.

## Choosing an engine and a machine

Pick one engine. A second engine is an optional extension under the limits below, not part of the eight hours.

These facts were read from each project's documentation on December 4, 2026, when vLLM's latest release was v0.34.0 and SGLang's was v1.0.0. Both move quickly; recheck them at activation and record the release you pin.

| Route | What the documentation states | Consequence |
|---|---|---|
| vLLM on Linux with an NVIDIA GPU | The [quickstart](https://docs.vllm.ai/en/stable/getting_started/quickstart/) lists Linux and Python 3.11–3.14, installs with `uv pip install vllm --torch-backend=auto` and starts a server with `vllm serve <model>` | The main supported path. Needs a GPU allocation |
| vLLM on Linux, CPU only | The [CPU installation page](https://docs.vllm.ai/en/stable/getting_started/installation/cpu/) lists pre-built wheels for x86 and Arm Linux | Runs the scheduler and cache logic without a GPU. Timings say nothing about GPU serving |
| vLLM on Apple silicon | The same page calls macOS support experimental, built from source, CPU device only. A separate community plugin, [vLLM-Metal](https://github.com/vllm-project/vllm-metal), uses the GPU through MLX | Possible on a laptop; expect setup cost, and note which backend actually ran |
| SGLang on Linux with an NVIDIA GPU | The [install page](https://docs.sglang.io/docs/get-started/install.md) covers Linux with an NVIDIA GPU and a CUDA 13 driver, Python 3.11 or higher, and starts a server with `sglang serve <model>` | The main supported path. Needs a GPU allocation with a matching driver |
| SGLang on Apple silicon | An [Apple Metal page](https://docs.sglang.io/docs/hardware-platforms/apple_metal.md) describes a source install that runs through MLX on macOS 14 or newer | Possible on a laptop; the page is not linked from the hardware overview, so treat it as less travelled |

SGLang's CPU page targets Intel Xeon servers with AMX, so it is not a laptop route.

[DeepInfer](https://github.com/deepseek-ai/DeepInfer/tree/68f0edbe7f273b2465303b014a5b763b0d3643df), DeepSeek's production engine, is a third candidate for the **source map only**. Its README lists data-center accelerators as the supported hardware and one supported model, so the measured components cannot use it. It suits the map well if your P19 engine followed the block-table design, because its README says it started from vLLM and its engine core is small enough to read. See the [reading list](../../references/inference-and-interpretability.md#7-serving-engines--p19p20-outside-the-inference-01-budget).

A GPU run needs an authorized compute account, allocation and spending limits and a bounded run plan under the [compute plan](../../operations/COMPUTE.md). This brief authorizes no allocation, job or download. Installing an engine and downloading a model are the learner's decisions; check disk, memory and the model's license first, and choose the smallest model the engine's quickstart supports.

## Mechanisms to learn through the builds

Start from the [study note](../../notes/inference-serving.md): §9 names the parts of an engine and where vLLM and SGLang document them, §5 covers prefix reuse and §7 the measurement rules.

**For the source map,** begin from the documentation's own names and follow them into the code at your pinned tag. For vLLM, the [architecture overview](https://docs.vllm.ai/en/stable/design/arch_overview.html) describes the process layout and the scheduler, and the [prefix-caching design page](https://docs.vllm.ai/en/stable/design/prefix_caching/) describes the block pool, the free-block queue and the block hash. For SGLang, the docs have no single architecture page; start from the [radix cache eviction page](https://docs.sglang.io/docs/advanced_features/radix_eviction_policy.md) and the [paper](https://arxiv.org/html/2312.07104v2), §3. Documentation describes the current release, so match it to your tag and record any mismatch.

**For the prefix-cache prediction,** use the design you chose in P19 as the model. If the engine caches only full blocks, a shared prefix that ends partway through a block is reused only up to the last full block. Find the block size in your pinned release's configuration, tokenize your prompts, and write down the number of reusable tokens before sending anything. Then read the engine's counters. vLLM's [metrics page](https://docs.vllm.ai/en/stable/usage/metrics/) lists prefix-cache query and hit counters and latency histograms served at `/metrics`. If your prediction is wrong, find out why before rerunning: a chat template that adds tokens before your prefix is a common cause.

**For both experiments,** keep the limits of Inference 01's optional experiment: inputs of at most 512 tokens, outputs of at most 32, at most 16 requests per condition, three repeats, and 30 minutes of measured runs in total. Fix the model revision, dtype, token ids or chat template, sampling settings and length limits. Separate model load and compilation from a cold prefix cache; they are different kinds of "cold". A streamed chunk is not necessarily one token. Report medians with the sample size, and label every number as measured on your hardware.

**Comparing with your engine.** Your P19 timeline counts steps and assumes every step costs the same. The real engine's steps vary with batch size and prefill load. Say which of your timeline's predictions held in direction (for example, a later arrival no longer waits for the longest request) and which it cannot make at all.

## Optional extension — a second engine

Run SGLang and vLLM sequentially in isolated, pinned environments on a host both support, with one model and tokenizer revision supported by both, under the same limits. Neither engine is presumed faster, and a small sample on one workload does not rank them. This needs its own time decision.

## Assessment and activation

Use [the assessment rubric](../../course/ASSESSMENT.md). Inspect the source map against the pinned tag, the written prediction against the counters, and the experiment's controls. For transfer, change one condition at review (a prefix one token longer than a block boundary, or a different chat template) and ask for the prediction first. These artifacts can supply L4 evidence for controlled measurement and L8 evidence for resource reasoning where criteria match, counted once; serving evidence can also count toward a related serving or agent-systems course.

Entry evidence: P19's scheduler and paged store. Without them the source map has nothing of the learner's own to map from.

Before activation, inspect the learner's tracker, choose the engine, the machine and dates, record the eight-hour allocation, and pin the engine release, Python, the model and tokenizer revision and the device. Read the learner's compute notes before proposing a GPU run.
