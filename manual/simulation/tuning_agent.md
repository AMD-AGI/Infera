# Tuning agent — `inferasim-tune`

```{admonition} One-pager
:class: tip
**What:** an automated search that proposes serving recipes, scores them through
the projector, and returns the best one *subject to your latency budget*.
**Why:** the serving space is too large and too awkward to grid, and the
interesting answer is almost always constrained rather than maximal.
**Cost:** no GPU by default. It optimises against the projector, so it inherits
the projector's [boundaries](boundaries.md).
```

The [sweep API](sweeps.md) grids a space you enumerate. The tuning agent
navigates a space you describe, over **36 serving levers**, against **any of 24
projected metrics**, under latency constraints it will not violate.

## Run it

```bash
inferasim-tune --inference \
  --workload <workload.yaml> \
  --target-cluster infera/projection/examples/tuning/target_cluster_mi355x_inference.yaml \
  --out-dir runs/tune-1
```

```{admonition} --inference is not optional
:class: warning
The agent tunes **training** configurations by default. Serving is a different
search surface, selected either by the `--inference` flag or by
`optimization.mode: inference` in the target-cluster YAML. The packaged
`target_cluster_mi355x_inference.yaml` sets that key, so `--inference` is
redundant with it — but pass a training-mode cluster file without the flag and
you will get a training search that never mentions TTFT.
```

## Two stages

**1. Deterministic seed sweep.** A systematic warm start over the serving space,
ordered by expected impact: TP (latency) → batching and concurrency
(throughput) → KV quantization (capacity) → weight quantization → combined →
chunked prefill → speculative decoding → EP (for MoE). This stage is
reproducible and needs no LLM. `--seed-budget` caps it (default `12`).

**2. LLM-driven search.** Continues from the warm-started incumbent, proposing
recipes, reading back the result of each, and keeping notes across rounds. It
sees the legal axes, the architecture, the cluster, the objective and its
direction, the active latency budgets, and the trial history.

`--seed-only` (alias `--no-agent`) runs stage 1 alone, which is the right way to
get a reproducible baseline. `--agent-only` skips the seeds and runs the LLM
against an existing history.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--workload` | *required* | the workload YAML |
| `--target-cluster` | *required* | the cluster and optimization YAML |
| `--inference` | off | tune serving rather than training; overrides `optimization.mode` |
| `--out-dir` | `./tuning_runs/<target_cluster.name>` | where trials, summary and scratchpad are written |
| `--mode {dry,memory-real,full}` | `full` | evaluator depth — see [Evaluation modes](#evaluation-modes) |
| `--profiling-mode {simulate,benchmark}` | `simulate` | how `full` mode scores a candidate |
| `--dry-run` | off | shorthand for `--mode dry` |
| `--seed-only` / `--no-agent` | off | deterministic stage only, no LLM |
| `--agent-only` | off | skip seeds, search from existing history |
| `--resume` | off | reuse an existing trials file in `--out-dir`. On the serving path this is a no-op: an existing `inference_trials.jsonl` is always loaded and deduplicated, so a re-run continues rather than repeating. |
| `--seed-budget` | `12` | seed candidates before the LLM takes over |
| `--op-bringup {auto,report,off}` | `report` | what to do with an op the projection does not model — see [New ops](#new-ops-op-bring-up). `auto` writes and runs code. |
| `--op-coder {auto,dspy,command,none}` | `auto` | who writes a missing op model: an LLM (the agent's, or `--op-llm-model`), an external coding agent, or nobody |
| `--op-coder-cmd` | — | coding-agent shell template; `{prompt_file}`, `{target_file}` and `{op_models_dir}` are filled in |
| `--op-llm-model` | `$INFERASIM_OP_LLM_MODEL` / `$LLM_MODEL` | LiteLLM model string for `--op-coder dspy` when no LLM is configured already |
| `--op-paper` | — | paper text for the new op (file, URL or inline); repeatable |
| `--hf-config` | — | the model's HF `config.json` (path, URL or repo id); defaults to the `tokenizer_model` repo |
| `--op-out-dir` | `--out-dir` | where the context packs, reports and registered op models (`op_models/`) go |
| `--op-register-in-tree` | off | register op models into `op_models/generated/` and `tests/` of the checkout instead |

## New ops (op bring-up)

New models ship ops the projector's built-in profilers do not know — a new
mixer, a new gate, a new cache layout. Without a model such an op is priced as
whatever built-in block it resembles: LFM2's 18 gated short-convolution layers,
for example, were priced as attention and charged a KV cache they do not keep.

Every projection checks its config against what it can price and prints each
op it cannot as

```text
[InferaSim:OpCoverage] GAP lfm_conv [attention]: lfm_layer_types selects 'conv', which no built-in profiler or op model prices
INFERASIM_OP_GAP {"op_id": "lfm_conv", "slot": "attention", "keys": {...}, ...}
```

Adding a model for such an op is the job of the **projection agent**
(`infera.projection.agents.projection_agent`). The tuning agent does not do it
itself: it calls the projection agent before the seed sweep (for the gaps the
workload YAML shows) and again whenever a trial reports a new one. Run on its
own, `inference --op-bringup` does the same before projecting (see
[below](#without-the-tuning-agent)). For each gap:

1. **Context.** A pack with the gap, the model YAML chain, the HF config, any
   `--op-paper`, the op-model API, the existing op models and the built-in
   profiler code closest to the gap — `<out-dir>/op_bringup/<op_id>/context.md`.
2. **Create.** The coder writes one `OpModel` module from it. A new softmax
   attention is priced on the FAv3 tile-level simulator; any other fused kernel
   as a per-workgroup tile program on one CU over the waves; projections on the
   GEMM backend; everything memory-bound as HBM bytes.
3. **Validate.** `python -m infera.projection.core.projection.op_models.validate`
   prices the module on prefill and decode steps of the workload, at 2× batch,
   2× prompt and 2× context, and rejects it if it beats the roofline, disagrees
   with the closed-form FLOPs from the paper by more than 25 %, gets cheaper
   with more work, or leaves a gap key unaccounted for. Failures go back to the
   coder, up to three attempts.
4. **Register.** A passing module and its regression test go to
   `<op-out-dir>/op_models/`, which is put on `INFERASIM_OP_MODEL_DIRS` so this
   run and its trials discover it, and the trial is scored again (tag
   `<tag>_ops`). A coder may instead judge the op negligible and acknowledge
   its keys, with the estimate, in `<op-out-dir>/op_models/acknowledged.yaml`.
   An existing module or test is never replaced: the coder is asked for
   another op name.

**Op bring-up writes code and runs it.** The validator imports every attempt,
and every projection that discovers a registered module imports it. The
source tree is left alone: only `--op-register-in-tree` registers into
`infera/projection/core/projection/op_models/generated/` and `tests/`. The
tuning agent therefore defaults to `--op-bringup report` (context packs only);
pass `--op-bringup auto` to have it write models. To reuse them in later runs,
pass the same `--op-out-dir` or put `<op-out-dir>/op_models` on
`INFERASIM_OP_MODEL_DIRS`; review a model before registering it in the tree.

An op model reports its serving-cache footprint too: `kv_bytes_per_token`
replaces the built-in KV entry on its layers and `state_bytes_per_seq` adds
fixed per-sequence state, so KV capacity and admissible concurrency move with
it. For LFM2-8B-A1B the KV per sequence falls to a quarter (only the 6 attention
layers keep one) and the decode step at 1240 concurrent sequences from 36.3 ms
to 15.1 ms.

Without a coder (no LLM key, `--op-coder none`) `auto` behaves as `report`: the
context pack is written and the gap is noted in the scratchpad, ready for a
person or an IDE agent. `get_op_coverage()` shows the LLM planner what was
brought up, since trials scored before an op was registered are not comparable
with later ones.

### Without the tuning agent

The projection takes the same `--op-*` flags, off by default (the
standalone projection agent defaults to `auto`, registering into
`output/op_bringup/op_models/`). With
`--op-bringup auto` the projection agent brings the workload's missing ops up
first, then the projection runs and prices them with the new models:

```bash
python -m infera.projection inference \
  --config infera/projection/examples/workloads/lfm2_8B_A1B-BF16-serving.yaml \
  --profiling-mode simulate --op-bringup auto \
  --op-coder-cmd 'cursor-agent -p "$(cat {prompt_file})" --output-format text'
```

To bring the ops up without projecting:

```bash
python -m infera.projection.agents.projection_agent \
  --workload infera/projection/examples/workloads/lfm2_8B_A1B-BF16-serving.yaml \
  --op-llm-model anthropic/claude-opus-4-5   # or --op-coder-cmd ..., or --op-bringup report
```

`INFERASIM_OP_MODELS=0` turns every op model off (the projected numbers are
then those of the built-in stand-ins), `INFERASIM_OP_MODEL_DIRS` adds directories
of op models, and `INFERASIM_OP_COVERAGE=0` silences the coverage report.

## Objectives

Set `optimization.objective` in the target-cluster YAML. The default is
`decode_throughput_tps_per_gpu`. Friendly aliases are accepted —
`max_throughput`, `min_ttft`, `min_latency`, `min_itl`, `tpot`,
`max_concurrency`, `tput_per_gpu` and others resolve to the canonical names
below.

This list is the direct answer to "what can it predict?" — anything here can be
the thing being optimised, and everything here is reported for every trial.

**Throughput**

| Objective | Meaning |
|---|---|
| `total_throughput_tps_per_gpu` | total tokens/s/GPU, prompt plus generation — the headline ranking |
| `total_throughput_tps` | the same, fleet total |
| `decode_throughput_tps_per_gpu` | generation tokens/s/GPU (**the default**) |
| `decode_throughput_tps` | generation tokens/s, fleet |
| `prefill_throughput_tps_per_gpu` | prompt tokens/s/GPU |
| `prefill_throughput_tps` | prompt tokens/s, fleet |

Total and decode-only throughput are **different orderings**. At a 144:1
prompt-to-generation ratio the prompt decides the winner, so a prefill-heavy
agentic fleet should not be ranked on decode throughput.

**Latency and interactivity**

| Objective | Meaning |
|---|---|
| `ttft_ms` | mean time to first token *(minimize)* |
| `itl_ms` | mean inter-token latency / TPOT *(minimize)* |
| `request_latency_ms` | mean end-to-end request latency *(minimize)* |
| `interactivity_tok_s_per_user` | per-user generation rate |
| `per_request_decode_tps` | per-request generation throughput |
| `decode_step_ms_pure` | uncontended decode step time *(minimize)* |

**Capacity and memory**

| Objective | Meaning |
|---|---|
| `max_concurrent_sequences` | sequences the KV pool holds |
| `max_sustainable_concurrency` | concurrency the pool sustains |
| `memory_per_gpu_gb` | HBM footprint *(minimize)* |
| `kv_cache_gb` | KV footprint *(minimize)* |
| `weights_gb` | resident weight footprint *(minimize)* |
| `activation_gb` | activation working set *(minimize)* |

**Interference and communication**

| Objective | Meaning |
|---|---|
| `mixed_step_fraction_pct` | prefill interference in decode *(minimize)* |
| `tpot_pollution_pct` | TPOT inflation from that interference *(minimize)* |
| `decode_step_ms_mixed` | step time when a prefill chunk lands *(minimize)* |
| `prefill_comm_ms` / `decode_comm_ms` | collective time per phase *(minimize)* |
| `replica_gpus` | GPUs a replica costs *(minimize)* |

**Power and energy** (GPU board power; asking for one turns the power projection on)

| Objective | Meaning |
|---|---|
| `avg_power_w` | average power per GPU (alias `min_power`) *(minimize)* |
| `joules_per_output_token` | GPU energy per generated token (alias `min_energy_per_token`) *(minimize)* |
| `joules_per_total_token` | GPU energy per prompt-plus-generated token *(minimize)* |
| `tokens_per_joule_per_gpu` | tokens per GPU joule (alias `max_tokens_per_joule`) |
| `output_tokens_per_joule` | generated tokens per GPU joule, i.e. perf/W (alias `perf_per_watt`) |
| `tokens_per_dollar` | generated tokens per $ of GPU-hour cost (alias `perf_per_dollar`; needs `cost:`) |
| `perf_per_watt_per_dollar` | perf/W per $/GPU-hour (needs `cost:`) |

Metrics marked *(minimize)* are negated internally, so scoring is always
"higher is better" regardless of direction.

```{admonition} Deliberately unsupported
:class: note
`mfu`, `tflops_per_s_per_gpu` and `iteration_ms` are rejected rather than
accepted and scored as absent. They are training-mode figures the serving
projection never emits, and an objective that silently scores `None` reads as a
failed search rather than as a missing metric.
```

## Power cap — the customer's power bar

Set the per-GPU board power limit on the target cluster, and every trial is
projected under it:

```yaml
target_cluster:
  gpu_arch: mi355x
  power_cap_w: 1000
  power_cap_mode: instantaneous   # or average
  # power_config: power.yaml      # profile, infrastructure, facility budget
optimization:
  objective: max_total_throughput
  power_policy: throttle          # or reject
```

With a cap set, the trial's TTFT, ITL and throughput are the **power-capped**
ones, so the SLOs and the objective judge what the deployment delivers inside
the power bar. The uncapped values are kept as `uncapped_ttft_ms`,
`uncapped_itl_ms` and `uncapped_decode_throughput_tps_per_gpu`. A config whose
power cannot fit the cap even at the lowest clock is rejected. With
`power_policy: reject`, a config the cap would throttle at all is rejected too.
Because prefill is compute-bound and decode memory-bound, a tight cap mostly
costs TTFT, so a TTFT SLO is usually the first constraint a cap tightens. See
`infera/projection/examples/tuning/target_cluster_mi355x_inference_power.yaml`.

### Perf/W and perf/W/$ — the cap as a knob

List the caps the tuner may choose between, and price the GPU-hour:

```yaml
target_cluster:
  gpu_arch: mi355x
  power_config: my_fitted_profile.yaml
  power_cap_candidates_w: [800, 1000, 1200, 1400]   # never above power_cap_w
  weight_dtypes: [bf16, fp8]      # optional: the precisions you can serve
cost:                             # your prices; none are built in
  gpu_hour_usd: 2.0               # or gpu_capex_usd + amortization_years (+ utilization, capex_overhead)
  electricity_usd_per_kwh: 0.10
  pue: 1.3
optimization:
  mode: inference
  objective: perf_per_watt_per_dollar   # perf | perf_per_watt | perf_per_dollar
```

Each trial runs one serving projection and solves power at every candidate cap
(`--power-cap-sweep-w`), along with the capped TTFT and inter-token latency at
that cap. For each efficiency objective, the trial keeps the best cap whose capped
latency still meets the SLO and records it in `power_cap_choice_w`. Throughput
stays at the trial's own cap. The final report adds a **BEST PER OBJECTIVE**
table, also written to `inference_summary.json` as `best_by_objective`.
Memory-bound decode loses little throughput under a lower cap, so perf/W
usually picks a lower cap than throughput does, as far as the TTFT budget allows.

## Latency SLOs — the constraint that makes it useful

Set budgets in milliseconds under `optimization.slo`. A trial that misses any of
them is rejected exactly like an over-memory one.

```yaml
optimization:
  objective: max_throughput
  slo:
    ttft_ms: 500
    tpot_ms: 25
    request_latency_ms: null   # null leaves it unconstrained
```

| SLO key | Constrains |
|---|---|
| `ttft_ms` | time to first token |
| `tpot_ms` / `itl_ms` | per-token latency |
| `request_latency_ms` | end-to-end request latency |

This is the difference between a search that is useful and one that is not.
**Without an SLO, `max_throughput` always walks to the largest batch that fits**,
and the interactive configuration never appears in the results at all. With one,
the search becomes the constrained problem serving actually poses: maximise
throughput *subject to* a latency promise.

The rejection reason names the budget and the overshoot rather than just failing
the trial — `TTFT 812.4 ms > 500.0 ms` — because that string is what the LLM
planner reads back. It is the signal telling it to trade concurrency away rather
than to try another dtype.

## What it is allowed to vary

A proposal may set any subset of these; unspecified fields inherit the
profile-anchored baseline.

| Group | Levers |
|---|---|
| Parallel shape | `tp`, `pp`, `ep`, `attention_dp` (`cp` exists but its legal set is fixed at `[1]` — context parallelism is not searched for serving) |
| Load | `batch_size`, `max_concurrency`, `input_len`, `output_len`, `request_rate`, `arrival_model` |
| Precision | `weight_dtype`, `kv_cache_dtype`, `moe_expert_dtype` |
| Scheduler and graphs | `chunked_prefill_size`, `max_num_batched_tokens`, `cudagraph_mode`, `kv_block_size`, `kv_cache_memory_fraction` |
| Speculation | `speculative_num_tokens`, `speculative_acceptance_rate`, `speculative_draft_cost_factor` |
| Collectives | `tp_allreduce_algo`, `ep_a2a_algo`, `use_turbo_deepep`, `quick_reduce`, `fuse_rmsnorm_allreduce`, `fused_kernels` |
| MoE | `ep_load_balance`, `redundant_experts` |
| Attention | `attention_backend`, `sparse_attention_topk` |
| Disaggregation | `disaggregate`, `prefill_tp`, `decode_tp`, `decode_replicas`, `transfer_backend` |

Legality is derived from the architecture and the cluster before any trial runs,
so the search is told which TP/PP/EP/batch/dtype values are admissible instead
of discovering it by failing.

`prefix_cache_hit_rate` is deliberately **not** a lever. It is a property of the
traffic, not a knob to tune — an agentic trace resends a long transcript and
reprefills almost none of it, so leaving it at `0` tunes for a workload nobody
runs. Set it under `optimization.inference` instead.

## Configuration

```yaml
target_cluster:
  name: "mi355x-inference"
  num_nodes: 1
  gpus_per_node: 8
  gpu_arch: mi355x
  hardware_config: examples/hardware_configs/mi355x.yaml

available_for_benchmark:
  has_gpu: false
  benchmark_gpus: 0

optimization:
  mode: inference
  objective: max_throughput
  memory_safety_margin: 0.10
  hbm_capacity_gb: 288.0
  inference:
    input_len: 4096
    output_len: 256
    max_concurrency: null       # defaults to the trial batch size
    prefix_cache_hit_rate: 0.0
  slo:
    ttft_ms: 500
    tpot_ms: 25
  budget:
    max_proposals: 16
    max_perf_calls: 16
    max_benchmark_calls: 0
    max_rounds: 1
    max_rlm_iterations: 8

agent:
  llm:
    provider: litellm
    timeout: 300
    max_tokens: 8000
```

The `budget` block is the cost control: `max_perf_calls` caps projector
evaluations and `max_benchmark_calls` caps GPU measurements (default `0`, i.e.
none). `max_rounds` and `max_rlm_iterations` bound the LLM loop.

Two notes on that file. `agent.llm.provider` appears in the packaged examples
but is not read — the provider comes from the `model` string. And
`optimization.hbm_capacity_gb` is where the memory ceiling comes from, combined
with `memory_safety_margin`: a trial projecting above
`hbm_capacity_gb × (1 - margin)` is rejected the same way an SLO miss is.

Packaged examples live in `infera/projection/examples/tuning/` — note that only
inference target-cluster examples ship, so a training run needs its own.

## Evaluation modes

On the serving path only `--mode dry` is special-cased: it synthesises metrics
so the loop can be exercised without the projector at all. `memory-real` and
`full` both run a real `inferasim inference` projection.

```{admonition} --profiling-mode does not reach the serving path
:class: warning
`--profiling-mode` is read only by the training branch. On the inference branch
the switch is **`available_for_benchmark.has_gpu`** in the target-cluster YAML:
set it to `true` and the agent measures, leave it `false` and every trial is
scored on the cost model. This is why the packaged inference example ships
`has_gpu: false` — passing `--profiling-mode benchmark` alongside it changes
nothing.
```

When measurement is enabled, the agent prefers a cached anchor over spawning a
run, controlled by environment rather than flags:

| Variable | Effect |
|---|---|
| `INFERASIM_INFER_BENCH_CACHE` | directory of cached anchors, looked up as `<model>_tp{tp}_pp{pp}_ep{ep}.json` |
| `INFERASIM_INFER_BENCH_ARTIFACT` | force one artifact for every trial |
| `INFERASIM_INFER_BENCH_CACHE_ONLY` | reject a trial rather than measuring when the cache misses |

`INFERASIM_INFER_BENCH_CACHE_ONLY` is the one to set if you want measured
fidelity without ever letting a search start a GPU run. When no cached artifact
matches, the agent falls back to the nearest anchor below the target
parallelism.

On the training path, `--mode memory-real` runs a real memory projection but
ranks on a **deliberately coarse throughput heuristic** rather than a
projection. The LLM is told as much; do not read it as a performance number.

## What it writes

In `--out-dir` (default `./tuning_runs/<target_cluster.name>`):

| File | Contents |
|---|---|
| `inference_trials.jsonl` | one record per trial: index, timestamp, config, result, source, legality and the reason it was rejected |
| `inference_summary.json` | the mode, the objective, and the best config with its result |
| `inference_scratchpad.txt` | the agent's durable notes — plans, hypotheses and observations that survive across rounds |
| `trials/inf_trial_<tag>.yaml` | the workload overlay each trial was actually projected from |

`inference_trials.jsonl` is the artifact worth keeping. Every trial is in it,
including the rejected ones with the budget they missed, which makes the search
auditable rather than a single recommended number. Trials are deduplicated by
config signature, so re-running does not re-score work you already have.

The serving path writes no plot; `trials.png` is produced by the training path
only.

## Requirements and limits

- The LLM stage needs `dspy` and `python-dotenv` — install with
  `pip install ".[projection-tuning]"`. Without them the agent **skips stage 2**
  with a warning and you get the deterministic seed sweep, which is exactly what
  `--seed-only` does. Stage 1 results are still written and still usable.
- The model is any LiteLLM provider string under `agent.llm.model`, defaulting
  to `openai/gpt-4o`. The key is taken from `agent.llm.api_key` or, failing
  that, `OPENAI_API_KEY` → `ANTHROPIC_API_KEY` → `LLM_API_KEY`. `LLM_MODEL` and
  `OPENAI_API_BASE` also work. With no key you get stage 1 only.
- The LLM search stage drives DSPy's interpreter, which wants `deno` on `PATH`
  (`~/.deno/bin` is also checked). This does not affect `--seed-only`.
- `max_perf_calls` and `max_benchmark_calls` are enforced. `max_proposals` is
  passed to the planner as guidance but is **not** a hard gate, so treat
  `max_perf_calls` as the real cost ceiling.
- The agent scores through the projector, so it can only distinguish what the
  projector distinguishes. Flags that do not enter the serving spec project to
  the same number, and a search over them would produce confident noise. See
  [Boundaries and verification](boundaries.md).
- `optimization.axes` is parsed but only governs the training search; it does
  not restrict the serving levers.

## Next steps

- Enumerate a space yourself instead: [Sweeps and tuning](sweeps.md).
- Ground the scorer in hardware first: [Anchors and calibration](anchors.md).
- Every lever the projector understands: [Modeled features](modeled_features.md).
