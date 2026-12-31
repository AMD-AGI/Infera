# InferaSim reference

Tested with amd-infera 0.3.4 and this repository at eff9271, on a ROCm 7.0.2 host, CPU only, unless marked "from the docs".

## Contents
- Install
- GPU targets and model presets
- Commands
- Objectives, latency budgets and tunable settings
- Anchors
- Environment variables
- Known issues
- Published accuracy

## Install

```bash
uv venv --python 3.12 .venv && . .venv/bin/activate    # the Origami bindings need Python 3.12+
uv pip install "amd-infera[projection]==0.3.4"          # inferasim, inferasim-tune and shipped examples
uv pip install -e ".[projection]"                       # or from a clone of this repository
```

Projection needs Origami, InferaSim's only GEMM cost backend; without it every projection fails with "Origami GEMM simulation backend is not available".
Its Python bindings are `rocm-origami`, at `bindings/python/rocm-origami` in `ROCm/rocm-libraries`.
The path in that error message and in the launch blog (`shared/origami/python`) no longer exists.

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/ROCm/rocm-libraries.git
cd rocm-libraries && git sparse-checkout set shared/origami bindings/python/rocm-origami && cd ..

# Only when /opt/rocm/lib has no liborigami.so (ROCm 7.0.2 does not ship it):
cmake -S rocm-libraries/shared/origami -B build-origami -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=$PWD/origami-prefix -DCMAKE_PREFIX_PATH=/opt/rocm -DORIGAMI_BUILD_TESTING=OFF
cmake --build build-origami -j 16 && cmake --install build-origami

CMAKE_PREFIX_PATH="$PWD/origami-prefix:/opt/rocm" uv pip install ./rocm-libraries/bindings/python/rocm-origami
export LD_LIBRARY_PATH=$PWD/origami-prefix/lib:$LD_LIBRARY_PATH   # in every shell that runs inferasim
```

The sparse checkout is about 23 MB; the native library builds in about a minute.
Then run `bash scripts/check_env.sh --smoke`.

The examples ship inside the package:

```bash
EX=$(python -c "import infera, os; print(os.path.dirname(infera.__file__))")/projection/examples
ls $EX/workloads $EX/tuning
```

## GPU targets and model presets

| `--gpu-arch` | `--hbm-capacity-gb` | Status |
|---|---|---|
| `mi355x` | 288 | Covered by the published validation |
| `mi325x` | 256 | Accepted; not in the published validation |
| `mi300x` | 192 | Accepted; not in the published validation; no native FP4 matrix support |

Pass `--hbm-capacity-gb` whenever the projecting machine is not the target GPU; without it every projection stops with an error.

`INFERASIM_MODEL=<preset>` selects the architecture for the shipped workload files.
Presets live in `<package>/projection/configs/models/megatron/`.
Examples: `deepseek_v3`, `deepseek_v4_pro`, `deepseek_v4_flash`, `glm5`, `kimi_k3`, `minimax_m3`, `qwen3_5_397B_A17B`, `qwen3_235B_A22B`, `llama3.1_70B`, `llama4_17B128E`, `gpt_oss_120B`, `mixtral_8x22B_v0.1`.
When the exact model is not listed, use the closest preset and say so in the report.

## Commands

### `inferasim inference`: one projection

| Flag | Meaning |
|---|---|
| `--config FILE` | Workload YAML; start from `$EX/workloads/deepseek_r1-FP8-serving.yaml` |
| `--inference-mode performance` | Latency and throughput (`memory` and `both` also exist) |
| `--serving-model continuous` | Continuous batching |
| `--input-len`, `--output-len`, `--max-concurrency` | Request shape and load |
| `--gpu-arch`, `--hbm-capacity-gb` | Target GPU |
| `--weight-dtype`, `--kv-cache-dtype` | Resident precisions; `--weight-dtype` defaults to bf16 even with the FP8 workload, so set it to the checkpoint's format (`--linear-weight-dtype` and `--moe-expert-dtype` split it further) |
| `--profiling-mode simulate` | Analytical; ranks candidates within one engine |
| `--profiling-mode benchmark` with `--load-benchmark FILE` or `--anchor-store DIR` | Anchored; calibrated numbers |
| `--prefill-benchmark FILE`, `--decode-benchmark FILE` | One anchor per pool for split serving; `--load-benchmark` alone calibrates both pools from one regime |
| `--gpu-cost-per-hour PRICE` | Adds cost per million tokens |
| `--request-rate R --arrival-model poisson --des-num-requests N` | Discrete-event simulation: p50/p90/p99 latency and queue wait |
| `--des-mooncake-trace FILE --des-routing kv` | Replays a Mooncake trace to measure real prefix reuse (from the docs) |
| `--max-context-len N` | Defaults to input + output length; with a trace, set it to at least the longest request, or longer requests never run |
| `--des-closed-loop --max-concurrency C --des-duration-s 900` | C clients resubmitting for a fixed wall time, like a benchmark harness |
| `--des-warmup-requests N`, `--des-client-idle-cap-ms 10000`, `--des-block-size 64` | Drop the opening transient; AgentX's 10 s idle guard; the AgentX traces' 64-token blocks |
| `--des-kv-cache-tokens N` | Whole KV pool in tokens; pass the engine's measured pool when the computed one is off |
| `--sparse-attention-topk K` | Sparse attention for DSA models (GLM-5: 2048); needed on 0.3.4, newer versions take it from the preset. The `Features:` line shows `sparse_attn_topk` |
| `--speculative-method mtp --speculative-num-tokens K --speculative-acceptance-length L` | MTP with a known mean commit per step |
| `--disaggregate --prefix-cache-hit-rate H` | Separate prefill and decode pools |
| `--prefill-tp/-ep/-attention-dp/-replicas`, `--decode-tp/-ep/-attention-dp/-replicas` | Pool shapes and counts |
| `--attention-dp-size D` with `INFERASIM_TP=D INFERASIM_EP=D` | vLLM `--data-parallel-size D --enable-expert-parallel` with TP1 (attention DP must divide TP) |

Read these output lines: TTFT, ITL / TPOT, interactivity, max sustainable concurrency, mixed-step fraction and TPOT pollution, throughput per GPU, replica GPUs and the communication breakdown.
Check the `Features:` line against the deployment (dtypes, sparse attention, speculation) before reading any number.
If queue wait grows with `--des-num-requests`, the arrival rate exceeds what the replica can serve.

### `inferasim anchor`: harvest a measurement (GPU)

```bash
inferasim anchor --model deepseek-ai/DeepSeek-R1-0528 --serving-backend sglang \
  --tp 8 --benchmark-gpus 8 --save anchors/dsr1_tp8.json
```

It launches the real engine (with dummy weights by default, which needs an imposed MoE routing distribution) and times prefill and steady-state decode steps; run it inside the serving image.
`--server-args '<engine flags>'` and `--env K=V` apply the deployment's flags; the anchor records them, including `--data-parallel-size`, and the projector refuses a layout mismatch.
Other useful options: `--enable-expert-parallel`, `--concurrency C` (sweep the CUDA-graph sizes up to C), `--decode-context-grid`, `--speculative-method/-num-tokens/-acceptance-length`, `--moe-imbalance`, `--load-format auto` for real weights.

### `inferasim pareto`: sweep a frontier

```bash
bash scripts/run_pareto.sh "$PWD/pareto_out" --model deepseek_v3 --engine sglang --precision fp8 \
  --parallelism tp8 tp8ep8 tp8ep8dp8 --mode simulate --spec none mtp:golden \
  --concurrency 1 4 16 64 256 --scenario 1k/1k 8k/1k
```

Writes `pareto.html`, one SVG per scenario, and `pareto_points.csv`/`.json` (feasibility, reason, TTFT, TPOT, interactivity, throughput per GPU, cost and memory per point).
`run_pareto.sh` passes `--out-dir` and `--jobs` itself (16, or `PARETO_JOBS`), raises the soft open-file limit, logs to `pareto_run.log` in the out-dir, and stops the sweep if it lingers after printing `[inferasim:pareto] N feasible of M`. After a crash or the time limit (`PARETO_TIMEOUT_S`, default 3600 s), rerun with `--resume` to keep the finished points.
`tp8ep8dp8` means TP8 with EP8 and attention DP8; `mtp:golden` adds MTP speculation with InferenceX-measured acceptance.
From the docs: `--scenario trace:PATH` for an agentic trace, `--disagg tp8+tp8x2` for one prefill and two decode replicas, and `--mode benchmark --anchors "anchors/*.json"` to calibrate.

### `inferasim mix`: one pick per latency tier

```bash
inferasim mix pareto_out --top 3                 # or --tiers tiers.yaml for the user's own tiers
```

Picks one configuration per model, scenario and latency tier from a `pareto` sweep and writes `mix.json` and `mix.csv` next to the points.
Default tiers: realtime (≥ 150 tok/s per user, TTFT ≤ 1 s), interactive (≥ 70, ≤ 2.5 s), responsive (≥ 25, ≤ 10 s) and bulk (no limits).
A tiers file is JSON or YAML with `name`, `min_interactivity` and `max_ttft_ms` per tier.
By default a pick must project TTFT at half the tier's limit (`--ttft-margin 0.5`), maximizes total tokens/s per GPU (`--metric`), and prefers anchored points (`--mode auto`); `--top N` adds runners-up to confirm on hardware.
Tiers set a per-user speed, not a TPOT: for explicit TTFT and TPOT budgets use `python scripts/shortlist.py pareto_out --ttft-ms X --tpot-ms Y`.

### `inferasim-tune --inference`: search under latency budgets

| Flag | Meaning |
|---|---|
| `--inference` | Tune serving; without it the agent tunes training |
| `--workload FILE`, `--target-cluster FILE` | Workload YAML and `templates/target_cluster_slo.yaml` |
| `--out-dir DIR` | Must be absolute; a relative path fails every trial |
| `--seed-only` | Deterministic seed sweep only; no outside AI model |
| `--seed-budget N` | Seed candidates, default 12 |
| `--op-bringup report` | Default; `auto` writes and executes generated code |

Output files in `--out-dir`:

| File | Contents |
|---|---|
| `inference_trials.jsonl` | One record per trial: `idx`, `timestamp`, `config`, `result` (with `legal`, `reason` and every metric), `source`, `notes` |
| `inference_summary.json` | `objective`, `best_config`, `best_result`, `trials_total` |
| `inference_scratchpad.txt` | The agent's notes across rounds |
| `trials/*.yaml` | The workload overlay each trial was projected from |

Seed-only takes about 7 seconds for 12 trials on CPU.

## Objectives, latency budgets and tunable settings

`optimization.objective` (from the docs; aliases include `max_throughput`, `min_ttft`, `min_latency`, `min_itl`, `max_concurrency`):

| Group | Objectives |
|---|---|
| Throughput | `total_throughput_tps_per_gpu`, `total_throughput_tps`, `decode_throughput_tps_per_gpu` (default, alias `max_throughput`), `decode_throughput_tps`, `prefill_throughput_tps_per_gpu`, `prefill_throughput_tps` |
| Latency | `ttft_ms`, `itl_ms`, `request_latency_ms`, `interactivity_tok_s_per_user`, `per_request_decode_tps`, `decode_step_ms_pure` |
| Capacity | `max_concurrent_sequences`, `max_sustainable_concurrency`, `memory_per_gpu_gb`, `kv_cache_gb`, `weights_gb`, `activation_gb` |
| Interference | `mixed_step_fraction_pct`, `tpot_pollution_pct`, `decode_step_ms_mixed`, `prefill_comm_ms`, `decode_comm_ms`, `replica_gpus` |

Prefill-heavy agentic fleets should rank on total throughput, not decode throughput.
Power, energy, MFU and TFLOPS objectives are rejected.

`optimization.slo` keys: `ttft_ms`, `tpot_ms` (or `itl_ms`), `request_latency_ms`; `null` leaves one unconstrained.
Without a budget, `max_throughput` always picks the largest batch that fits.

Settings the tuner varies: parallel shape (`tp`, `pp`, `ep`, `attention_dp`), load, precision (`weight_dtype`, `kv_cache_dtype`, `moe_expert_dtype`), scheduler and graphs, speculation, collectives, MoE balancing, attention backend, and disaggregation.
`prefix_cache_hit_rate` is a property of the traffic: set it under `optimization.inference`.

## Anchors

| Kind | Parameters | Rule |
|---|---|---|
| Anchor-defining | Model, dtype, attention/collective backend, graph mode, speculative decoding | Each combination needs its own anchor |
| Transferable | Batch, concurrency, context length, TP/EP/PP, replicas, arrival rate | Carried analytically |

An anchor covers a target with the same engine build and layout, within 4x of its concurrency; a mismatched anchor is refused.
Point `--anchor-store` or `INFERASIM_ANCHOR_STORE` at a folder of anchors.
For the tuner: `INFERASIM_INFER_BENCH_CACHE` (cached anchors) and `INFERASIM_INFER_BENCH_CACHE_ONLY` (reject on a cache miss rather than measure).

## Environment variables

| Variable | Meaning |
|---|---|
| `INFERASIM_MODEL` | Architecture preset |
| `INFERASIM_TP`, `_EP`, `_PP`, `_CP`, `_VP` | Parallel shape |
| `INFERASIM_GPU_ARCH` | Target GPU architecture |
| `INFERASIM_ANCHOR_STORE` | Folder of measured anchors |
| `INFERASIM_SEQ_LENGTH` | Default sequence length |
| `INFERASIM_OP_MODELS=0` | Turns every op model off |
| `INFERASIM_OP_COVERAGE=0` | Silences the op-coverage report |

## Known issues

Checked on amd-infera 0.3.4 and on this repository at eff9271. Filed: [#274](https://github.com/AMD-AGI/Infera/issues/274), [#275](https://github.com/AMD-AGI/Infera/issues/275).

Silent wrong answers:
- `--weight-dtype` defaults to bf16, even with `deepseek_r1-FP8-serving.yaml` ([#274](https://github.com/AMD-AGI/Infera/issues/274)). Pass the checkpoint's format.
- On 0.3.4, `inferasim inference` ignores the `glm5` preset's `sparse_attention_topk: 2048` and prices attention dense unless `--sparse-attention-topk` is passed ([#275](https://github.com/AMD-AGI/Infera/issues/275), fixed after 0.3.4). Decode is costed dense plus indexer either way, by design.
- `Max sustainable concurrency: n/a (HBM/KV sizing unavailable)` also appears when the weights do not fit. Rerun with `--inference-mode both` and read `Fits:`; the latency numbers then describe a configuration that cannot run.
- Cross-node EP all-to-all is costed as BF16 copies per top-k expert, with no per-node deduplication or FP8 dispatch, so multi-node MoRI or DeepEP layouts may project slower than they run. Confirm multi-node against single-node EP rankings on hardware.
- The pareto sweep divides the step budget by the attention-DP size for every engine. That matches SGLang; vLLM applies `--max-num-batched-tokens` per DP rank, so vLLM DP candidates are simulated with 1/DP of their budget.
- Anchored prefill under vLLM attention-DP can project low for prefill-heavy workloads; check anchored TTFT against one measurement.
- Serving anchors time decode as the median ITL of one wave, which can include later requests' prefill on a single TP engine with long prompts and overstate decode at batch > 1. Confirm TP-versus-DP crossovers on hardware.
- Disaggregated trace replay drops requests longer than `--max-context-len` without a warning (colocated replay warns and stops early). The default is `--input-len` + `--output-len`.

Modeling limits:
- The disaggregated simulator ignores the trace's session fields (`sess`, `dep`, `joins`) and `--des-routing`, and each pool prices hits against one shared prefix cache, so session affinity and per-rank cache effects are not simulated. Session replay and routing work only colocated; for split pools, feed one lane file per concurrency.
- No preemption: admission reserves the whole sequence up front, so near KV capacity it caps concurrency where vLLM would admit and preempt.
- `--speculative-acceptance-rate` compounds per position: rate 0.5 at 3 drafts commits 1.875 tokens per step. For a measured mean acceptance length use `--speculative-acceptance-length`.

Setup and usability:
- `inferasim pareto` defaults `--jobs` to half the CPU threads, and every in-flight point holds its own forked worker and pipes, so on large hosts with a 1024 open-file limit it can fail with "Too many open files". Use `scripts/run_pareto.sh` (16 jobs) or raise `ulimit -n`.
- `inferasim pareto` can write every output, print its summary, and not exit: it forks a fresh `ProcessPoolExecutor` per point while other pools' threads run, and a worker can deadlock in `concurrent.futures`' exit hook on a lock it inherited. It is intermittent; `scripts/run_pareto.sh` stops the sweep 30 s after the summary.
- A relative `--out-dir` makes every tuning trial fail with "Config file ... not found"; use an absolute path.
- The Origami install path printed by the error is outdated, and `amd-infera` allows Python 3.10 while the Origami bindings need 3.12; see Install.
- `inferasim inference --help` and `inferasim anchor --help` crash with a format-string TypeError (a bare `%` in three help strings); read the flags from `cli.py` and `benchmark_vllm.py`.
- `inferasim anchor` gives the engine 30 min to come up; set `INFERA_ENGINE_READY_TIMEOUT` (seconds) for cold large-model starts. The engine log is `/tmp/inferasim_serving_*/server.log` inside the container, so copy it out before the container exits.

Fixed in 0.3.4: `inferasim mix` ships; non-expert weights under vLLM attention-DP are counted per rank; a colocated trace replay warns instead of stalling.

## Published accuracy

On 8-GPU MI355X nodes, anchored mode, scored only where an anchor covers the configuration (from the launch blog):

| Workload | Median error |
|---|---|
| Fixed-length, 172 configurations | TPOT 8.1%, throughput 8.8%, TTFT 13.6% |
| Agentic AgentX trace, 95 configurations | Throughput about 8%, ITL 14%, TTFT 23% |
| Disaggregated, 159 deployments | Throughput per GPU 5.5%, interactivity 5.3% |
| Speculative decoding, 43 runs | Interactivity 12.2%, throughput per GPU 8.9% |

Ranking: anchored mode orders 93.4% of decisive throughput pairs correctly; simulate mode, 89.0%.

MI300X and MI325X are outside the published validation: harvest anchors on the target GPU before quoting numbers.

Docs: https://rocm.docs.amd.com/projects/infera/en/latest/ · Blog: https://rocm.blogs.amd.com/software-tools-optimization/inferasim/README.html
