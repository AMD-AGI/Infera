# Kernel profile: GLM-5.2 decode, TP8 / EP8 / DP-attention, C=256, ISL 70k / OSL 10k (in-process bench)

**Tags** `scope:di` `goal:max-tput` `kind:handoff` `stage:d` `bottleneck:kernel` `method:profiling` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Source** Infera Knowledge handoff `profile-ep8-c256-decode` from the original `kernel_profiling` task package (draft, historical).

## Purpose

What it is: a worked instance of kernel-level decode profiling with the **in-process (scheduler-free) decode bench**
(a script that drives SGLang `TpModelWorker` + `EAGLEWorkerV2` directly: no HTTP server, no Scheduler, no PD path;
real weights, real MoE routing, real EAGLE draft, synthetic prefix KV, simulated acceptance 3.61). It shows the full
loop for one operating point:

1. build an opt-in profiler into a driver that has no Scheduler (why SGLang's own `/start_profile` path cannot be reused),
2. run a model-free **graph-visibility probe** to settle "can torch.profiler see kernels inside a replayed hipGraph?" before paying a 6-minute model start,
3. profile the deployment mode (CUDA graph ON) over a 10-iteration mid-run window, plus a graph-OFF twin for identity/shapes,
4. rank device kernels correctly (annotation rows excluded), decompose generic kernel names by launch signature, identify a dispatcher-bypassing kernel with a Python call stack,
5. layer the time budget (wall > event-bracketed GPU > kernel self time) and per-phase shares (verify / draft / draft-extend).

When it applies: any decode leg (or decode-only bench) that runs speculative decoding with CUDA/HIP graphs, where
you need "which kernels does one decode iteration spend its time in" before choosing kernel work (KF, GEMM retune,
backend swaps) or a layout change (EP on/off, TP size).

Transferability: **[agnostic]** for the method (probe first, rank device-kernel rows only, ON-for-time / OFF-for-identity,
launch-signature decomposition, with_stack for dispatcher-bypassing kernels, DeviceTimer for phase shares, deterministic
validity gates). **[arch:MoE+DSA+MLA+MTP]** for the numbers (GLM-5.2-MXFP4 on 8x MI355X, one point, single runs).

Takeaway for a new model: the method transfers; the numbers below are this GLM-5.2 point's (one config, single runs)
and are **not** a prediction for another model, topology or concurrency - re-measure with the same procedure.
- At this point the decode was **GPU-bound**: 97.7 % of wall is inside DeviceTimer brackets; CPU/launch outside brackets 2.3 %.
- The top-10 device kernels cover 80.8 % of kernel time; by category **attention 31.0 % > TP communication 23.6 % > MoE 14.2 % > dense GEMM 8.0 % > MLA/RoPE/KV-write fusion 4.0 %**.
  Before the generic `main_kernel` (24.4 %) was identified, the same table read "communication is largest" - identity work changed the conclusion.
- `target_verify` is 90.1 % of GPU time; the whole speculative overhead (draft 6.0 % + draft-extend 4.0 %) is 10 %. Kernel work should target the verify-shaped forward.
- CUDA graph ON vs OFF: kernel self time differs by only -2.4 %, wall by +42.3 %. Graph mode removed ~42 ms/iter of
  non-kernel time (host runtime calls x26 fewer), not kernel time; what that non-kernel time consists of was not measured.
  So graph-OFF traces were usable for kernel identity and shapes here, but rank time in graph-ON mode.

## Tree position

- Parent: `handoff:kernel-profiling-overview` (the profiling method: where to profile, graph-mode attribution).
- Siblings (same harness, other points): `handoff:profile-pr51-50-54-c256` (TP8/EP1 C=256, backend gate and ceiling bound),
  `handoff:profile-decode-side-prefill-shapes` (PD decode-leg shapes, graph-ON/OFF join).
- The tool itself: `handoff:tool-inprocess-step-bench`. The EP8-vs-EP1 throughput sweep this profile belongs to: `handoff:sweep-tp8-ep8-vs-ep1`.
- Downstream: `handoff:workset-glm52-decode` (profile -> operator workset), KF campaigns (`handoff:kf-campaign-sparse-mla`, `handoff:kf-campaign-moe-mxfp4`).

## How to run

Commands with placeholders are in `items/command`; the probe script is `items/code/graph_visibility_probe.py`; the
row-classification logic the ranking depends on is extracted in `items/code/top_ops_row_classification.py`.

### 0. Cheap analysis before any GPU run (about 1 hour, no model start)
| question | how | GLM-5.2 answer |
|---|---|---|
| Can SGLang's server profiler be reused in a scheduler-free driver? | read `SchedulerProfilerManager` (`srt/managers/scheduler_components/profiler_manager.py`) and `srt/utils/profile_utils.py` | No. `SGLANG_PROFILE_V2=true` -> `ProfileManager.manual_start/manual_stop` raise `NotImplementedError`, `configure()` asserts `profile_by_stage=True`. Legacy `_ProfilerTorch.stop()` ends in `torch.distributed.barrier(cpu_group)` -> deadlock when only rank 0 profiles. So call `torch.profiler.profile` directly and copy the filename convention `decode-<id>-TP-r[-DP-r][-PP-r][-EP-r].trace.json.gz`. |
| Which annotations appear for free? | grep `profile_range` / `record_function` (`srt/utils/nvtx_utils.py`) | `profile_range()` emits `record_function` whenever a torch profiler is active (no env). `step[...]` spans fire only in eager mode; `draft` / `draft_extend` in both. Under graph replay no Python runs inside the graph (SGLang's `frozen_kv_mtp_cuda_graph_runner.py` comment: "the graph bypasses `model_runner.forward`'s record_function"). |
| Can phase time be measured under graphs? | read `sglang.srt.utils.device_timer.DeviceTimer` and `model_runner.device_timer` | `model_runner.device_timer` is `None` by default and only set by the Scheduler metrics reporter; the bench attaches its own, one instance per runner (`DeviceTimer.wrap` asserts non-re-entrancy). CUDA events bracket each forward / graph replay from outside -> valid in both modes. |
| Does per-kernel attribution survive hipGraph replay on this ROCm? | run the model-free probe (step 1) | Yes at stock settings (see Result). |
| How is the runtime flag you are tempted to set parsed? | read the CLR flag parser | `DEBUG_CLR_GRAPH_PACKET_CAPTURE` is parsed as `strcmp(v,"true")==0 \|\| atoi(v)!=0` (case-sensitive): `TRUE` silently **disables**. Leave unset (exception for a live graph at 0 kernels: see Watch out). |

File paths and line numbers above are from the SGLang tree in the image (`402df1e1e45...`, a ROCm-oriented tree:
`frozen_kv_mtp_cuda_graph_runner.py`, `sglang/kernels/ops/...`, `dsa_backend.py` are not guaranteed to exist under the
same names upstream). On a new stack, re-locate them by symbol (`DeviceTimer`, `profile_range`, `ProfileManager`) with
LSP/serena or `grep -rn`, not by line number.

### 1. Graph-visibility probe (1 GPU, seconds)
3-kernel body (bf16 2048x2048 gemm, elementwise chain, reduction) captured into `torch.cuda.CUDAGraph`, replayed 20x
under `torch.profiler`; eager vs graph; 5 repeats per setting **on a quiet GPU**. Read `num_distinct_gpu_entries`
and the gemm count. If graph mode shows one opaque launch entry instead of per-kernel rows, switch the design
(rocprofv3 kernel trace, or graph-OFF for kernel identity + DeviceTimer for time).

### 2. Profiling module design (three mechanisms, at least one works per mode)
| # | mechanism | graph OFF | graph ON | yields |
|---|---|---|---|---|
| A | `torch.profiler` over a small window of measured iterations (rank subset) | per-kernel + CPU ops + spans + launch `grid` | per-kernel rows only | ranked kernel table + chrome trace |
| B | SGLang `DeviceTimer` attached by the bench (CUDA events around each forward/replay), whole run, after warmup | yes | yes (labels differ) | phase shares over all iterations |
| C | `--enable-profile-cuda-graph` capture-time inventory | n/a | capture only | kernel identity/shapes at capture; timings are **not** performance data |

Bench flags (opt-in, default off; the default-off path was proven byte-compatible against a pristine copy by a
differential run: identical file set and result keys/values apart from wall clock):
`--profile --profile-start-step N --profile-num-steps K --profile-ranks 0 --profile-activities CPU,GPU --profile-dir D
--profile-with-stack --[no-]profile-record-shapes --[no-]device-timer --profile-top-n 10 --profile-graph-capture-trace`.
Runner env knobs: `GRAPH=on|off`, `MAX_STEPS` (0 = full OSL), `PROFILE_START`, `PROFILE_NUM`, `WITH_STACK=1`,
`CAPTURE_PROFILE=1`. Outputs per run: chrome trace (rank 0), `top_ops_rank_0.{json,txt}`, `device_timer_rank_{0..7}.json`,
`profile_meta.json` (window, all profile flags, the `SGLANG_*` / `DEBUG_CLR_*` / `HIP_*` / `AITER_*` / `TORCH_*` env in effect,
`is_performance_measurement: false`).

### 3. Runs (same host, same container, back to back)
| run label | purpose | knobs | warm wall time |
|---|---|---|---|
| p1b (graph ON, mid window) | time ranking in the deployment mode | `MAX_STEPS=0 PROFILE_START=1384 PROFILE_NUM=10 GRAPH=on` | 357 s |
| p0b (graph OFF twin) | identity, launch `grid`, CPU ops, `Input Dims`; ON/OFF A/B | same, `GRAPH=off` (adds `--disable-cuda-graph`) | 487 s |
| p2 (with_stack, graph OFF) | identify kernels that bypass the aten dispatcher | `PROFILE_NUM=2 GRAPH=off WITH_STACK=1` | 470 s |
| short-window pair | context-position control | window near step 20 | - |

Operating point (bench args): `--tp-size 8 --ep-size 8 --enable-dp-attention --batch-size 256 --max-running-requests 256
--input-len 70000 --output-len 10000 --accept-length 3.61 --warmup-steps 10 --max-steps 0 --enable-aiter-allreduce-fusion
--enable-fused-qk-norm-rope --mem-fraction-static 0.85` (local batch 32 per DP rank, `moe_a2a_backend none`, EAGLE draft).
Why the window values: step 1384 is the run's mean context (~75,000 of the 70,000 -> 80,000 sweep); 10 iterations
~0.95 s of decode -> 870 KB trace; rank 0 only (8 traces add disk, not insight at symmetric DP); `--max-running-requests 256`
is mandatory (SGLang auto-sets 48 and sizes the per-worker `ReqToTokenPool` as `max_running_requests // attn_dp_size` =
6 slots < local batch 32 -> `alloc_req_slots` fails).

### 4. Validity gates before any analysis (from the run's result json)
| check | expected here |
|---|---|
| `complete` | `true` |
| `verify_iterations` | 2768 |
| `useful_output_tokens` | 2,560,000 (= C x OSL exactly) |
| `realized_accept_length` | `3.6134393063583814`, bit-identical in both graph modes (deterministic for fixed parameters; a 40-iteration run gives 3.80) |
| topology `(ep, tp, dp, dpa)` / local batch / a2a | `(8, 8, 8, true)` / 32 / `none` |
| `target_graph_iterations` | 2768 graph ON / 0 graph OFF (proves graphs actually replayed) |
| `is_performance_measurement` | `false` |
| profiled TPOT vs the non-profiled published TPOT | sanity only, within 5 % |

### 5. Analysis procedure
1. Rank with `top_by_self_device_time_device_kernels_only` (rows classified by `FunctionEvent.is_user_annotation` into
   `user_annotation` / `device_kernel` / `cpu_side`). Never with the unclassified `top_by_self_device_time`.
2. Budget: wall (elapsed / verify_iterations) vs DeviceTimer-bracketed GPU vs summed kernel self time. If outside-bracket
   time is small, the lever is kernels, not the host path.
3. Phase shares from DeviceTimer (whole run). Check the per-runner category sets are disjoint and
   `sum(by_category) == sum(by_runner)`.
4. On the graph-OFF trace, group each top kernel name by (name, `grid`, enclosing stage span) and count launches per
   iteration; match counts to model structure (layers, draft forwards). Only category-ambiguous aggregates change conclusions.
5. For a kernel with no aten parent and no `Input Dims`, use the 2-iteration `with_stack` run: match each `hipLaunchKernel`
   `ts` to its innermost enclosing `python_function` frame.
6. Cross-check one quantity between two independent mechanisms (here torch.profiler span vs DeviceTimer for `target_verify`).
7. Compare a short-window and a mid-window profile to learn which kernels scale with context.

Decision rule (guidance): keep the graph-ON ranking as the configuration of record; feed the category table to kernel
selection (largest category whose kernels you can change); report the reachable ceiling (share of device time a change
touches) before reading any small delta from a follow-up A/B.

## Result

All numbers: single runs, rank 0, 2026-09-14, evidence class experiment unless noted. Profiled runs are not performance
measurements (`is_performance_measurement: false`); the performance reference is the non-profiled TPOT 26.2519 ms at this point.

### Graph-visibility probe (model-free, 1 GPU)
| mode | `DEBUG_CLR_GRAPH_PACKET_CAPTURE` | distinct GPU entries | per-kernel self time | repeats (quiet GPU) | gemm count / reduce count |
|---|---|---:|---|---|---|
| eager | n/a | 9 | yes | - | - |
| graph | unset | 7 | yes | 5 | 19/20, 19/20 (all) |
| graph | `0` | 7 | yes | 5 | 19/20, 19/20 (all) |
| graph | `1` | 7 | yes | 5 | 19/20, 19/20 (all) |

15/15 runs identical. Per-kernel GPU attribution survives hipGraph replay at default ROCm 7.2 settings; Python-side spans
inside the replay do not. The "19 of 20 replays recorded" off-by-one is a constant at default `DEBUG_HIP_FORCE_GRAPH_QUEUES`
(4); at `QUEUES=1` n=3 runs on a non-quiet GPU gave 20/20 and the `QUEUES=1 CAPTURE=1` cell had 2 of 3 parse failures:
not a result. An earlier single-sample count "gradient" (20 / 18-19 / 16-17) was GPU contention, refuted by the repeat.

### Top-10 device kernels, graph ON (iterations 1384-1394, context ~75,000; denominator 887.79 ms; 86 distinct kernels)
| # | ms | % | cum % | n | us/call | kernel | identity |
|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 216.96 | 24.4 | 24.4 | 1580 | 137.3 | `main_kernel` | DSA sparse attention (TileLang JIT), resolved by with_stack |
| 2 | 113.74 | 12.8 | 37.2 | 791 | 143.8 | `ncclDevKernel_Generic_1` | TP all-reduce (RCCL) |
| 3 | 75.58 | 8.5 | 45.8 | 750 | 100.8 | `mfma_moe1_silu_mul_afp4_wfp4_bf16_t64x128x256_pm1_async_v33` | MoE gemm1 MXFP4 |
| 4 | 75.45 | 8.5 | 54.3 | 810 | 93.2 | `aiter::cross_device_reduce_2stage<bf16,8>` | custom all-reduce |
| 5 | 58.75 | 6.6 | 60.9 | 220 | 267.0 | `_gluon_deepgemm_fp8_paged_mqa_logits_preshuffle` | DSA indexer logits |
| 6 | 52.24 | 5.9 | 66.8 | 790 | 66.1 | `hgemm_bf16_128x192x64x3_SPK4_W2x4x1_BLDS1_TN_AS1_CP1_0` | dense bf16 GEMM |
| 7 | 50.32 | 5.7 | 72.4 | 750 | 67.1 | `mfma_moe2_afp4_wfp4_bf16_cshuffle_t64x128x256_vscale_fix3_fp4opt` | MoE gemm2 MXFP4 |
| 8 | 35.21 | 4.0 | 76.4 | 780 | 45.1 | `_fused_fp8_bmm_rope_cat_and_cache_mla_kernel_BLOCK_SIZE_M_64` | MLA absorb + RoPE + KV write |
| 9 | 20.56 | 2.3 | 78.7 | 20 | 1027.9 | `aiter::allgather_vec<bf16,8>` | all-gather (2 calls/iter) |
| 10 | 18.92 | 2.1 | 80.8 | 790 | 24.0 | `hgemm_bf16_128x128x64x5_SPK1_W2x4x1_BLDS1_TN_AS1_0` | dense bf16 GEMM |

Excluded from the ranking (annotation rows that overlap the kernels): `step[TARGET_VERIFY bs=32]` 838.93 ms (n=10),
`draft_extend` 40.54 ms. Unclassified, the first would have ranked #1.

### Category roll-up (after `main_kernel` identification)
| category | rows | share |
|---|---|---:|
| DSA sparse attention | #1 + #5 | 31.0 % |
| communication (TP all-reduce / all-gather) | #2 + #4 + #9 | 23.6 % |
| MoE experts (MXFP4) | #3 + #7 | 14.2 % |
| dense GEMM (bf16) | #6 + #10 | 8.0 % |
| MLA / RoPE / KV-write fusion | #8 | 4.0 % |

### Per-iteration budget and phases (graph ON)
| layer | ms/iter | % of wall | mechanism |
|---|---:|---:|---|
| wall (whole 2768-iteration run) | 95.070 | 100 | elapsed / verify_iterations |
| GPU inside DeviceTimer brackets | 92.856 | 97.7 | CUDA events, whole run |
| named-kernel self time | 88.779 | 93.4 | torch.profiler, 10-iteration window |
| outside brackets (CPU / launch / sync) | 2.214 | 2.3 | wall - DeviceTimer |

| phase (DeviceTimer, whole run) | seconds | share |
|---|---:|---:|
| `target_verify` | 231.535 | 90.1 % |
| `eagle_draft` (EAGLE, 5 draft steps configured) | 15.320 | 6.0 % |
| `eagle_draft_extend` | 10.170 | 4.0 % |

Cross-check: `target_verify` in the window = 838.93 ms (torch.profiler span) vs 838.88 ms (DeviceTimer), 0.006 % apart.
Ratio kernel self time / DeviceTimer window = 887.8 / 933.2 ms = 0.951; the 4.9 % in-bracket non-kernel time was not measured.

### CUDA graph ON vs OFF (single variable, accept length identical)
| per iteration | graph ON | graph OFF | delta |
|---|---:|---:|---:|
| wall | 95.070 ms | 135.306 ms | +42.3 % |
| DeviceTimer GPU | 92.856 ms | 131.673 ms | +41.8 % |
| named-kernel self time | 88.779 ms | 86.685 ms | -2.4 % |
| non-kernel time | 6.29 ms | 48.62 ms | +673 % |
| profiled TPOT | 26.3154 ms | 37.4528 ms | +42.3 % |
| kernel launches | 2417 | 2432 | x1.006 |
| `cuda_runtime` host calls | 205 | 5392 | x26.3 |
| `cpu_op` events | 753 | 16792 | x22.3 |
| distinct device kernels | 86 | 104 | - |
| chrome trace (10 iterations) | 0.83 MB | 7.59 MB | x9.1 |

What each mode can show: graph ON gives device kernels with self time and DeviceTimer phases only; graph OFF adds CPU ops
(e.g. `aiter::fused_moe_` 139.93 ms n=800, `aiter::gemm_a16w16` 94.16 ms n=4060, `sglang::reg_all_gather_into_tensor`
70.87 ms n=890), `step[...]` spans, and kernel `grid`/`block` (0 of 1580 graph-ON `main_kernel` events carry `grid`).
DeviceTimer labels change with mode: graph ON `target_verify` / `eagle_draft` / `eagle_draft_extend` = 90.1 / 6.0 / 4.0 %;
graph OFF `target_verify` / `decode` / `extend` = 90.3 / 6.8 / 2.9 %, where `decode` is the **draft** runner's 4 eager
forwards per iteration (n = 11072 = 4 x 2768). With 5 draft steps configured but 4 draft-runner forwards counted per
iteration, the step-to-forward mapping was not checked in code (read the EAGLE worker's draft loop before relying on it).

### Identity work on generic names (graph-OFF trace p0b, 10 iterations)
`main_kernel` by launch signature:
| grid | stage | per iter | total | mean |
|---|---|---:|---:|---:|
| (768,4,1) | `step[TARGET_VERIFY bs=32]` | 78.0 | 202.83 ms | 260.0 us |
| (3072,1,1) | `step[TARGET_VERIFY bs=32]` | 78.0 | 9.38 ms | 12.0 us |
| (768,4,1) | `draft_extend` | 1.0 | 2.60 ms | 260.3 us |
| (128,16,1) | `draft` | 4.0 | 2.39 ms | 59.8 us |
| (512,1,1) | `draft` | 4.0 | 0.35 ms | 8.8 us |
| (3072,1,1) | `draft_extend` | 1.0 | 0.12 ms | 11.7 us |

The dominant branch is 93.2 % of the name (202.83 / 217.67 ms) and runs exactly 78.0 times per iteration =
`num_hidden_layers` 78 (config read), plus 1 per `draft_extend` = `num_nextn_predict_layers` 1; the draft signatures at 4.0/iter
match the DeviceTimer `decode` count (4 x 2768). The with_stack run (p2: 715,218 `python_function` events in 2 iterations)
resolved all 332 launches to `tilelang_cython_wrapper.CythonKernelWrapper.forward` -> `tilelang_kernel.py:1317
tilelang_sparse_fwd` -> `dsa_backend.py:3333 _forward_tilelang` -> `:2220 forward_extend` (316, target) or `:2570
forward_decode` (16, draft). The name comes from TileLang compiling a function named `main` (`tilelang_kernel.py:1314 return
main`). A later profile on the EP1 stack (`handoff:profile-pr51-50-54-c256`) names the two target launches
`sparse_mla_fwd_decode_partial_fp8` (~263 us) and `sparse_mla_fwd_decode_combine` (~12 us): two launches per DSA layer.
`record_shapes` was demonstrably live (166,883 of 167,923 `cpu_op` events carry `Input Dims`) and still gave nothing for this
kernel: it has no aten parent.

Aggregate audit, top-12 names in graph OFF: `main_kernel` 4 signatures, `ncclDevKernel_Generic_1` 3 (dominant `(105,1,1)`
79.0/iter, 91.88 ms, 98.8 % - one TP all-reduce per layer, 78 target + 1 draft-extend), `aiter::dynamic_per_group_scaled_quant_kernel`
2, `ck::kernel_moe_gemm_2lds` 2. Only `main_kernel` was category-ambiguous.

### Window position (short window ctx ~70,072 vs mid window ctx ~75,000, ms/iter)
| kernel | ctx 70072 | ctx 75000 | change |
|---|---:|---:|---:|
| `main_kernel` | 21.73 | 21.70 | -0.2 % |
| `ncclDevKernel_Generic_1` | 11.38 | 11.37 | -0.1 % |
| `mfma_moe1` | 7.54 | 7.56 | +0.2 % |
| `cross_device_reduce_2stage` | 7.47 | 7.55 | +1.0 % |
| `_gluon_deepgemm_fp8_paged_mqa_logits` | 5.49 | 5.87 | +7.0 % |
| other six | - | - | within +-0.7 % |
| kernel sum | 88.47 | 88.78 | +0.35 % |

Only the DSA indexer logits kernel tracked context (+7.0 % for +7.0 % context); the ranking is identical. Why the sparse
attention kernel is insensitive over this range was not measured.

### Run summary
| label | value | reference | delta | status | evidence |
|---|---|---|---|---|---|
| profiled TPOT p1b (graph ON) | 26.3154 ms | non-profiled 26.2519 ms | +0.24 % | sanity only | experiment |
| profiled TPOT p0b (graph OFF) | 37.4528 ms | p1b 26.3154 ms | +42.3 % | info | experiment |
| kernel self time OFF vs ON | 86.685 ms | 88.779 ms | -2.4 % | info | experiment |
| default-off equivalence | identical outputs (wall clock aside) | pristine bench | 0 | pass | experiment |
| graph-visibility probe | 7 per-kernel entries in graph mode, 15/15 identical | eager 9 | - | established at stock settings | experiment |

Noise: single runs, no repeats; treat a few percent as unmeasured variance. Context from the same harness: TPOT noise floor
~0.2 % within a node, up to ~1.0 % between nodes (TP4 EP1-vs-EP4 bench sweep, same harness, 2026-09-15).

## Environment

See `items/env/environment.md`. One node with 8x MI355X (gfx950), all 8 GPUs, idle and exclusive; `${IMAGE}` (ROCm 7.2
image with SGLang `402df1e1e453e1e85ec0f5ac4052d36598cc691a`, AITER `2c71811b32c8ce2e1266aedaec199df7d90f597d`,
torch `2.9.1+rocm7.2.0`); GLM-5.2-MXFP4 at `${MODEL_DIR}`; bench repo commit `23f472d2` ("Add opt-in profiling to the
internal GLM-5.2 decode bench"). No registry login, `HF_HUB_OFFLINE=1`, no secrets.

## Watch out

- **Annotation double count**: torch reports `record_function` spans as CUDA rows with device time. Classify rows by
  `FunctionEvent.is_user_annotation`; rank device-kernel rows only. Nothing in the naive table looks wrong.
- **Generic names are aggregates** (TileLang `main_kernel`, `ncclDevKernel_Generic_1`, quant, CK MoE). Decompose by
  launch signature in graph OFF before categorizing; graph-ON events carry no `grid`.
- **record_shapes is blind** to kernels launched outside the aten dispatcher (TileLang Cython wrapper, Triton). Use a
  2-iteration with_stack run (~40x trace size per iteration: 16.7 MB for 2 iterations vs 7.96 MB for 10) or a launch recorder.
- **DeviceTimer labels change with graph mode**; graph-OFF `decode` is the draft runner, not the target.
- **Graph-ON torch traces can miss a whole graph**: `main_kernel` 1580 graph ON vs 1660 graph OFF; the 80 missing are the
  draft-decode steps (seen again in a later stack). Take draft-decode time from DeviceTimer or graph OFF. Cause not investigated.
- **Collective mix differs between modes** (`allgather_vec` n=20 ON vs 890 OFF; `ncclDevKernel_Generic_1` 791 vs 840). Unexplained;
  the graph-ON ranking is the record.
- **Contention corrupts event counts**, including your own orphans: a `docker exec` killed by an outer timeout leaves the
  in-container process running (two orphans held a GPU for 49 min). Check `docker ps`, `rocm-smi --showuse` (and
  `--showpids --showmeminfo vram`) before every profiled run; after any timeout check the whole process tree.
- **Profiler lifecycle in a scheduler-free driver**: stop must latch (else "Can't disable Kineto profiler when it's not
  running"); `torch.cuda.synchronize()` before stop; close an open window at loop end; one DeviceTimer per runner.
- **`--enable-profile-cuda-graph` writes `cuda_graph_runner_memory_usage.pickle` into the CWD**: under `docker exec -w /`
  as non-root it is EPERM and capture dies. cd into a writable per-run directory.
- **Do not set `DEBUG_CLR_GRAPH_PACKET_CAPTURE`** (default `true`; `TRUE` disables via `atoi`); no measurable effect at stock settings (rule from the model-free probe at default queues only; on a live stack where a graph shows 0 kernels per launch, a teammate's `=0` collection-only run made the verify graph visible (second-hand): see `handoff:kernel-profiling-overview` "Graph-visibility observations" and pd-agentx-tuning `references/kernel-profiling-and-optimization.md` section 2.4; never score a run with it set).
- **Shell guards drift from Python validation**: a runner guard rejected `MAX_STEPS=0` (= full OSL) and silently idled the
  GPUs for 25 min. Write a `launch_started.json` marker before launching.
- **runtime.log has multi-MB single-line tqdm bars**: redirect to a file; never pipe through `tail`.
- **A profiled run is not a performance number** (CLR source read: an active profiler attaches a completion signal per
  graph packet and leaves the signal-free replay path; magnitude not measured). The profiled
  TPOT matched the non-profiled one within 0.24 % here; that is a sanity check, not a license.
- **Do not attribute the EP1-vs-EP8 throughput gap to the 23.6 % communication share** from this profile alone: no EP1 profile
  was taken in this instance (one was taken later, `handoff:profile-pr51-50-54-c256`).
- Simulated acceptance (3.61) waives correctness; nothing here says the model output is right.

## Open directions

- **Not measured**: the 4.9 % in-bracket non-kernel time (887.8 vs 933.2 ms) - a timeline gap analysis of the existing graph-ON
  trace answers it without a GPU; the composition of the 48.62 ms/iter graph-OFF overhead (the 20 us/launch figure is only
  48.62 ms / 2432); why the draft-decode graph is invisible in graph-ON traces; why the collective mix differs by mode;
  the `idle` DeviceTimer category never fired (needs unequal DP-shard batches); only rank 0 traced (per-rank symmetry assumed).
- **Independent cross-check never run**: `rocprofv3 --attach <PID> --kernel-trace --stats -f rocpd --attach-duration-msec 2000`
  on the running bench, then `python3 -m rocpd summary`, and compare its top-10 with torch.profiler. The ROCm 7.2 build had
  rocprofv3 1.1.0 without `--hip-graph-trace`; whether `--kernel-trace` sees graph-replayed dispatches there is unknown. If the
  two lists agree, the ranking is trustworthy independent of either backend's quirks. Attach wrote nothing on a live
  server (handoff:profile-e2e-live-server), so prefer a launch (`rocprofv3 --kernel-trace -- <bench>`), and set
  `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` (collection-only): rocprofiler-sdk 1.1.0 kernel tracing SIGSEGVs HIP graph replays
  on ROCm 7.2.0 with packet capture on (ROCm/rocm-systems#14586, issue read).
- **`DEBUG_CLR_GRAPH_PACKET_CAPTURE` / `DEBUG_HIP_FORCE_GRAPH_QUEUES=1`** remain uncharacterised (the `GraphExec::Run max_streams`
  log line was never emitted with `AMD_LOG_LEVEL=4 AMD_LOG_MASK=0x4000`). Only matters if a new stack shows opaque graph entries.
- **Flip conditions on a new model (hypotheses, none profiled here)**: the category order was measured at one point only
  (C256, context ~75k). Whether launch/host time or communication overtake attention at smaller C or shorter context is
  untested; the only related measurement is bench TPOT, where the EP1-over-EP8 advantage shrank from -12.62 % at C48 to
  -2.20 % at C256 (no per-stage attribution). The indexer logits kernel was the only one that tracked context (+7.0 % for
  +7.0 % context over 70k -> 75k); extrapolating that to longer contexts is unverified. Test with the short-vs-mid window
  pair plus one profile at the smallest C of interest. A model without DSA will not have this `main_kernel` aggregate but
  may have other TileLang/Triton generic names. With `speculative_attention_mode=prefill` the verify forward runs on the prefill attention backend,
  so the kernel set differs from this decode-backend profile (`handoff:profile-decode-side-prefill-shapes`).
- **Structural alternatives** if kernel work on the top categories stalls: EP off (communication category; measured in
  `handoff:sweep-tp8-ep8-vs-ep1`), a different attention backend (verify the backend actually ran - `handoff:profile-pr51-50-54-c256`
  showed a requested backend that never engaged), fusion of all-reduce with the next op (the stack already used
  `--enable-aiter-allreduce-fusion`).
- **Cheap analysis before the next GPU run**: read the attention backend dispatch (`dsa_backend.py` `forward_extend` /
  `forward_decode` / `_forward_tilelang`) with LSP/serena to predict which kernels a backend flag reaches; search PRs/issues
  for the top-10 kernel names, e.g. `gh search prs --repo sgl-project/sglang "paged_mqa_logits"`,
  `gh search prs --repo sgl-project/sglang "tilelang sparse"`, `gh search prs --repo ROCm/aiter "cross_device_reduce"`,
  `gh search issues --repo ROCm/aiter "moe mxfp4"` (the GLM-5.2 examples were PRs #50 Triton sparse MLA, #51 NextN MoE PTPC,
  #54 AITER ASM MLA in the SGLang repository that stack was built from - the sources do not name it, so do not look these numbers up in
  upstream sgl-project; see
  `handoff:profile-pr51-50-54-c256`); compute the reachable ceiling from this table first - a change that touches < 1 % of device time cannot be
  seen in a single-run A/B at a ~0.2-1 % noise floor.

## Related

- `handoff:kernel-profiling-overview` - parent, method overview.
- `handoff:tool-inprocess-step-bench` - the in-process bench this profile instruments.
- `handoff:profile-pr51-50-54-c256` - same harness at TP8/EP1; backend-ran gate, ceiling bound, EP1 top-10.
- `handoff:profile-decode-side-prefill-shapes` - PD decode leg shapes; graph-ON/OFF join; shape recorder.
- `handoff:profile-e2e-live-server` - profiling on the live PD server instead of the bench.
- `handoff:sweep-tp8-ep8-vs-ep1` - the throughput sweep this point comes from.
- `handoff:workset-glm52-decode` - turning a profile into an operator workset.
- `pdx:decode-step-anatomy` - decode step anatomy and operator cost model on the PD decode leg.
- `pdx:kernels`, `pdx:kf-decode-overlay`, `pdx:tools` - kernel levers and tooling in the PD-AgentX tree.

## Sources

- Pack-up "TP8/EP8/DPA C256 ISL70k/OSL10k decode profiling" (2026-09-15): README, REPRODUCE, notes, results/ANALYSIS_top10 (sections 0-7),
  research/implementation_notes, research/rocm_profiling_env (sections 2-3), scripts/run_profile, scripts/graph_visibility_probe, spec/design, code snapshot of the profiling module.
- Profiling workspace working process (2026-09-14), probe entries 09:12 and 11:45.
- Root report "TP8 DPA EP8 vs EP1 C48-320 bench and C256 profiling" (2026-09-15), tables 1-3.
- Research atoms T4-profiling-instances-* (profiling-module, three-mechanisms, graph-visibility-probe, ep8-c256-top10, ep8-time-budget,
  graph-on-vs-off, annotation-double-count, generic-name-aggregate, with-stack-identity, devicetimer-labels, contention-counts,
  capture-cwd-eperm, profiler-lifecycle, packet-capture-flag, validity-gates, window-placement, graph-on-misses-draft, profiled-not-perf,
  rocprof-crosscheck).
