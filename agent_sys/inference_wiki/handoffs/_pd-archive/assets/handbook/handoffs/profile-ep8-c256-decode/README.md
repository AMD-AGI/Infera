# Kernel profile: GLM-5.2 decode, TP8 / EP8 / DP-attention, C=256, ISL 70k / OSL 10k (in-process bench)

Completed diagnostic/reproduction procedure and selected observed outputs.

What it is: a worked instance of kernel-level decode profiling with the **in-process (scheduler-free) decode bench** (a script that drives SGLang `TpModelWorker` + `EAGLEWorkerV2` directly: no HTTP server, no Scheduler, no PD path; real weights, real MoE routing, real EAGLE draft, synthetic prefix KV, simulated acceptance 3.61). It shows the full loop for one operating point:

1. build an opt-in profiler into a driver that has no Scheduler (why SGLang's own `/start_profile` path cannot be reused), 2. run a model-free **graph-visibility probe** to settle "can torch.profiler see kernels inside a replayed hipGraph?" before paying a 6-minute model start, 3. profile the deployment mode (CUDA graph ON) over a 10-iteration mid-run window, plus a graph-OFF twin for identity/shapes, 4. rank device kernels correctly (annotation rows excluded), decompose generic kernel names by launch signature, identify a dispatcher-bypassing kernel with a Python call stack, 5. layer the time budget (wall > event-bracketed GPU > kernel self time) and per-phase shares (verify / draft / draft-extend).

When it applies: any decode leg (or decode-only bench) that runs speculative decoding with CUDA/HIP graphs, where you need "which kernels does one decode iteration spend its time in" before choosing kernel work (KF, GEMM retune, backend swaps) or a layout change (EP on/off, TP size).

## Source and conditions

Original recorded handoff: `profile-ep8-c256-decode`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| p1b graph ON profiled TPOT | 26.3154 ms | non-profiled 26.2519 ms |
| p0b graph OFF profiled TPOT | 37.4528 ms | p1b 26.3154 ms |
| graph-visibility probe | graph mode 7 per-kernel entries, 15/15 identical | eager 9 entries |
| window position short vs mid | kernel sum 88.47 -> 88.78 ms/iter | short window ctx ~70072 |

## Procedure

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

## Watch out

1. Count device kernels once. Separate overlapping record_function spans and split generic kernel names by launch site and shape.
2. Check graph-on counts against eager attribution. If a live graph has zero kernels, compare a separate window with DEBUG_CLR_GRAPH_PACKET_CAPTURE=0 and validate coverage before ranking.
