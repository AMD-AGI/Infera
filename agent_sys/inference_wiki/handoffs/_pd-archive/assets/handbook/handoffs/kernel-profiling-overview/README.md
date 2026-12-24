# Kernel profiling overview: where to profile (bench vs live), graph-mode attribution via an eager twin, per-phase split, communication share, and what each ROCm profiler can see — decision guide and index

Completed diagnostic/reproduction procedure and selected observed outputs.

What this is: the parent node of the `kernel_profiling` task package. It does not report one new profile; it gives the **method** for profiling a new model's decode (and prefill) at kernel/operator level on ROCm, a **decision guide** (which tool and profiler answers which question), a **comparison table** of the instruments and of what each can and cannot see under HIP graphs, and an **index** of the GLM-5.2 profiling instances and decode-bench sweeps written as child handoffs. Read a child for the full commands and numbers; this page only carries what is needed to choose between them and to read their results correctly.

Audience: an engineer or an AI agent who must produce, for a NEW model, the ranked kernel/operator table that feeds operator extraction (handoff:workset-glm52-decode), KernelForge campaigns (handoff:kf-campaign-moe-mxfp4 and siblings) and GEMM retune (handoff:gemm-retune-decode).

Transferability: [agnostic] for the decision guide, the attribution method (time from graph ON, identity/shapes from an eager twin, per-launch kernel counting) and the traps; [arch:MTP] for the draft / target-verify / draft-extend phase split; [arch:DSA|MLA|MoE] for the GLM-5.2 op categories; [specific] for every GLM-5.2 number (priors, not rules).

## Source and conditions

Original recorded handoff: `kernel-profiling-overview`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| eager vs graph-ON verify | 51,738.2 us/iter | 33,079.6 us/iter |
| graph OFF vs ON wall, C256 EP8 | 135.306 ms | 95.070 ms |
| profiling beside another job: DP all-gather | 62,159.6 us/iter | 4,386.1 us/iter alone |
| packet capture off, live verify kernels per step (teammate) | 1,937 (40/40 steps) | 0 with defaults |

## Procedure

The commands with placeholders are in `items/command` (a decision-guide script: cheap reads, visibility checks, the
graph-ON / eager-twin pair, the live window). The traps are in `items/watchout`.

### 1. Where to profile: question -> instrument

| question you have | where | instrument (child with the recipe) | why there |
|---|---|---|---|
| Which PD stage binds (prefill, transfer, decode)? | live, logs only | scheduler log lines, `/metrics`, node probes (handoff:profile-e2e-live-server L0-L2; pdx:bottleneck-localization) | free; no kernel trace answers this |
| What is the fixed vs per-request part of the live decode step? | live, logs only | fit step = fixed + slope x busiest-DP-rank running from decode log lines (teammate fit: 25.8 ms + 1.09 ms x running, second-hand) | tells you how much a kernel profile has to explain before you pay for one |
| Which kernels/ops cost what at batch B and context L, with exact shapes? | offline in-process bench | `profile_decode.py --profile` graph ON + eager twin (handoff:tool-inprocess-step-bench, handoff:profile-ep8-c256-decode, handoff:profile-decode-side-prefill-shapes) | ~6 min per point (warm cache), deterministic accept gate, one fixed batch |
| Per-operator cost in isolation, one layer kind at a time, export to a kernel tool | offline per-op micro-bench (teammate's, second-hand) | handoff:tool-perop-microbench | module-level replay; uses eager hooks, not the serving graphs |
| Does a candidate kernel PR / backend change help, and can it? | offline bench, A/B | handoff:profile-pr51-50-54-c256 (activation gate + ceiling + ABBA n=3) | sub-1 % deltas need the noise floor and the reachable ceiling |
| How does step cost scale with C, layout, ISL mix? | offline bench sweeps | the seven sweep children (table in Result) | throughput-level, not kernel-level |
| What does the real serving stack spend per step under load (scheduler, graphs, MTP, comm)? | live server, collection-only run | SGLang `POST /start_profile` window (handoff:profile-e2e-live-server) | the only place host syncs, idle gaps and real batch mix show |
| Serving-stack decode capacity at exact ISL/OSL/C without prefill noise | fake-input decode server | handoff:tool-fake-input-decode | real scheduler + graphs; never kernel-profiled in our work |
| Which GEMM shapes fall back to untuned configs at the operating point? | live log grep | aiter `not found tuned config` harvest (handoff:gemm-retune-decode, handoff:gemm-retune-prefill-bucketed) | a log is already a shape profile |
| Which kernel actually ran (backend, overlay)? | logs of the profiled run | backend engagement / decline lines, graph replay counters (handoff:kf-overlay-integration) | a flag accepted is not a backend that ran |

Rule of thumb from the GLM-5.2 work: localize with cheap counters first, then instrument a boundary, then pay for a
trace; take kernel targets from an offline graph-ON table only after checking that its batch matches the live batch
distribution (see "Operating point" in Watch out).

### 2. Instruments compared

| | fake-input decode server | per-op micro-bench (teammate) | in-process step bench (ours) | live PD server |
|---|---|---|---|---|
| child | handoff:tool-fake-input-decode | handoff:tool-perop-microbench | handoff:tool-inprocess-step-bench | handoff:profile-e2e-live-server |
| runs | real HTTP server, scheduler, graphs, MTP; no prefill, fake KV transfer | SGLang `ModelRunner`, module hooks, each module replayed in its own graph | `TpModelWorker` + `EAGLEWorkerV2`, fixed `ScheduleBatch`, server-identical graphs | the deployment |
| KV / acceptance | zero KV pages; simulated acceptance | fake state per model; simulated acceptance | physical random KV + DSA index keys; simulated acceptance; bit-exact accept gate | real KV; simulated acceptance in perf runs |
| profiler used in our work | none (never kernel-profiled) | Kineto top kernels calibrated to graph time (teammate) | torch.profiler window + DeviceTimer + capture inventory + shape recorder | SGLang `/start_profile` (torch/kineto), py-spy, probes, boundary timers |
| time ranking | no | per module (roll-up vs full forward) | yes, graph ON, kernel rows | yes, but graph-interior visibility varies (section 3) |
| shapes | no | yes (recorded real inputs) | yes, eager twin + shape recorder | no (graph ON has no CPU-op layer) |
| per-phase split | no | decode vs prefill chunk | DeviceTimer per runner; trace spans in eager | per `hipGraphLaunch` (draft / verify / draft_extend) |
| cost per point | minutes | minutes | ~6 min warm (cold capture 823.9 s vs 62.2 s warm, TP4 C4) | a full PD run; perturbs the score |
| blind to | kernels | scheduler, real graph mix, MTP coupling | scheduler, transfer, real batch/ISL mix, host syncs of the server path | graph interiors unless the visibility check passes; shapes |

### 3. What each profiler can and cannot see on ROCm (ROCm 7.2.0, torch 2.9.1+rocm7.2.0)

| mechanism | sees under HIP-graph replay | does not see / caveat | evidence |
|---|---|---|---|
| torch.profiler (Kineto via roctracer on this build) — per-kernel rows | per-kernel GPU time inside replayed graphs in a model-free 3-kernel probe (graph 7 entries vs eager 9, 15/15 runs identical, `DEBUG_HIP_FORCE_GRAPH_QUEUES` default 4) and in the offline bench for verify + draft_extend | **whole graphs can be missing in real stacks**: offline draft-decode graph (1580 vs 1660 `main_kernel`), live target-verify graph (0 kernels per step; per-step counts draft 94 / verify 0 / draft_extend 57-58 in the teammate's 10-30 trace), DCP4 live verify 1 of 20 launches. Whether the probe graph ever took the packet-capture path is unknown (next rows), so the probe does not show that packet capture is harmless | experiment (probe, bench, live traces; teammate trace second-hand) |
| same, CPU-op layer (`record_shapes`, `with_stack`, `step[...]` spans) | nothing inside a replayed graph: graph ON has 0/1580 `main_kernel` events with `grid`; kernels share the `hipGraphLaunch` correlation | use eager for `Input Dims`, grid and call stacks; `with_stack` trace 16.7 MB for 2 iterations vs 7.96 MB for 10 without it | experiment |
| `record_function` / annotation rows | appear as device rows that overlap their kernels | double count (`step[TARGET_VERIFY bs=32]` ranked first at 838.93 ms); rank with `top_by_self_device_time_device_kernels_only` | experiment |
| SGLang `DeviceTimer` (CUDA events around each forward/replay) | phase time under graph ON, whole run, graph-safe | category labels change with graph mode (graph-OFF `decode` = the draft runner's 4 eager forwards); not attached by default outside the Scheduler | experiment + code read |
| `--enable-profile-cuda-graph` capture inventory | kernel identity/shapes at capture | timings at capture are not performance data; writes a pickle into CWD | experiment |
| `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` (set before process start) | made the live verify graph visible: 1,937 kernels per step, 40/40 steps (teammate, C104) | raises per-graph-kernel launch cost (~1.7 -> 2.7 us, ROCm issue #14586 as cited by the teammate); collection-only; no A/B of its perturbation; `=TRUE` (uppercase) parses as disabled (`flags.cpp:174`, atoi) | second-hand experiment + code read of the parser |
| CLR packet-capture preconditions (code read, CLR tag rocm-7.2.0; flag default `true`) | packet capture engages only when the graph has `max_streams_ == 1` (linear, single stream) on one device; branchy or multi-device graphs take the per-node path regardless of the flag | which graphs were linear was never read off the system. The source-documented readout (`AMD_LOG_LEVEL=4 AMD_LOG_MASK=0x4000 ... grep "GraphExec::Run max_streams"`, a `LOG_DEBUG` line in `GraphExec::Run`) was tried on the probe at `DEBUG_HIP_FORCE_GRAPH_QUEUES=4` and `=1` and **emitted no line**: the readout itself is unverified on this build. A hint that the probe graph was not linear (capture never engaged): `QUEUES=1 CAPTURE=0` counted 20/20 gemm replays vs 19/20 at `QUEUES=4` (n=3, GPU not quiet, not a result) | code read; readout attempt (empty); link to the invisible-graph pattern is a hypothesis |
| `rocprofv3` 1.1.0 (`--kernel-trace`, attach mode) | intended zero-code cross-check | live attach to decode schedulers reported success and wrote nothing (one attempt); 1.1.0 has no `--hip-graph-trace` | experiment (one attempt) + binary `--help` |
| `AMD_SERIALIZE_KERNEL=3`, `HIP_LAUNCH_BLOCKING=1` | fault localisation | serialize dispatch: a different workload, never for ranking | doc + practice |
| eager decode in the live server (`--disable-decode-cuda-graph`) | would show everything | crashed at start-up on the KF / top-k path (`topk.hip:184`), eager diagnostic path rotted | experiment |
| py-spy dump / record (sidecar with SYS_PTRACE) | host threads: syncs, `.item()`, serialized workers | no GPU time | experiment |

### 4. Procedure for a new model (ordered; each step names the cheap analysis before the GPU run)

1. **Pin the operating point from the live deployment** (server-info JSON: layout, spec config, KV dtype/page,
   backends, captured graph batch list) and **measure the live per-DP-rank batch and context distribution** at the
   target concurrency from the decode log. Without this the offline profile is taken at the wrong batch (GLM-5.2:
   offline B=4/rank vs live ~10-12/rank on the 4+4 C96-C104 stack; a later C56 same-node stack ran 4.6-5.4/rank
   while the workset assumed ~9).
2. **Fit the step model from logs** (step = fixed + slope x busiest-rank running) so you know the target the kernel
   table must explain; compare kernel-time sum to step time later.
3. **Visibility check at bring-up, before choosing targets**: (a) the model-free graph probe (seconds, 1 GPU);
   (b) on the real stack, one short collection-only window, then count kernels per `hipGraphLaunch` for every graph
   (draft / verify / draft_extend) — expected roughly one kernel per graph node per replay; (c) if any graph shows 0,
   retry with `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` in a collection-only run (the teammate's fix, second-hand), and try
   the `max_streams` CLR debug-log readout to learn which graphs are linear (it printed nothing on our probe; confirm
   the line appears on a known graph before trusting its absence). Record which path works; the GLM-5.2 leader never obtained the live verify interior (torch profiler 0
   records, eager crash, rocprofv3 attach empty).
4. **Time ranking in graph ON** (offline bench: window of 5-10 measured iterations at the run's mean context, rank 0,
   `--profile-start-step` mid-run; live: 40 decode steps). Rank device-kernel rows only; check
   `graph_execution_counts == steps` (a renamed replay gate once made "graph ON" run eager: 0/0/0 replays).
5. **Identity and shapes from the eager twin** at the same (B, context) in the same container, back to back:
   graph-OFF trace (`Input Dims`, grid, launching op), `--shape-capture-step` for Triton/TileLang launches that bypass
   the dispatcher, `--profile-with-stack` (2 iterations) for generic names (`main_kernel` = two sparse-MLA launches per
   DSA layer). Join on (phase, kernel name). Never take time from eager.
6. **Per-phase split**: MTP decode = draft / target_verify / draft_extend (one `hipGraphLaunch` each per step on the
   live stack; DeviceTimer per runner offline); prefill = per PP stage with per-stage busy vs idle-before-step.
   Phase that is missing in the trace: take it from DeviceTimer or the eager twin, and say so.
7. **Communication share as its own line**: sum RCCL / custom all-reduce / all-gather / reduce-scatter kernels per
   step; check contamination (profile alone on the node) and, on pipeline stages, that collective time is not waiting
   for the peer. If a collective ranks high, microbenchmark the alternatives at the trace's row counts before code.
8. **Ceilings and targets**: for each candidate op, calls/iteration x (old - new us/call) scaled by the phase share
   of the live step; a change whose reachable share is below the noise floor is not testable e2e (fork PR #50 of
   the team's GLM-5.2 SGLang fork, head `58caad9b69`, not sgl-project/sglang: ceiling 0.31 % of device time). Hand the ranked, shaped table to operator extraction / KF / GEMM retune.
9. **Gates on every profiled run** (offline): realized accept length and verify iterations equal to the bit-exact
   gate value, graph replay counters, resolved flags read back from the run's config, `is_performance_measurement:
   false`. Live: the profiled run is void as a score; take scores from an unprofiled replicate.

### 5. Decision rules

- Trust a share only if every graph of the step has a plausible kernel count and the kernel-time sum is close to the
  measured step or DeviceTimer bracket (GLM-5.2 offline: 887.8 ms kernel sum vs 933.2 ms DeviceTimer window, 4.9 %
  gap left unexplained).
- Trust a kernel-level A/B only with an activation proof (engagement lines, kernel histogram change) and a ceiling
  above the noise floor (~0.2 % within a node, up to ~1.0 % between nodes on the offline bench).
- Prefer an offline graph-ON table at the **live batch** over a live trace with an invisible phase; prefer a live
  trace with all graphs visible over any offline table.

## Watch out

1. Operating point. Derive a batch histogram per rank from live logs. An offline rank at B4 can miss the kernels used by a live rank at B10–12.
2. Count target and draft replays, then inspect graph launch correlations. Use eager traces to recover missing shapes and graph runs for timing. Rank device kernels without overlapping annotation rows.
3. Check delayed timestamps against the next operation on the same stream. Keep profiler and uninstrumented score windows separate.
