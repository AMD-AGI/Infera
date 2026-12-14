# Kernel profiling overview: where to profile (bench vs live), graph-mode attribution via an eager twin, per-phase split, communication share, and what each ROCm profiler can see — decision guide and index

## Purpose

What this is: the parent node of the `kernel_profiling` task package. It does not report one new profile; it gives
the **method** for profiling a new model's decode (and prefill) at kernel/operator level on ROCm, a **decision guide**
(which tool and profiler answers which question), a **comparison table** of the instruments and of what each can and
cannot see under HIP graphs, and an **index** of the GLM-5.2 profiling instances and decode-bench sweeps written as
child handoffs. Read a child for the full commands and numbers; this page only carries what is needed to choose
between them and to read their results correctly.

Audience: an engineer or an AI agent who must produce, for a NEW model, the ranked kernel/operator table that feeds
operator extraction (handoff:workset-glm52-decode), KernelForge campaigns (handoff:kf-campaign-moe-mxfp4 and siblings)
and GEMM retune (handoff:gemm-retune-decode).

Transferability: [agnostic] for the decision guide, the attribution method (time from graph ON, identity/shapes from
an eager twin, per-launch kernel counting) and the traps; [arch:MTP] for the draft / target-verify / draft-extend
phase split; [arch:DSA|MLA|MoE] for the GLM-5.2 op categories; [specific] for every GLM-5.2 number (priors, not rules).

Takeaway for a new model, in one paragraph: decide first **where** the question lives — kernel cost at a fixed
batch and context belongs to an offline bench (minutes per point, exact shapes, deterministic gates), while "what
does the serving stack spend per step under real load" belongs to the live server (expensive, perturbing, and on
this ROCm stack partly blind inside HIP graphs). In both places, **time comes from graph-ON runs (kernel rows only),
identity and shapes from a graph-OFF (eager) twin at the same batch and context, joined on (phase, kernel name)**;
eager time is never a cost model (verify 1.56x slower eager on GLM-5.2). Before reading any share, **count kernels per
`hipGraphLaunch`**: GLM-5.2 had a whole phase missing from traces in both the offline bench (draft-decode graph) and
the live server (target-verify graph, 0 kernel records for the whole campaign until a teammate profiled with
`DEBUG_CLR_GRAPH_PACKET_CAPTURE=0`, second-hand). Measure the live batch distribution and profile at it, report the
communication share as its own line (it is not a kernel a kernel optimizer can take), and never quote a profiled run
as throughput (-6.6 % on the one live replicate that was scored).

## Tree position

- Parent: none inside this package (top node of `kernel_profiling`); in the PD-AgentX tree it hangs under
  pdx:kernels and uses pdx:tools / pdx:decode-step-anatomy.
- Child handoffs, profiles (`kernel_profile`): handoff:profile-ep8-c256-decode, handoff:profile-pr51-50-54-c256,
  handoff:profile-decode-side-prefill-shapes, handoff:profile-e2e-live-server.
- Child handoffs, sweeps (`decode_bench_sweep`): handoff:sweep-tp4-ep4-dpa, handoff:sweep-tp4-noep-dpa,
  handoff:sweep-tp4-highconc-ep, handoff:sweep-tp8-ep8-vs-ep1, handoff:sweep-isl-300k-fraction-c64,
  handoff:sweep-isl-500k-fraction-c48, handoff:sweep-heterogeneous-isl-batch.
- Sub-items covered inline: decision guide; instrument comparison; ROCm profiler visibility; per-phase split;
  communication share; validity gates.
- Cross-links: `uses -> decode-bench-tools-overview` (tool selection), `feeds -> workset-glm52-decode`,
  `feeds -> gemm-retune-decode`, `feeds -> kf-overlay-integration`.

## How to run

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

## Result

All numbers below are copied from the child handoffs and their sources; status and evidence class per row. GLM-5.2
throughput numbers used simulated MTP acceptance (speed only, never correctness).

### Profiling instances (children)

| child | where / tool | operating point | phase split | communication share | top items | invisible / caveat | status, evidence |
|---|---|---|---|---|---|---|---|
| handoff:profile-ep8-c256-decode | in-process bench, torch.profiler + DeviceTimer, graph ON + OFF twin | TP8 / EP8 / DPA, C=256, ISL 70k / OSL 10k, rank 0, iterations 1384-1394 | target_verify 90.1 %, eagle_draft 6.0 %, eagle_draft_extend 4.0 % | 23.6 % (`ncclDevKernel_Generic_1` 12.8 % + cross-device reduce 8.5 % + allgather 2.3 %) | DSA sparse attention (`main_kernel`) 24.4 %; categories attention 31.0 / comm 23.6 / MoE 14.2 / dense GEMM 8.0 % | GPU-bound: 97.7 % of wall inside DeviceTimer; graph OFF wall +42.3 % with kernel time -2.4 % | info, experiment |
| handoff:profile-pr51-50-54-c256 | same bench, graph ON, ABBA n=3 | TP8 / EP1 / DPA, C=256 | target_verify 91.16 %, draft 4.95 %, draft_extend 3.90 % | cross-device reduce 16.64 % + allgather 2.33 % (RCCL generic gone at EP1) | `main_kernel` 25.18 %; fork PR #51 -0.96 % TPOT (95 % CI [0.49, 1.43] %); #50 ceiling 0.31 %; #54 aborts at capture | requested `flydsl` actually ran TileLang | method, experiment |
| handoff:profile-decode-side-prefill-shapes | ported bench + shape recorder, graph ON time joined with eager shapes | PD decode leg TP4 / attn-DP4 / EP1, B=4/rank, ISL 110K | TARGET_VERIFY 33.1 ms/iter; DRAFT_EXTEND_V2 1.52 ms/iter | RCCL all-gather / reduce-scatter 13.4 % of verify (158 calls) | MoE gemm1 a4w4 20.6 %, sparse-MLA split-K 12.4 %, MoE gemm2 10.0 %, o_proj 8.4 % | draft-decode graph 0 kernels in graph-ON traces; eager verify 1.56x slower | method, experiment |
| handoff:profile-e2e-live-server | live PD server, `/start_profile`, py-spy, probes, boundary timers | 4+4 PD, decode TP4/DPA4 + MTP, C80-C104 | live step p50 50.93 ms: verify <= 42.3, draft 4.12, draft_extend 2.21, idle ~0.86 ms (leader, verify interior invisible); teammate C104 with packet capture off: 55.6 ms step | teammate: comm 8.0 ms (14 %) of a 55.6 ms step (second-hand); DCP4 verify RCCL 17.8 ms of 70.6 ms (25.2 %) | teammate: verify MoE GEMM 17.0 ms (31 %), dense GEMM 8.0, sparse MLA 7.0, indexer 3.6 ms | verify graph 0 records with defaults; profiled replicate -6.6 % (38,935 vs 41,679) | method, mixed |

The operator workset built from these profiles reports communication separately: 13.7 % at bs 4 and 17.1 %
distribution-weighted (handoff:workset-glm52-decode); no kernel definition recovers it.

### Graph-visibility observations (they disagree; keep both)

| where | graph | kernels recorded | setting | evidence |
|---|---|---|---|---|
| model-free probe | 3-kernel graph (linearity / `max_streams` not read off the system; capture engagement unknown), 20 replays | 7 entries per replay set, 15/15 identical (19 of 20 gemm replays counted) | flag unset / 0 / 1, queues 4 | experiment |
| offline bench (EP1 C256; decode-side stack) | target verify, draft_extend | visible | defaults | experiment |
| offline bench | draft decode | 0 (1580 vs 1660 `main_kernel`) | defaults | experiment |
| live server (leader, C80 replicate) | target verify | 0 on all ranks | defaults | experiment |
| live server (teammate 10-30 07:04) | draft / verify / draft_extend | 94 / 0 / 57-58 per step, 40 steps, 4 ranks | defaults | second-hand |
| live server (teammate 10-30 16:40) | target verify | 1,937 per step, 40/40 steps | `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` | second-hand |
| live DCP4 decode (leader) | target verify | 1 of 20 launches carried kernels | defaults | experiment |

Mechanism of the per-graph difference: not established. The teammate's reading (second-hand, citing
ROCm/rocm-systems #13882 / #14586 and a public SGLang-on-ROCm PR that went from 1/127 to 128/128 graph launches with
records): with packet capture on, roctracer emits kernel records for only some replays. Our CLR source read covers only
the flag's parser and the `max_streams_ == 1` precondition. The offline decode-bench README rule "Do not set
`DEBUG_CLR_GRAPH_PACKET_CAPTURE`" was derived from the probe at default queues, where it is not known that capture was
ever engaged (the `max_streams` readout printed nothing), so it does not contradict the teammate's live result so much
as fail to test it; on a new stack, test rather than inherit either.

### Method-level measurements that set the rules

| measurement | value | reference | evidence |
|---|---|---|---|
| eager vs graph ON, TARGET_VERIFY (B=4/rank, ISL 110K) | 51,738.2 vs 33,079.6 us/iter (1.56x); draft glue 2,843.4 vs 36.6 us | same point, eager pair ran concurrently (absolute eager times contaminated) | experiment |
| graph ON vs OFF, C256 EP8 | wall 95.070 vs 135.306 ms (+42.3 %); kernel time 88.779 vs 86.685 ms; host runtime calls 205 vs 5392 per iteration | same accept length | experiment |
| profiled live replicate | 38,935 vs 41,679 tok/s/chip (-6.6 %); prefill trace save stalled PP stages ~45-49 s | unprofiled run of the same config | experiment (gap attribution ~82 % is inference) |
| profiling beside another job | DP all-gather 62,159.6 vs 4,386.1 us/iter (45.3 % vs 8.5 % of verify) | same op alone | experiment |
| window position (C256) | moving context 70,072 -> 75,000 moved only the DSA logits kernel (+7.0 %); kernel sum +0.35 % | short vs mid window | experiment |
| trace parser validation | 23.57 vs 23.58 ms/step (step breakdown vs GPU-annotation cross-check) | local trace | experiment |

### Decode-bench sweeps (children; throughput-level, not kernel-level)

| child | question | headline | status |
|---|---|---|---|
| handoff:sweep-tp4-ep4-dpa | TP4/EP4: DP attention off vs on, C 4-24 | DPA off -14.57 % TPOT at C4 -> +2.90 % at C24 | info |
| handoff:sweep-tp4-noep-dpa | TP4/DPA: EP1 vs same-node EP4, C 4-48 | EP1 -13.32 % at C4 (6.2456 ms) | kept |
| handoff:sweep-tp4-highconc-ep | TP4/DPA EP off vs on at C 64/96/128, C >= 160 feasibility | EP off faster 6/6 pairs (-0.490 .. -2.547 %) | info |
| handoff:sweep-tp8-ep8-vs-ep1 | TP8/DPA EP8 vs EP1, C 48-320 | EP1 faster at 9/10 points (-12.62 % at C48 -> -1.17 % at C320) | open |
| handoff:sweep-isl-300k-fraction-c64 | share of 300K-ISL requests at C64 | 0 % -> 100 %: 11.9839 -> 12.7757 ms (+6.61 %) | open |
| handoff:sweep-isl-500k-fraction-c48 | share of 500K-ISL requests at C48 | 0 % -> 100 %: 10.4832 -> 11.6401 ms (+11.04 %) | info |
| handoff:sweep-heterogeneous-isl-batch | ragged ISL batches in the bench (feature + verification) | accept gate bit-equal between ragged and uniform | kept |

Sweep design rules carried by all of them: shuffled point order (ascending order makes drift collinear with the
effect), deterministic accept gate per point, same-node pairs for small contrasts, noise floor ~0.2 % within a node.

## Environment

Placeholder form; full per-child environments are in each child's `items/env/`.

| item | value |
|---|---|
| hardware | 8x AMD MI355X (gfx950, 288 GiB HBM) per node; <decode-node>, <prefill-node>, <bench-node> |
| model | GLM-5.2 MXFP4 at `${MODEL_DIR}` (MoE 257 experts top-8 + 1 fused shared, DSA sparse MLA, MTP/EAGLE draft) |
| engine | `${IMAGE}` = SGLang-based ROCm images (commit 402df1e1 for the offline bench; v0.5.19 / v0.5.21 / v0.5.22-based images + local patches for the live server) |
| ROCm / torch | ROCm 7.2.0 (`libamdhip64.so` 7.2), torch 2.9.1+rocm7.2.0, Kineto via roctracer; rocprofiler-sdk / rocprofv3 1.1.0; `rocpd` and `roctx` Python packages present outside the venv path |
| profilers | torch.profiler (direct in the bench; SGLang `/start_profile` on the server), SGLang DeviceTimer, py-spy, ROCm debug agent |
| acceptance | simulated (`SGLANG_SIMULATE_ACC_LEN` 3.61 or 2.99) in all perf and profile runs |

## Watch out

1. **A whole phase can be missing from a trace with no error** (offline draft decode, live target verify, DCP4
   verify 1 of 20). Count kernels per `hipGraphLaunch` before reading any GPU-busy % or share.
2. **Eager timing is not graph timing** (verify 1.56x; graph OFF wall +42.3 % at C256). Eager is for identity and
   shapes only, at the same (B, context) as the graph-ON run.
3. **Annotation rows double-count**; rank with device-kernel rows only.
4. **Generic kernel names are aggregates** (TileLang `main_kernel`, `ncclDevKernel_Generic_1`); decompose by launch
   signature before categorizing — here it flipped "communication is largest" to "attention is largest".
5. **Regex bucketing misattributes** (teammate: `coop_topk_kernel` -> MoE via `topk_`, `fp8_mqa_logits` ->
   sampling); print the uncategorized and the top kernels of each bucket.
6. **ROCm late end timestamps** can fake stalls (teammate: a 64 KB HtoD "200 ms"); clip each kernel end to the next
   op on the same stream; check one stream's kernel sum <= window.
7. **Collective time is waiting time on pipeline stages** and is the first thing contamination inflates; profile
   alone on the node (`rocm-smi --showpids`; orphaned `docker exec` processes count as tenants).
8. **Operating point**: an offline table at B=4/rank is not the live decode at ~10-12/rank; a workset assumed ~9/rank
   where a later stack served 4.6-5.4/rank. Re-take the table at the measured live batch.
9. **Profiling perturbs**: a profiled live run is void as a score; profiler stop in one PP stage stalls the pipeline.
10. **Debug tooling in perf runs**: ROCm debug agent aborted a prefill scheduler on amdgpu 6.16; inherited
    `NCCL_DEBUG=INFO` flooded capture; `rocprofv3 --attach` wrote nothing; check output files exist.
11. **A requested backend is not the backend that ran**; prove activation (engagement/decline lines, kernel histogram)
    before attributing a delta.
12. **`DEBUG_CLR_GRAPH_PACKET_CAPTURE=TRUE` disables** packet capture (case-sensitive parse); set it before process
    start; it changes launch cost, so collection-only.

## Open directions

- **Not obtained on the leader's stack**: a graph-ON, production-batch kernel table of the live verify graph; the
  teammate's packet-capture-off trace (C104) is the only one and is second-hand, not re-derived, and its perturbation
  was not A/B'd (teammate: low-load step 30.3 ms "consistent with the model", not a controlled comparison).
- **Mechanism of graph invisibility not established**. Cheap analysis first: read `GraphExec::Init` / `Run` in the
  CLR tag that ships with the image (`hip_graph_internal.cpp`, packet capture under `max_streams_ == 1`), read
  ROCm/rocm-systems #13882 / #14586 and sgl-project/sglang #31545 (kernels deferred past the last step marker;
  `gh issue view 31545 -R sgl-project/sglang`, `gh search issues "GRAPH_PACKET_CAPTURE" --owner ROCm`), then one run
  with `AMD_LOG_LEVEL=4 AMD_LOG_MASK=0x4000` to read `max_streams` per graph — first make the line appear at all (it
  printed nothing on our probe at queues 4 and 1; check the log mask / level against the CLR source of the image). If
  the invisible graph is the linear one, the flag result is explained and the experiment set is decided. Also unrun:
  the probe cell `DEBUG_HIP_FORCE_GRAPH_QUEUES=1` + capture on (forces a linear graph), the one cell that exercises
  packet capture on a model-free graph.
- **rocprofv3 under graph replay** on ROCm 7.2 is unknown (attach wrote nothing once); a non-attach launch
  (`DEBUG_CLR_GRAPH_PACKET_CAPTURE=0 rocprofv3 --kernel-trace -- <bench>`, collection-only) on the offline bench is the
  cheap test and an independent cross-check of the torch ranking. Keep the `=0`: rocprofiler-sdk 1.1.0 kernel tracing
  SIGSEGVs HIP graph replays on ROCm 7.2.0 with packet capture on (ROCm/rocm-systems#14586, issue read).
- **Batch sweep at graph ON** (bs 8/10/12/14 on the PD decode leg) was planned and never run; on a new model, run
  the support points of the measured live batch distribution instead of one point.
- **Unexplained gaps**: kernel sum vs DeviceTimer (4.9 %); 48.62 ms non-kernel time in graph OFF; ~9 ms/step
  cross-stream GPU-idle gap on a fresh v0.5.21 stack (env levers prepared, never run); host `.item()` / sequence-
  length syncs (0.86 ms/step idle and up to 65-76 % of the decode main thread in py-spy) never fixed.
- **Flip conditions for a new model**: a decode that is host-bound (outside-bracket time large) makes kernel tables
  secondary — read py-spy and the idle gaps first; a model without MTP has one graph per step (simpler split); a
  model whose attention grows with context needs the window at the mean context (on GLM-5.2 only the DSA logits
  kernel tracked context in 70k-80k).
- **Structural alternatives if live profiling stays blind**: per-op micro-bench calibrated to a graph full-step
  time (handoff:tool-perop-microbench), or log-only step models plus offline tables at the live batch.

## Related

- Profiles: handoff:profile-ep8-c256-decode, handoff:profile-pr51-50-54-c256,
  handoff:profile-decode-side-prefill-shapes, handoff:profile-e2e-live-server
- Sweeps: handoff:sweep-tp4-ep4-dpa, handoff:sweep-tp4-noep-dpa, handoff:sweep-tp4-highconc-ep,
  handoff:sweep-tp8-ep8-vs-ep1, handoff:sweep-isl-300k-fraction-c64, handoff:sweep-isl-500k-fraction-c48,
  handoff:sweep-heterogeneous-isl-batch
- Tools: handoff:decode-bench-tools-overview, handoff:tool-inprocess-step-bench, handoff:tool-fake-input-decode,
  handoff:tool-perop-microbench
- Downstream: handoff:workset-glm52-decode, handoff:kf-overlay-integration, handoff:kf-campaign-moe-mxfp4,
  handoff:kf-campaign-sparse-mla, handoff:kf-campaign-indexer, handoff:gemm-retune-decode,
  handoff:gemm-retune-prefill-bucketed
- PD-AgentX: pdx:kernels, pdx:tools, pdx:decode-step-anatomy, pdx:analysis-toolkit, pdx:bottleneck-localization,
  pdx:measurement-discipline, pdx:dcp-step-levers, pdx:kf-decode-overlay, pdx:aiter-gemm-retune

## Sources

- Research groups T4 (profiling instances), T8 (e2e profiling methods), T3 (in-process decode bench) notes and atoms,
  2026-11-02.
- Decode-profiling pack-up (2026-09-15): research note on the ROCm 7.2 / torch 2.9.1 profiling environment (CLR source
  read at tag rocm-7.2.0: flag parser, packet-capture preconditions, tooling comparison), graph-visibility probe
  results, top-10 analysis (graph ON vs OFF).
- PR #51/#50/#54 evaluation pack-up (2026-09-15); EP8-vs-EP1 and TP4 EP1-vs-EP4 root reports (2026-09-15).
- Decode-side prefill-shapes pack-up (2026-10-08) and its phase-2 workset handoff (2026-10-15).
- Live-server analysis of the llr7r replicate (2026-10-24; llr7 = the 41,679 reference config of the 4+4 reproduction
  kit) and the llr18 / llr19 diagnostic scripts; DCP4 load-triggered profile tools (2026-10-21).
- A teammate's prefill-optimization notes, 10-30 sections (packet-capture-off decode profile, per-launch kernel
  counts, communication microbenchmark) — second-hand.
- Child handoffs listed in Related (numbers cross-checked against them).

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `MIGRATION.md` (private cross-package symlink replaced with the published Forge reference).
- `current_forge.sh` (private cross-package symlink replaced with the published Forge reference).
