# Kernel profiling and optimization for a new model: decode bench tools -> profile -> operator workset -> KernelForge -> end to end

Kernel skill discovery and composition: [primary Forge skill and external AKLR KB](../../../../../forge-migration.md).
Use `agent-sys-kernel-forge` for new runs; historical tables retain original revisions.

Load this reference when step 5 of the tuning flow (`references/tuning-flow.md`) says the **decode step or the prefill
compute** binds (GPU ~95-100 % busy inside the forward while the other legs have slack), or when a new model needs a
kernel-level picture before any PD tuning. It gives the end-to-end method in five stages, each with decision rules,
traps and the GLM-5.2 numbers that set them:

1. choose and build decode bench / profiling tools (three families);
2. profile (offline bench and live server; graph-mode attribution, per-phase split, communication share, what ROCm
   profilers can and cannot see);
3. extract an operator workset (8-step recipe, live batch model, references and tolerances);
4. optimize one operator with KernelForge (KF) and bring it back (correctness / perf evidence, overlay integration,
   engagement audit, one-variable e2e A/B);
5. decide, record and upstream.

GEMM retune is the cheap kernel-level step that runs **before** all of this on any new model (one log grep); it has its
own reference: `references/gemm-retune.md`.

The method is **[agnostic]** (any engine with captured CUDA/HIP graphs; any model whose step is dominated by a few
operators). Kernel names, gates and numbers are **[arch:MoE|MLA|DSA|MTP]** and **[specific]** to GLM-5.2-MXFP4 on
MI355X (gfx950, ROCm 7.2.0, torch 2.9.1+rocm7.2.0) with SGLang v0.5.19 / v0.5.21 / v0.5.22-based images. All
throughput, TPOT and step numbers use **simulated MTP acceptance** (`SGLANG_SIMULATE_ACC_LEN` 3.61 or 2.99): speed
only, never correctness (`handoff:sim-acceptance-waiver`).

Citation convention. `handoff:<id>` with a PD-AgentX id = `<handbook>/handoffs/<id>/` (published as `pdx-<id>`).
`handoff:<id>` with a **kernel-level example id** (the 26 ids in `references/knowledge-map.md` section 4, e.g.
`handoff:workset-glm52-decode`) = a kbk example handoff, published in the team knowledge repo as `kbk-<id>`
(`<publisher>/draft/handoffs/kbk-<id>/content/`) and shipped inside its task package at
`$AGENT_SYS_TASK_PACKAGE/assets/examples/<id>/`. The two id sets do not overlap. The kernel-level task briefs and
the kbk READMEs write PD-AgentX ids as `pdx:<id>` (same target as `handoff:<id>` here). "Teammate" results are
second-hand.

---

## 0. The pipeline at a glance

| stage | question | output (handoff kind) | task package | GLM-5.2 examples | exit criterion |
|---|---|---|---|---|---|
| 0 GEMM harvest | which GEMMs fall back to untuned defaults at the operating point? | `gemm_tuned_configs` | `gemm_retune` | `handoff:gemm-retune-decode`, `handoff:gemm-retune-prefill-bucketed` | fallback count per leg known; retune done or skipped with numbers (`references/gemm-retune.md`) |
| 1 tools | which tool answers my question at what fidelity, and does it agree with the real server? | `decode_bench_tool` | `decode_bench_tool_build` | `handoff:decode-bench-tools-overview` (parent), `handoff:tool-fake-input-decode`, `handoff:tool-perop-microbench`, `handoff:tool-inprocess-step-bench` | tool runs at the deployment's topology; calibrated against an outer tool at >= 3 batch sizes; determinism gate in place |
| 2 profile | which kernels / ops cost what, per phase, at the live batch and context? | `kernel_profile`, `decode_bench_sweep` | `kernel_profiling` | `handoff:kernel-profiling-overview` (parent), 4 profiles, 7 sweeps | every graph of the step has a plausible kernel count; kernel sum close to the step bracket; ranked table with shapes |
| 3 workset | which operators, with which shapes and weights, form the work a kernel optimizer should do? | `operator_workset` | `operator_workset_extraction` | `handoff:workset-glm52-decode` | definitions + workloads + blobs + weights from the LIVE batch distribution; reference == production proven |
| 4 KF + integrate | is a faster kernel available, and does the deployment's step get faster with it? | `kernel_campaign_result` | `kf_kernel_optimization` | `handoff:kf-overlay-integration` (parent), six `handoff:kf-campaign-*` | kept only if the live step p50 and the score move beyond the noise band with engagement proven |

The PD-level view of the same work: `handoff:kernels` (area overview), `handoff:decode-step-anatomy`,
`handoff:kf-decode-overlay`, `handoff:aiter-gemm-retune`.

### Entry conditions (check before stage 1)

| check | how | if it fails |
|---|---|---|
| the leg is step-bound | decode GPU ~100 % busy, step time sets TPOT, prealloc / transfer queues not the limiter (`references/bottleneck-diagnosis.md`, `handoff:bottleneck-localization`) | kernel work cannot raise a closed-loop score; work on the binding stage |
| a step model exists | fit step = fixed + slope x busiest-DP-rank running from the decode log (teammate fit on one whole-hour decode log: 25.8 ms + 1.09 ms x busiest-rank running, corr 0.943, second-hand) | you will not know how much a kernel table has to explain |
| the live operating point is pinned | `/get_server_info` (layout, spec config, KV dtype / page, backends, captured graph batch list) and the per-rank batch histogram at the target concurrency (`handoff:workset-glm52-decode` `items/codes/live_batch_hist.py`) | every offline number below is at the wrong batch |
| GEMM fallbacks harvested | `grep -c "not found tuned config"` (a16w16) and `grep -c "using 2stage default"` (fused MoE) on both legs' logs (the fused-MoE line exists only in older aiter builds; at aiter 5ce8f6218 the string is absent and a fused-MoE miss is silent (`aiter/fused_moe.py:1847-1880`, code read): compare the served keys with `tuned_fmoe.csv`, or set `AITER_ONLINE_TUNE=1` in a collection-only pass, which tunes misses online) | free to do; see `references/gemm-retune.md` |

---

## 1. Choose and build decode bench tools

Three tool families sit at three depths of the same SGLang stack (`handoff:decode-bench-tools-overview`):

| depth | tool | question it answers | example |
|---|---|---|---|
| outermost: whole serving stack, no prefill | **fake-input decode server** (`--disaggregation-transfer-backend fake` on the decode server + client `sglang.benchmark.serving --fake-prefill`) | decode throughput / TPOT of the real decode server at an exactly controlled ISL / OSL / concurrency; does the batch fit? | `handoff:tool-fake-input-decode` |
| innermost: one module at a time | **per-operator micro-bench** (a teammate's, AKLR (formerly SIKL) repo; second-hand, code read only) | where inside a layer the step goes, per operator, weights read cold; which shapes a kernel author gets | `handoff:tool-perop-microbench` |
| middle: whole engine step, no scheduler | **in-process whole-step bench** (ours; `TpModelWorker` + `EAGLEWorkerV2`, synthetic KV, simulated acceptance) | cost of one full speculative iteration (draft -> target verify -> draft extend) at batch C and context L; which kernels make it up | `handoff:tool-inprocess-step-bench` |

Tools 1 and 3 measure decode only; tool 2 has a per-chunk prefill micro-bench (`profile_prefill.py`, second-hand, never
run by us). None measures KV transfer, TTFT or output correctness; the live PD server is the ground truth for those and
the final judge of any lever.

### 1.1 Comparison (values from the three child handoffs; "2nd" = teammate's records)

| aspect | fake-input decode server | per-op micro-bench (2nd) | in-process step bench |
|---|---|---|---|
| real | scheduler, admission, retraction, CUDA graphs, EAGLE/MTP, kernels, collectives, DP dispatch, KV capacity | weights (real by default), kernels, collectives, module inputs recorded from one real forward | weights (non-dummy asserted), MoE routing, kernels and backend selection, draft / verify / draft-extend, graph capture and replay |
| synthetic | KV contents (allocated, never written); handoff output token / hidden state / draft probs / index metadata zero or `None`; simulated acceptance | KV bytes random; DSA index keys random; MoE routing a seeded uniform draw; MTP simulated (GLM-5.2 port only) | prefix KV random finite FP8; index keys random; acceptance one broadcast scalar per iteration; fixed batch; one-token bootstrap |
| topologies | TP, EP, DP attention (with a DPA+MTP fix); DCP > 1 rejected; radix forced off | TP, DP attention, EP; a Kimi-K3 port at TP8+DCP8 (2nd) | single node TP / EP / DP attention; asserts PP = CP = DCP = MoE-DP = 1 |
| cost per point | one server bring-up per (topology, C); a C256 / OSL 10000 round ~6 min start-up + ~6 min benchmark; cold JIT can exceed 30 min | one model load per point | ~6 min warm; TP4 C4 cold capture 823.9 s vs 62.2 s warm |
| profiler visibility | never kernel-profiled; server log gives backend engage / decline lines, `#running-req`, retractions | per-op graph timing by construction; Kineto breakdown calibrated to graph ms | torch.profiler window graph ON and OFF, `DeviceTimer` per runner, capture-time kernel inventory |
| shape export | none | `AKLR_EXPORT=1` definitions per op (Python dispatch counts, not time weights) | opt-in shape capture + eager window (fed the GLM-5.2 workset; the shipped bench copy has neither: shape capture ships in `handoff:profile-decode-side-prefill-shapes`, the eager window nowhere, see section 3.1 step 5) |
| what changes per new model | the fake-only fixes for every field the fake handoff leaves empty that the decode path consumes (GLM-5.2: three DSA / MTP patches) | one `<model>/model_bench.py` (layer kinds, op tree, ambient state, fake state, memory) | `server_cli` defaults, KV fill + layout check, worker construction order, DP / graph-gate field names, graph-counter targets, draft bootstrap fields |

### 1.2 Question -> tool

| you want | first choice | then |
|---|---|---|
| decode capacity (C x (ISL + OSL) fits? retractions, DP-rank balance) | fake-input server | compute per-rank KV need first (`handoff:decode-kv-capacity`) |
| serving-stack decode throughput / TPOT at fixed ISL / OSL / C | fake-input server | confirm any lever on the real PD stack |
| step-time curve over C, ISL, ISL mix, EP on/off, many points cheaply | in-process bench | gate every point on the determinism constants; shuffle sweep order |
| which kernels make up the step in graph mode | in-process bench `--profile` (graph ON + graph-OFF twin) | section 2 |
| per-operator cost in a layer, cold weights, shapes for a kernel author | per-op micro-bench, or the in-process bench's shape capture + the workset pipeline | weight shapes by the live batch distribution (section 3) |
| does a kernel PR / backend change move the step | in-process bench, ABBA pairs | `handoff:profile-pr51-50-54-c256` |
| prefill chunk cost per op at a given ISL / prefix-cache hit | per-op micro-bench `profile_prefill.py` (2nd) | live `/start_profile` prefill window (20-30 steps) per PP stage |
| TTFT, KV transfer, HiCache, prefix reuse, DCP decode, PP, multi-node | live PD server | `handoff:profile-e2e-live-server` |
| correctness | none of the three | real-acceptance gate on the live stack (`references/correctness.md`) |

Choosing for a new model: speculative decoding needs whole-iteration cost (fake server or in-process bench;
multiplying plain-decode throughput by the acceptance length was rejected); value-dependent ops (sparse top-k, learned
routing) need real weights in every tool (dummy weights moved the per-op bench's indexer share 24.1 % -> 9.5 % at ISL
100k, 2nd); hybrid / position-dependent layers need per-depth timing; heavy cross-module fusion empties per-op rows;
a DCP / PP / multi-node decode leg is covered by none of our tools (live server only, or extend the in-process bench's
topology assert). Sequence the record supports (an inference, not a measured optimum): intake -> cheap code analysis
per tool -> fake-server bring-up for capacity and a short C sweep with a backend-engagement grep -> in-process bench
port, calibrated against the fake server at >= 3 batch sizes -> sweeps and profiles -> per-op shapes -> every kept
lever confirmed on the live PD stack.

### 1.3 Equivalence checks (do them before trusting any tool delta)

| check | GLM-5.2 evidence | rule |
|---|---|---|
| inner tool vs outer tool at the same shape | in-process bench vs fake server, TP4 / EP4, DPA off, ISL 70000 / OSL 10000: mean TPOT within 1 % at C16 / C20 / C24 (+0.49 / -0.71 / -0.95 %), but +23.74 / +22.53 % apart at C4 / C8 (cause open); throughput -6.9 / -7.4 % at C20 / C24 (effective client concurrency below C); the DPA-on comparison never completed | calibrate at >= 3 batch sizes on one image and one tree; a calibration valid at C16-C24 is not valid at C4 |
| tool vs real server | per-op bench step vs server median ITL at the same shape: +5.2 % (ISL 100k) / +6.6 % (ISL 1M) (2nd); with dummy weights +13 % / +143 % off | compare a one-step time with the server's **median** ITL |
| fake server vs a real PD decode leg | none at the same shape | the highest-value missing measurement; until it exists, every fake-server number is decode-step evidence only |
| determinism gate | in-process bench: realized accept length and iteration count are pure functions of (accept, OSL, seed): 3.6134393063583814 with 2768 iterations at OSL 10000 / 3.61; graph execution counts == iterations | void any point that misses its gate value |
| requested backend == executed backend | the FlyDSL sparse-MLA decode gate needs 1..96 rows and 8 or 16 heads per rank: TP4 C20 / C24 / C32 (120 / 144 / 192 verify rows) and every DP-attention round took the fallback; a requested `flydsl` ran TileLang where traced (TP8/DPA C256, with_stack); the DPA-off rows > 96 fallback kernel is unidentified, and `Loading tilelang libs` is not a marker | grep `engaged` / `declined` (and missing tuned-config lines) after graph capture in every run |
| TPOT definition | fake server: client `(latency - TTFT) / (OSL - 1)` and ITL; in-process: full-loop amortized TPOT (`tok/s = C x 1000 / TPOT`); per-op bench: one step | state which one every number is |
| client concurrency vs server batch | the fake server's "peak concurrent requests" exceeded `--max-concurrency`; the in-process bench silently capped speculative batches at 48 without `--max-running-requests <C>` | read `#running-req` from the server log |
| noise | in-process bench ~0.2 % within a node, up to ~1.0 % between nodes, one unexplained 4.75 % gap between byte-identical C64 runs | measure a same-node repeat pair before trusting deltas below ~1 % |

---

## 2. Profile

Parent: `handoff:kernel-profiling-overview`. Instances: `handoff:profile-ep8-c256-decode`,
`handoff:profile-pr51-50-54-c256`, `handoff:profile-decode-side-prefill-shapes`, `handoff:profile-e2e-live-server`.

### 2.1 Where to profile

| question | where | instrument |
|---|---|---|
| which PD stage binds | live, logs only | scheduler lines, `/metrics`, node probes (free) |
| fixed vs per-request part of the live step | live, logs only | step model fit from decode log lines |
| which kernels / ops cost what at batch B and context L, with exact shapes | offline in-process bench | graph-ON window + eager twin + shape recorder |
| per-op cost in isolation, export to a kernel tool | offline per-op micro-bench (2nd) | module-level graph replay |
| does a kernel PR / backend change help, and can it | offline bench A/B | activation gate + ceiling + ABBA n=3 |
| what the real serving stack spends per step under load | live server, collection-only run | SGLang `POST /start_profile` window |
| which GEMMs fall back | live log grep | `references/gemm-retune.md` |
| which kernel actually ran | logs of the profiled run | engagement / decline lines, graph replay counters |

Live-server method ladder, cheapest first (`handoff:profile-e2e-live-server`): L0 scheduler log lines -> L1 5-s
`/metrics` sampler + Little's law -> L2 1-s node probes (NIC counters, per-core CPU, `rocm-smi`) -> L3 `py-spy`
dump / record from a SYS_PTRACE sidecar -> L4 boundary instrumentation (log-only timers, LD_PRELOAD shims, overlay
engagement lines) -> L5 torch/kineto window via `/start_profile` (decode 40 steps, prefill 20-30) -> L6 offline bench
`--profile` -> L7 GPU fault tools (lean ROCm debug agent, `AMD_SERIALIZE_KERNEL=3`, disassembly) -> L8 GEMM-shape
harvest. Rule: two independent evidences before naming a bottleneck; instrument a boundary only when a stage is
implicated; trace last, in collection-only runs.

### 2.2 Graph-mode attribution: time from graph ON, identity from an eager twin

- **Time** comes from graph-ON runs (device-kernel rows only). **Identity and shapes** (`Input Dims`, grid, launching
  op, call stack) come from a graph-OFF (eager) twin at the same (batch, context), in the same container, back to back.
  Join on (phase, kernel name). Never take time from eager.
- GLM-5.2 numbers that set the rule: TARGET_VERIFY at B=4 / rank, ISL 110K: eager 51,738.2 vs graph 33,079.6 us per
  iteration (1.56x; the eager pair ran concurrently, absolute eager times contaminated); C256 EP8: graph ON vs OFF wall
  95.070 vs 135.306 ms (+42.3 %) with kernel time 88.779 vs 86.685 ms and host runtime calls 205 vs 5392 per
  iteration.
- Under graph replay the CPU-op layer is empty: graph ON had 0 / 1580 `main_kernel` events with a grid; kernels share
  the `hipGraphLaunch` correlation. Use `--shape-capture-step` (shipped in `handoff:profile-decode-side-prefill-shapes`, not in the
  `handoff:tool-inprocess-step-bench` copy) for Triton / TileLang launches that bypass the
  dispatcher and `--profile-with-stack` (2 iterations; 16.7 MB vs 7.96 MB for 10 without) to name generic kernels
  (`main_kernel` = two sparse-MLA launches per DSA layer).
- `record_function` / annotation rows overlap their kernels and double count (`step[TARGET_VERIFY bs=32]` ranked first
  at 838.93 ms); rank with device-kernel rows only.
- Generic names are aggregates (TileLang `main_kernel`, `ncclDevKernel_Generic_1`): decompose by launch signature
  before categorizing; on GLM-5.2 this flipped "communication is largest" to "attention is largest". Regex bucketing
  misattributes (teammate: `coop_topk_kernel` -> MoE via `topk_`); print the uncategorized and the top kernels per
  bucket.
- ROCm late end timestamps can fake stalls (teammate: a 64 KB HtoD "200 ms"); clip each kernel end to the next op on
  the same stream; check per-stream kernel sum <= window.

### 2.3 Per-phase split and communication share

- MTP decode = draft / target_verify / draft_extend (one `hipGraphLaunch` each per step on the live stack;
  `DeviceTimer` per runner offline). GLM-5.2 C256 EP8: target_verify 90.1 %, draft 6.0 %, draft_extend 4.0 %. Live
  4+4 step p50 50.93 ms: verify <= 42.3, draft 4.12, draft_extend 2.21, idle ~0.86 ms (verify interior invisible).
  A phase missing from the trace: take it from `DeviceTimer` or the eager twin, and say so.
- Prefill: per PP stage, per-stage busy vs idle-before-step (a teammate found the prefill GPU busy ~54 % per stage on
  one stack, the gap being scheduler-thread waits, second-hand).
- **Communication is its own line, not a kernel target.** Sum RCCL / custom all-reduce / all-gather / reduce-scatter
  per step. GLM-5.2: 23.6 % at C256 EP8 (offline), 13.4 % of verify on the PD decode leg at B=4, 17.1 %
  distribution-weighted in the workset, 14 % of a 55.6 ms live step (teammate, packet capture off, second-hand), 25.2 %
  of a DCP4 verify. Profile alone on the node: beside another job the DP all-gather read 62,159.6 vs 4,386.1 us per
  iteration (45.3 % vs 8.5 % of verify). If a collective ranks high, the levers are custom all-reduce, overlap or
  layout (`handoff:custom-ar-garble` for the correctness risk), not KF.

### 2.4 What ROCm profilers can and cannot see (ROCm 7.2.0, torch 2.9.1+rocm7.2.0)

| mechanism | sees under HIP-graph replay | caveat | evidence |
|---|---|---|---|
| torch.profiler / Kineto (roctracer) kernel rows | per-kernel GPU time in a model-free 3-kernel probe and, offline, for verify + draft_extend | **whole graphs can be missing with no error**: offline draft-decode graph (1580 vs 1660 `main_kernel`), live target-verify graph 0 kernels per step (teammate per-step counts draft 94 / verify 0 / draft_extend 57-58), DCP4 live verify 1 of 20 launches | experiment; teammate trace second-hand |
| same, CPU-op layer (`record_shapes`, `with_stack`) | nothing inside a replayed graph | use the eager twin | experiment |
| SGLang `DeviceTimer` (events around each forward / replay) | phase time under graph ON, graph-safe | labels change with graph mode; not attached by default outside the Scheduler | experiment + code read |
| `--enable-profile-cuda-graph` capture inventory | kernel identity / shapes at capture | capture timings are not performance data; writes a pickle into CWD | experiment |
| `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` set before process start | made the live verify graph visible: 1,937 kernels per step, 40/40 steps (teammate, C104) | raises per-graph-kernel launch cost (~1.7 -> 2.7 us, ROCm/rocm-systems #14586 as cited); collection-only; perturbation never A/B'd; `TRUE` (uppercase) parses as **disabled** (`rocclr/utils/flags.cpp:174` at tag rocm-7.2.0: `strcmp(value,"true")==0 \|\| atoi(value)!=0`) | second-hand experiment + code read |
| CLR packet-capture precondition | capture engages only for a linear single-stream graph (`max_streams_ == 1`, `hip_graph_internal.cpp` `GraphExec::Init`) | which graphs are linear was never read off the system; the documented debug-log readout (`AMD_LOG_LEVEL=4 AMD_LOG_MASK=0x4000`, grep `GraphExec::Run max_streams`) printed nothing on our probe | code read; readout unverified |
| `rocprofv3` 1.1.0 attach | intended zero-code cross-check | live attach reported success and wrote nothing (one attempt); 1.1.0 has no `--hip-graph-trace`; it also broke CUDA-graph capture of one server in the upstream validation; kernel tracing of HIP-graph replays SIGSEGVs on ROCm 7.2.0 with packet capture on (ROCm/rocm-systems#14586, issue read): launch it with `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0`, collection-only | experiment |
| team-calibrated rocprofiler-sdk fork, json-tool + window hook (`calibprof_server_profile`) | live Muse TP4 VERIFY graph: 1,095 kernels per step via `hipGraphLaunch`, 20/20 steps, every dispatch with `graph_exec_id`; DRAFT 134 per step; no `DEBUG_CLR_GRAPH_PACKET_CAPTURE` set (not in image env, config or launcher) | fork build of rocprofiler-sdk 1.5.0 in the serving image; `ROCPROFILER_EXPERIMENTAL_WRAP_SAFE_INTERCEPT_BATCH=1`; tracing paused through graph capture; one model / one node; why Kineto lost the verify graph and this did not is not established; overhead outside the window not measured | experiment (`handoff:muse-calibprof-tp4-c40-v180p1`) |
| eager live decode (`--disable-decode-cuda-graph`) | would show everything | crashed at start-up on the KF / top-k path (`topk.hip:184`), then a memory access fault | experiment |
| `py-spy` dump / record | host threads: syncs, `.item()`, serialized workers | no GPU time | experiment |
| `AMD_SERIALIZE_KERNEL=3`, `HIP_LAUNCH_BLOCKING=1` | fault localisation | a different workload; never for ranking | practice |

**The `DEBUG_CLR_GRAPH_PACKET_CAPTURE` conflict.** The offline decode-bench README says "Do not set
`DEBUG_CLR_GRAPH_PACKET_CAPTURE`"; that rule was derived from the model-free probe at default queues, where it is not
known that packet capture was ever engaged (the `max_streams` readout printed nothing). A teammate's live result
(second-hand) says setting it to `0` is what made the live verify graph visible. So the bench rule does not
contradict the teammate result so much as fail to test it. On a new stack: test both, in a collection-only run;
`strings libamdhip64.so* | grep GRAPH_PACKET_CAPTURE` first to confirm the build reads the flag; never score a run with
it set; mechanism of the invisibility not established (candidates and reading list in
`handoff:kernel-profiling-overview` Open directions: ROCm/rocm-systems #13882 / #14586, sgl-project/sglang #31545).

### 2.5 Procedure for a new model (ordered)

This ordered procedure is decode-specific. For a prefill-bound leg, use per-PP-stage busy vs idle plus a live
`/start_profile` prefill window (20-30 steps) per stage.

1. Pin the operating point from the live deployment and measure the live per-DP-rank batch and context distribution
   at the target concurrency (GLM-5.2: offline B=4 / rank vs live ~10-12 / rank on the 4+4 C96-C104 stack; a later C56
   same-node stack ran 4.6-5.4 / rank while the workset assumed ~9).
2. Fit the step model from logs; later compare the kernel-time sum with it.
3. **Visibility check at bring-up, before choosing targets**: model-free graph probe (seconds, 1 GPU); one short
   collection-only window on the real stack, then count kernels per `hipGraphLaunch` for every graph
   (`handoff:profile-e2e-live-server` `items/code/dtrace_graph_launch.py`); any graph at 0 -> retry with
   `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` (collection-only; the same `=0` is required for any `rocprofv3 --kernel-trace`
   run on graph replays, ROCm/rocm-systems#14586). Record which path works.
4. Time ranking in graph ON (offline: 5-10 measured iterations at the run's mean context, rank 0, start mid-run; live:
   40 decode steps). Check `graph_execution_counts == steps` (a renamed replay gate once made "graph ON" run eager:
   0/0/0 replays).
5. Identity and shapes from the eager twin at the same (B, context); join on (phase, kernel name).
6. Per-phase split; communication share as its own line.
7. Ceilings: for each candidate op, calls / iteration x (old - new us / call), scaled by the phase share of the live
   step; a change whose reachable share is below the noise floor is not testable e2e (fork PR #50 of the team's GLM-5.2
   SGLang fork, head `58caad9b69`, not sgl-project/sglang: ceiling 0.31 % of device time). Hand the ranked, shaped table to the workset / KF / GEMM retune.
8. Gates on every profiled run: offline, realized accept length and verify iterations equal to the bit-exact gate,
   replay counters, resolved flags read back, `is_performance_measurement: false`. Live: the profiled run is void as a
   score (llr7r 38,935 vs llr7 41,679, -6.6 %; the prefill trace save stalled PP stages ~45-49 s); take scores from an
   unprofiled replicate.

Decision rules: trust a share only if every graph of the step has a plausible kernel count and the kernel sum is close
to the step bracket (GLM-5.2 offline 887.8 ms kernel sum vs 933.2 ms `DeviceTimer` window, 4.9 % unexplained); trust a
kernel A/B only with an activation proof and a ceiling above the noise floor; prefer an offline graph-ON table **at the
live batch** over a live trace with an invisible phase, and a live trace with every graph visible over any offline
table.

### 2.6 Sweeps (throughput-level, in-process bench)

Design rules carried by every sweep: shuffled point order (ascending order makes drift collinear with the effect),
deterministic accept gate per point, same-node pairs for small contrasts, noise floor ~0.2 % within a node.

| example | question | headline (GLM-5.2) | status |
|---|---|---|---|
| `handoff:sweep-tp4-ep4-dpa` | TP4 / EP4: DP attention off vs on, C 4-24 | DPA off -14.57 % TPOT at C4 -> +2.90 % at C24 | info |
| `handoff:sweep-tp4-noep-dpa` | TP4 / DPA: EP1 vs same-node EP4, C 4-48 | EP1 -13.32 % at C4 (6.2456 ms) | kept |
| `handoff:sweep-tp4-highconc-ep` | TP4 / DPA EP off vs on at C 64 / 96 / 128, C >= 160 feasibility | EP off faster 6/6 pairs (-0.490 .. -2.547 %) | info |
| `handoff:sweep-tp8-ep8-vs-ep1` | TP8 / DPA EP8 vs EP1, C 48-320 | EP1 faster at 9/10 points (-12.62 % at C48 -> -1.17 % at C320) | open |
| `handoff:sweep-isl-300k-fraction-c64` | share of 300K-ISL requests at C64 | 0 % -> 100 %: 11.9839 -> 12.7757 ms (+6.61 %) | open |
| `handoff:sweep-isl-500k-fraction-c48` | share of 500K-ISL requests at C48 (another node; not comparable with C64) | 0 % -> 100 %: 10.4832 -> 11.6401 ms (+11.04 %) | info |
| `handoff:sweep-heterogeneous-isl-batch` | ragged-ISL batches in the bench (feature + verification) | accept gate bit-equal between ragged and uniform | kept |

---

## 3. Extract the operator workset

Example: `handoff:workset-glm52-decode` (13 definitions / 80 workloads in a FlashInfer-Trace dataset; expected decode
iteration 59.4 ms, TPOT ~16.4 ms at 3.61; the direct input of the sparse-MLA, indexer and MoE KF campaigns). A workset
holds per operator: a definition (axes, dtypes, inputs / outputs, a torch reference), the shapes it is called with at
the live operating point, calls per iteration, the probability of each shape, and its share of the iteration.

### 3.1 The 8-step recipe

| # | step | trap it guards |
|---|---|---|
| 1 | **Pin the deployment** from the running server's `server-info` JSON (layout, spec config, KV dtype / page, backends, captured graph batch list, tokens per rank) | requested != ran: read back resolved args, not the launch line |
| 2 | **Write the iteration structure** (which forwards one step pays, in which mode; GLM-5.2: draft DECODE x4 -> TARGET_VERIFY (6 tok / req) -> DRAFT_EXTEND_V2; verify and extend take the **prefill** attention path) | an MTP model's "decode" is mostly verify-phase prefill-like shapes |
| 3 | **Batch model -> kernel shapes** (per-rank B distribution -> bs_graph via the DP padding rule and the captured list -> rows per op; GLM-5.2 verify rows = 6 x bs_graph, MoE rows = 4 x verify rows after the DP all-gather) | **measure B live** (section 3.2); an assumed model was wrong |
| 4 | **Context model** for context-dependent ops only (GLM-5.2: only the DSA indexer) | keep the source log with the workset |
| 5 | **Measure each bs_graph support point** with the in-process bench: graph-ON window (time) + eager window in the same run (launching op + `Input Dims`) + shape capture + `DeviceTimer` | gate every point on `graph_execution_counts` (target = draft = draft_extend = 34 of 36 here), not on the flag. **Shipped code**: shape capture = `handoff:profile-decode-side-prefill-shapes` `items/code/` (`shape_capture.py` + `profile_decode.port-and-shapes.patch`, applied on top of the `handoff:tool-inprocess-step-bench` copy). `--eager-window` and `DeviceTimer` per-call `samples` were never shipped: take the eager twin from a separate `--disable-cuda-graph --profile` run at the same (B, context) and put its trace under `profile/eager/`; add per-call samples to `ProfileSession` or change `analyze_sweep.py` to the `DeviceTimer` aggregate. Smoke one point first |
| 6 | **Attribute kernels to definitions** (`analyze_sweep.py`): eager kernels classified by launching op + dims; graph-ON time split by eager proportions; an invisible phase scaled to the `DeviceTimer` median | audit unclassified / generic names before trusting shares |
| 7 | **Generate the dataset** (`gen_workset.py`: definitions + workloads + blobs + meta; regeneration byte-identical) | value-sensitive inputs as blobs: sparse indices, `seq_lens` / block tables, routing ids / weights, MXFP4 scales (random exponents give NaN / huge values) |
| 8 | **Validate**: structure + every reference executes (fib `validate --disable-gpu` 13/13; references 80/80), **then reference == production on real tensors** | "reference executes" is not "reference is right" |

Cheap analysis before any GPU time (each can change what you measure): the live batch histogram; the dispatch per op
at each row count (LSP / serena: e.g. `Indexer.forward_cuda` sends DECODE / TARGET_VERIFY with 1..48 rows to the gfx950
fused indexer, `MAX_ROWS = 48`, and returns before `_get_topk_paged`: a definition built on the paged path never sees
those calls; split a definition wherever the production kernel changes); the production quantizer of each quantized op
(write the reference from it); the non-kernel share; upstream definitions and PRs for the op.

### 3.2 The live batch model (the GLM-5.2 error to avoid)

| | source | per-rank decode batch | consequence |
|---|---|---|---|
| assumed | user-specified "running requests 4-14, normal" -> round(N(9, 5/3)) clamped [4, 14] | bs_graph 8 / 10 / 12 / 14 = 2.0 / 42.3 / 48.7 / 6.9 % | KF campaigns timed bs 8-14 and scored only bs10 + bs12 |
| live, KF off (1 h, C56 same-node, sglang 0.5.22) | 7158 samples | mean **5.38**; bs <= 8 in **88.3 %** | |
| live, KF on | 8468 samples | mean **4.60**; bs <= 8 in **92.9 %** | KF indexer engaged only at 60..120 rows; MoE KF for gathered M 120..432; sparse MLA on all rows 6..144 |

With the workset's own padding rule (max of 4 ranks, snapped up to the captured list; inference from the recorded
histograms) the live mass sits at bs_graph <= 8 (60.9 % KF off, 74.5 % KF on) - outside every scored case. The DPA
e2e A/B still gave TPOT -24 %, so the gain came largely from shapes nobody scored [inference; per-kernel in-model
attribution was never measured]. Re-derive B after any stack change (MTP depth K5 -> K3 changes rows per request;
decode mem fraction / max-running / admission change B).

Shares do not carry across batch sizes: bs=4 / rank vs weighted bs 8-14 - MXFP4 MoE 27.4 -> 24.6 %, communication
13.7 -> 17.1 %, sparse MLA 12.5 -> 13.8 %, o_proj 9.1 -> 6.8 %, top-k indexer 5.1 -> 12.4 % (context grew too).
Measure each support point of the live distribution.

### 3.3 References and tolerances (proven per KF task, against the KF tasks' image)

| op class | what happened | rule |
|---|---|---|
| quantized MoE (MXFP4) | workset reference scored **13.0 / 12.8 dB** vs production; the aiter HIP activation quant is `2^ceil(log2(amax/6))` + round-to-nearest-even; with it 100 % of group scales and elements bit-exact | read the production quantizer; prove reference == production on real tensors before scoring |
| attention (sparse MLA) | production split-K path itself scores only 26.5-27 dB at bs 8 / 10 vs an fp32 oracle (36.5 dB at bs 12 / 14) | set the gate from the incumbent's measured precision (25 dB here; a default 30 dB would reject production) |
| selection (top-k indexer) | score-based SNR >= 60 dB (30 dB admits recall ~0.85); pristine copy == image kernel (logits bitwise, top-k sets equal, order nondeterministic) | gate selection ops on sets or on a calibrated score gate, not a generic SNR |
| fused / DCP indexers | exact slot-set equality (+ identical K-write bytes) | exact |

Decision rule for picking targets: an operator is worth a KF campaign when its weighted share at the **live**
distribution times a plausible speedup clears the e2e noise band (~3 % run / node spread on GLM-5.2 PD AgentX).
Communication (17.1 %), glue (3.7 %) and other non-exported items are not KF targets; state them so nobody expects KF
to recover them.

Alternative shape source: the AKLR repo's export (`AKLR_EXPORT=1`) records every call reaching a proxied entry point -
exact shapes, but counts are Python dispatches (graph replays uncounted): use it for the shape set and the graph-ON
profile for time weights (`handoff:tool-perop-microbench`; combining the two was proposed, not done).

---

## 4. Optimize with Hyperloom Kernel Forge and bring the kernel back

Parent: `handoff:kf-overlay-integration`. Campaigns: `handoff:kf-campaign-sparse-mla`, `handoff:kf-campaign-indexer`,
`handoff:kf-campaign-moe-mxfp4`, `handoff:kf-campaign-fused-indexer`, `handoff:kf-campaign-dcp-sparse`,
`handoff:kf-campaign-dcp-indexer`. The `kf_kernel_optimization` task composes the
primary `agent-sys-kernel-forge` skill with production/serving acceptance.
PD-level lever: `handoff:kf-decode-overlay`.

### 4.1 Before the campaign: target card and headroom

- **Choose by time share, not by step count**: share of the live step x calls per step, served shape buckets with
  their mass, and the ceiling `share x (1 - 1/expected speedup)` vs the e2e noise band. GLM-5.2 fused indexer:
  ~0.027 ms saved x 21 layers ~ 0.57 ms of a ~40 ms step, ~1.4 % vs a ~3 % spread (at 6 rows per request): the arithmetic predicted that no gain would be measurable;
  the -1.5 % regression at llr42 (K3, 4 rows per request) is unexplained.
- **Code-read the call path** (LSP / serena): the symbol the engine calls at run time (module attribute vs a name bound
  by `from ... import`), every dispatcher above it that can pre-empt it, row caps, env flags that switch paths
  (`SGLANG_OPT_USE_TOPK_V2` routed top-k away from the KF kernel), every forward mode that reaches the entry
  (DECODE, TARGET_VERIFY, DRAFT_EXTEND, prefill-time batches), and the path per parallel layout (a DPA kernel is never
  called on a DCP decode).
- **Bound bandwidth-bound ops by a measured roofline**: bytes per call / an achievable stream rate from a 10-minute
  microbenchmark. GLM-5.2 MoE: the spec sheet (8 TB/s) said ~1.3x left over the iter-8 incumbent; the measured
  6.70-6.74 TB/s ceiling said <= ~1.09-1.10x over that incumbent (~1.2x over pristine). The campaign ended at 1.105x
  vs pristine with case times within ~1 % of iter 8, so that headroom was not consumed
  (`handoff:kf-campaign-moe-mxfp4`).
- **Upstream first**: `gh search prs --repo sgl-project/sglang "<op name> <arch>"`, the same in ROCm/aiter; an open
  or merged PR may already beat the incumbent or move the file you will patch (GLM-5.2: sglang #44322 changed the
  sparse-MLA file; #45112 moved the fused indexer module).

### 4.2 Historical KF loop comparison

Enter current kernel work through the primary `agent-sys-kernel-forge` skill and
retain its result/evidence for this parent workflow. It owns shared campaign
execution and external KB use. The table and infrastructure observations below
describe the original GLM-5.2 experiments; they are historical comparisons, not
current procedures or interface instructions.

| aspect | example 03 | GLM-5.2 as it ran | for a new model |
|---|---|---|---|
| input | one-operator workset with protected scripts and a recorded baseline | hand-built task dir per op: production kernel copied verbatim + `.pristine.py`, protected `driver.py`, KF `graph_harness.py`, `program.md`, `data/` blobs, `campaign.env` | prove pristine == production first-hand (bitwise / set-equal) before launching |
| workspace | engine tree copied, harvests `engine.patch` | small standalone task repo per op (own git repo, pristine commit first); integration separate | task repos allow parallel campaigns, resume, reuse across images |
| baseline | workset's recorded baseline | re-baselined in the target image; anchored to in-model per-call times (sparse matched ~89 / 114 us; MoE 235 vs 188-199 us, unexplained and recorded) | anchor every driver baseline to the live profile per call |
| correctness | trust the workset's tests | gates calibrated per op (sparse 25 dB, indexer 60 dB by perturbation, exact sets for selectors); the workset MoE oracle fixed (13 dB -> bit-exact) | measure the incumbent's precision; selection ops on sets; then real captured inputs |
| timing | workset harness re-measure | CUDA-graph replay over rotating weight pools larger than the 256 MB MALL; an eager independent check said 1.35-1.74x vs KF 2.02x until timing mode was isolated (graph 3.1-3.6x vs eager 1.07-1.42x) | re-measure in the production execution mode and say which |
| budget | ~1 h floor | 6-8 h per campaign, 10-20 min per iteration, bests at iterations 4-15 | budget hours; make progress preemption-tolerant |
| steering | none | `run_state.json` directive + `stall.no_improvement_iters = 3` forces a supervisor review (MoE: roofline directive -> report) | ask for a roofline before more hours on a bandwidth-bound op |
| "done" | validated kernel + patch | validated kernel is the start: in-image kernel A/B, gated overlay, engagement audit, one-variable e2e, real-input replay, catalog record, upstream re-engineering | success = the live step gets faster |

Infrastructure traps from the campaigns: KF exits 0 after three consecutive orchestration errors (read the terminal
reason; the DCP pair ended that way); pass the agent model explicitly with `--model`, also on resume; set the GPU
target (`--gpu-target gfx950` on MI355X; the default was gfx942); node-local JIT / compiler caches if the shared
filesystem refuses `rename()`; `$TMPDIR` must exist.

### 4.3 Integration via an import-hook overlay (no engine edit)

Mechanism (`handoff:kf-overlay-integration` `items/code/overlay/`): a `sitecustomize.py` first on `PYTHONPATH` execs
the distribution's own `sitecustomize.py`, then installs a `sys.meta_path` finder that patches target modules right
after import (before later `from ... import` statements bind the name). Each patched function: `gate` (validated
shapes, dtypes, layout, env flags, **forward mode**) else the original; candidate under `_guard` (exception -> log
`RAISED`, disable for the process, run the original); one live `CHECK` on the first eligible eager call; one decision
log line per (gate, rows) (`<kernel> rows=N -> KF|orig`, tagged `(capture)` when decided during graph capture); a
`FORCE_ORIG` switch for in-process A/B; per-kernel env switches (published names `INFERA_KERNEL_<K>`). Older
PD-AgentX handoffs (`pdx:runtime-patch-delivery`, `pdx:kf-decode-overlay`) spell the same switches `LOCAL_KF_*` /
`<OWNER>_KF_*`; with the shipped overlay only `INFERA_KERNEL_*` is read; confirm with the `installed:` / `patched`
log lines (log prefix `[infera-kernels]`).

| step | what | GLM-5.2 evidence |
|---|---|---|
| port to the serving image | library layouts move between images; keep the KF version id and the integrated version id separate | the sparse overlay differs in bytes from KF iter14 (import adaptation); v0.5.22 moved a helper and added MoE runner fields the gate must check |
| kernel A/B in the serving image, no server (~10 min, 1 GPU) | the patched entry timed under graph replay with `FORCE_ORIG` on / off on the workset cases, with correctness per case | sparse 3.13-3.48x, indexer 2.77-3.65x (identical top-k sets), MoE 1.09-1.13x (46-52 dB) |
| hook-in = one variable | decode leg only: overlay mount + `PYTHONPATH` + switches; dryrun diff vs the reference shows exactly that | "overlay mount + 4 env vars" |
| engagement audit per rank | `installed: [...]`, `patched <symbol>` per target, `-> KF` lines per shape, `CHECK` values, zero `RAISED` / `PATCH FAILED`; zero lines on the prefill leg | a target with no `-> KF` line makes the round a replicate, not a test (llr22) |
| map engagement to live shapes | decision lines x batch histogram | sparse KF on every verify row count seen (6..144), MoE KF for M 120..432, indexer KF only at rows 60..120 |
| real captured inputs for data-dependent ops | dump hook needs `--disable-cuda-graph` (TPOT ~56 ms in a capture round: not a perf number) | DCP indexer: 4/24 real calls hit the 8,192-candidate cap (0.20-0.28x), 10/24 calls had 1-3 rows differ (raw replay output) |

Python hooks do not run under graph replay: gate decisions and CHECKs happen at warm-up / capture and the replayed
graph repeats them; an in-server CHECK on the first eager call sees the warm-up batch, not traffic.

### 4.4 End-to-end A/B and the decision

Same harness, same node (or crossed over two nodes), fresh rounds, A1 + A2; read score, qps, TPOT mean / p90, **decode
step p50**, per-rank running, TTFT and mean ISL (closed-loop mix drift was +2.8..+5.1 % with the overlay). Keep only if
the step p50 falls and score / qps rise beyond the noise band (C80 cross-node ~+-0.9 %; same-node C56 run / node spread
~3 %); reject if the step does not fall even when the op is faster in isolation. No GLM-5.2 kernel had an end-to-end
real-acceptance correctness run; before calling a stack deliverable, run one with an eval that exercises the op
(gsm8k barely exercises DSA: contexts < 2048 select every token).

### 4.5 Results: op speedup did not decide the e2e value

| campaign | KF best (op) | e2e outcome (simulated acceptance) | status |
|---|---|---|---|
| sparse MLA (`triton_sparse_mla_fwd`, DPA) | 3.165x (0.1151 -> 0.0325 ms) | bundle with indexer + MoE: same-node crossed A/B TPOT 14.7-15.3 -> 11.2-11.3 ms (-24 %), p90 -32 %, score +1..+8 %; PD stacks +18.9 % (ppda1 34,288 -> ppda2 40,780) and +8.0 % (llr3 37,743 -> llr5 40,777) | kept |
| DSA indexer logits + top-k (DPA, rows > 48) | 3.153x | bundle; engaged only at rows 60..120; KF top-k needs `SGLANG_OPT_USE_TOPK_V2=false` (llr7 +1.8 %) | kept |
| MXFP4 MoE (EP1) | 1.105x vs pristine (roofline left <= ~1.09-1.10x over iter 8, not consumed) | bundle; KF for M 120..432 | kept |
| fused indexer (gfx950, rows <= 48) | 1.40x (integrated 1.33x KF / 1.36x in image, exact) | neutral same-node; void as a module-path no-op (llr22); engaged on rows 4..48, warm-up CHECK identical slot sets 48/48 (rows=48 only): **-1.5 %** (llr42 47,674 vs 48,408) | neutral |
| DCP4 sparse MLA (split-K + LSE) | 1.691x (integrated 1.639x) | TPOT -2.5 % on another node, inside the ~3 % spread | open |
| DCP4 indexer | 2.389x on synthetic inputs | slower and inexact on real inputs; indexer-only TPOT 19.44 -> 21.51 ms; with DCP sparse -5 % score | rejected |
| DPA overlay on a DCP4 decode | - | 27,077 / 27,033 vs 27,062 / 27,051: kernels not on the DCP path | neutral (no engagement) |

What decided e2e value (the GLM-5.2 lessons):

1. The operator's **time share** in the live step (fused indexer ~1.4 % of the step: invisible against a ~3 % spread).
2. Whether the live **shapes, forward modes and layout** reach the patched function: built-in fast paths (rows <= 48 ->
   fused indexer), row caps (KF row cap 128), `TOPK_V2=true` (`v2=True -> orig`), module moved between images (llr22),
   DPA kernels on a DCP decode, the EP4 MoE expert mask outside the EP1 gate. A switch is not an engagement.
3. **Engagement proof** from per-shape decision logs, per rank.
4. **Real inputs and every forward mode**: an ungated prefill-time call of the KF top-k (rows = 82; `page_table_1` is
   row-expanded only on TARGET_VERIFY) took a GPU memory access fault; synthetic data hid a selector cap.
5. **Validated shapes != deployed shapes**: campaigns tuned K5 rows (6 x bs, bs 8-14); the live decode ran bs ~5 and
   the final stack K3 (4 x bs). Per-kernel attribution of the bundle gain was never measured (the post-KF profile was
   dropped on purpose).
6. Two of six integrated versions were not the campaign best; three campaigns ended by infrastructure, not by
   convergence.

### 4.6 Record and upstream

Record each run in a kernel catalog (Infera `agent_sys/kernel_registry`, Infera PR #221 open as of 2026-11-02:
`kernels/<name>/kernel.json`, `environments/`, `runs/` with correctness scope, `comparison.confounders`,
`activation`, `reproducibility.missing`). Never credit a bundle gain to one kernel; keep failed and confounded runs.
The overlay is not allowed in an upstream-image-only publication; the deliverable route is an upstream PR, which is a
re-engineering job: sglang #47276 (fused indexer; KF's per-row logits kernel was slower than main at 30-48 rows, so the
PR keeps main's kernel and adds host-chosen variants) and #47278 (sparse MLA split-K; KF's fp8 partials cost ~5 dB, the
PR stores bf16) both differ from the KF bytes (open as of 2026-11-02). Validate PR code with alternating fresh servers,
>= 2 servers per arm.

---

## 5. Decision rules (consolidated)

| rule | detail |
|---|---|
| kernel work only on a step-bound leg | a leg waiting on transfer, admission or the router gains nothing from a faster kernel |
| GEMM harvest first | one grep per leg; retune if hot GEMMs sit on a `torch` default (`references/gemm-retune.md`) |
| pick the outermost tool that answers, the innermost that attributes | calibrate inner against outer at >= 3 batch sizes before trusting deltas |
| count kernels per graph launch before reading any share | a missing phase gives wrong shares with no error |
| time from graph ON, shapes from the eager twin | eager timing is not a cost model (1.56x) |
| profile at the live batch | measure the per-rank batch histogram at the target concurrency; re-derive after every stack change |
| communication is a separate line | levers: custom all-reduce, overlap, layout - with a correctness gate |
| ceiling before campaign | share x (1 - 1/speedup) must clear the e2e noise band; bound bandwidth-bound ops by a measured roofline |
| pristine == production before scoring | bitwise, incumbent-level SNR, or identical sets |
| engagement before attribution | per-rank, per-shape decision lines; zero on legs that must not change |
| one variable, step p50 + score | keep only if both move beyond the band; a profiled run is never a score |

These rules are guidance in proportion to the decision (a kept kernel you will build on gets the full treatment; a
steering probe needs only an honest label), not gates to fill in.

**When serving validation stalls, step back.** Return campaign execution and
recovery to the primary kernel skill. If serving A/B rounds remain inside noise
or a candidate does not engage, re-read the target's share and live shapes, then
choose whether to supply a corrected contract, select the next operator by time
share, retune GEMMs or change the serving structure (fewer calls per step,
another decode layout, `handoff:decode-dpa-vs-dcp`, or EP sharding). Record the
parent decision and evidence in the handoff's Open directions.

## 6. Traps (most expensive first)

| trap | GLM-5.2 cost | example |
|---|---|---|
| op speedup taken as an e2e gain | exact 1.36x fused indexer -> -1.5 %; 2.39x DCP indexer -> slower decode | `handoff:kf-campaign-fused-indexer`, `handoff:kf-campaign-dcp-indexer` |
| workset built on an assumed batch model | campaigns scored bs 10-12 while the live decode ran ~5 / rank | `handoff:workset-glm52-decode` |
| a whole graph invisible in the trace | live verify interior never obtained by us (0 records); offline draft-decode graph missing | `handoff:profile-e2e-live-server` |
| silent no-op integration | five bypasses (TOPK_V2, fused path, module move, DCP layout, EP mask) | `handoff:kf-overlay-integration` |
| ungated forward mode | GPU memory access fault on a prefill-time call | `handoff:kf-overlay-integration` |
| wrong oracle | MoE reference 13 dB vs production | `handoff:kf-campaign-moe-mxfp4` |
| synthetic inputs for a selector | 4/24 real calls overflowed the 8,192-candidate cap | `handoff:kf-campaign-dcp-indexer` |
| timing mode mismatch | eager 1.07-1.42x vs graph 3.1-3.6x for the same kernel | `handoff:kf-campaign-sparse-mla` |
| requested backend != executed backend | sweep points crossing a shape gate (FlyDSL declined at >= 120 rows); requested `flydsl` ran TileLang | `handoff:decode-bench-tools-overview`, `handoff:profile-pr51-50-54-c256` |
| profiling beside another job | DP all-gather 45.3 % vs 8.5 % of verify | `handoff:kernel-profiling-overview` |
| profiled run read as a score | -6.6 % | `handoff:profile-e2e-live-server` |

## 7. Kernel-level task packages

| package | handoff kind (content type) | does | examples (`handoff:<id>`, published `kbk-<id>`) |
|---|---|---|---|
| `decode_bench_tool_build` | `decode_bench_tool` (code) | build or adapt decode bench / profiling tools for a new model and prove them against the real server | `decode-bench-tools-overview`, `tool-fake-input-decode`, `tool-perop-microbench`, `tool-inprocess-step-bench` |
| `kernel_profiling` | `kernel_profile`, `decode_bench_sweep` (reproducible) | profile at kernel / op level (bench + live), rank ops per phase, run ISL / batch sweeps | `kernel-profiling-overview`, `profile-ep8-c256-decode`, `profile-pr51-50-54-c256`, `profile-decode-side-prefill-shapes`, `profile-e2e-live-server`; sweeps `sweep-tp4-ep4-dpa`, `sweep-tp4-noep-dpa`, `sweep-tp4-highconc-ep`, `sweep-tp8-ep8-vs-ep1`, `sweep-isl-300k-fraction-c64`, `sweep-isl-500k-fraction-c48`, `sweep-heterogeneous-isl-batch` |
| `operator_workset_extraction` | `operator_workset` (code) | turn a profile into a workset: live-batch shape distribution, references, tolerances, harness | `workset-glm52-decode` |
| `kf_kernel_optimization` | `kernel_campaign_result` (reproducible) | one operator through KF, back into the engine via a gated overlay, one-variable e2e verdict | `kf-overlay-integration`, `kf-campaign-sparse-mla`, `kf-campaign-indexer`, `kf-campaign-moe-mxfp4`, `kf-campaign-fused-indexer`, `kf-campaign-dcp-sparse`, `kf-campaign-dcp-indexer` |
| `gemm_retune` | `gemm_tuned_configs` (reproducible) | harvest untuned GEMM shapes, tune offline, merge / mount, verify, A/B; decode exact-M vs prefill bucketed | `gemm-retune-decode`, `gemm-retune-prefill-bucketed` |
| `calibprof_server_profile` (separate) | `calibprof_server_profile` (reproducible) | calibrated rocprofiler-sdk fork on the live server: build, smoke, bounded json-tool window, per-phase table with rank-set / unassigned-time / causality gates | `muse-calibprof-tp4-c40-v180p1` (published without the `kbk-` prefix) |

Published in the team knowledge repo as `<publisher>/draft/tasks/<package>/`; inside a run each package ships its own
examples at `$AGENT_SYS_TASK_PACKAGE/assets/examples/<id>/`.

## 8. Open items (none measured)

- A same-shape fake-server vs real PD decode A/B (calibrates the fake server and, through the reverse validation, the
  in-process bench); the server's TPOT 22-24 % above the in-process bench's at C4 / C8 (cause open).
- A graph-ON, production-batch kernel table of the live verify graph on our own stack; the perturbation of
  `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0`; `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0 rocprofv3 --kernel-trace -- <bench>` (launch,
  not attach; collection-only) as a cross-check.
- Regenerating the workset from the live distribution (bs 1-8) and re-scoring the KF candidates on it; splitting
  definitions at kernel-switch thresholds; production kernels as fib baseline solutions with a ROCm timer.
- Per-kernel in-model attribution of the KF bundle gain (post-KF step profile, or single-switch e2e rounds); why
  ppda2 gained more than llr5; the TTFT p50 rise with the overlay.
- Real-acceptance correctness with the overlay on; re-validation at deployed shapes (K3 rows, bs ~5, indexer rows
  > 128); fused-indexer iter10 never integrated; DCP tasks rebuilt on captured real inputs; EP8 MoE.
- Flip conditions on a new model: a host-bound decode (read py-spy and idle gaps first; GLM-5.2 had 0.86 ms / step idle
  and host `.item()` syncs never fixed); no MTP (one graph per step, verify / extend phases vanish); attention that
  grows with context (profile at the mean context); EP > 1 (a2a dispatch / combine join "communication").
