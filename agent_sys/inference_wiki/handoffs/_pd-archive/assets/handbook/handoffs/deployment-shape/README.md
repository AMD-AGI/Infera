# Deployment shape and topology

## Purpose

This is the overview handoff of the **deployment-shape** branch: which legs exist (PD-disaggregated or aggregated),
how many GPUs each leg gets, whether the two legs share a node, the parallel layout inside each leg (TP / DP-attention /
PP / DCP), the P:D ratio and instance count, and which GPUs and NICs of a node are used. It applies to any
PD-disaggregated serving of a large MoE / long-context model on a multi-GPU node fabric, and most strongly to agentic
traffic (AgentX: ~95 % prefix cache hit, 120-130k-token inputs, ~1,000 output tokens per turn, whole-context KV
re-sent every turn).

Transferability: **[agnostic choices, GLM-5.2 numbers]**. The decision order, the measurements that decide each choice
and the traps transfer to any model; the crossovers, ceilings and deltas are GLM-5.2-MXFP4 on MI355X (SGLang
v0.5.19 / v0.5.21 / v0.5.22-based images + Mooncake RDMA).

Takeaway for a new model: on GLM-5.2 the shape changes were the largest single steps of the whole campaign
(20.7k -> 48.2k tok/s/chip). Moving the identical 1P1D P4D4 config from one node to two nodes gave +14.4 / +16.9 % (two G4 replicates; +19.2 % with OffloaderV2 G3 added; confounded by node pair, NUMA and a
shorter ISL mix; KV left a slow same-host path); replacing the TP4/DP4-attention prefill with one PP4xTP1 prefill gave +8.8 % in a bundle and
became the base of every later stack; the 4+4 shape (one PP4 prefill + one 4-GPU DP-attention EAGLE decode,
cross-node) reproduced a teammate's 37,310 at 37,392 and was then stacked to 48,204 (mean of 3, C104). Wider TP
(TP8) never raised per-chip throughput; one prefill instance beat two until it saturated (+27.7 % per GPU at C64,
teammate); the aggregated (non-PD) alternative reached 32,228/GPU on 4 GPUs and stalled on DP-attention prefill
interruptions (teammate experiment and traces, second-hand). For a new model: preflight the node (NUMA quad, NIC health), then fix placement, leg width, leg layout,
P:D ratio in that order, measuring each leg's state (transfer stage, prefill queue, decode KV / pre-allocation wait),
and re-sweep concurrency after every shape change. Much of the 20.7k -> 48.2k path is not shape (kernels, MTP depth,
router, memory); the shape-attributable steps are listed separately in `## Result`.

## Tree position

- Parent handoff: `root` - PD-disaggregated AgentX throughput tuning knowledge tree (distilled from GLM-5.2 on MI355X,
  SGLang + Mooncake RDMA: 20.7k -> 48.2k tok/s/chip).
- Child handoffs (read these for the full recipe, runs and commands):
  - `shape-same-vs-cross-node` - Same-node vs cross-node legs: the KV path decides.
  - `shape-pd-ratio-instances` - P:D ratio and instance count (1P1D, 2P1D, 3P1D, P:D>1, DEP decode).
  - `shape-4plus4-pp4-dpa4` - Best shape: 4+4 PP4xTP1 prefill + TP4/DPA4 EAGLE decode, cross-node.
- Sub-items covered inline (see `## Sub-items`):
  - `shape-baseline-1p1d-dpa` - Baseline: 1P1D P4D4 / P8D8 with TP+DP-attention on both legs.
  - `shape-tp-width` - TP width per leg: wider TP does not raise per-chip throughput (edge `related -> router-r2-decode-demand`).
  - `shape-pd-vs-aggregated` - PD vs aggregated (DPA) serving for agentic traffic (edge `related -> context-resend-decode-radix`).
    - `prefill-delayer-agg` - Prefill delayer, DP spec-prefill coordination, prefill max-running (edge `related -> shape-pd-vs-aggregated`).
  - `gpu-nic-numa-selection` - GPU subset, NIC and NUMA selection per node (edge `related -> rail-pinning`).
- Cross-links of this node itself (tree.final.json): none. Leg-layout handoffs that the shape decision depends on
  live in other branches and are named in the text: `prefill-pp4-tp1` (prefill branch), `decode-dpa-vs-dcp` (decode
  branch), `rail-pinning`, `router-r2-decode-demand`, `concurrency-sweep`, `same-node-hip-ipc`, `context-resend-decode-radix`.

## How to run

Decision guide (the order is what the GLM-5.2 campaign converged on; it is an inference from that campaign, not a
tested universal rule, and the GLM-5.2 numbers below are priors to beat, not targets). `items/command` holds the
preflight probes, shape launch skeletons and per-shape measurement reads; use what helps and skip what does not apply.

Start with the cheap analysis (a shape change costs a full redeploy plus a concurrency re-sweep): name the leg you
expect to bind and the hypotheses the shape change would discriminate, read the code path and the logs/metrics listed
in `## Open directions`, and run the GPU experiment only when its outcome separates those hypotheses. On GLM-5.2 the
arithmetic of the existing logs (eager steps vs the aligned bound, prefill #running-req always 0, transfer_kv stage
p50) settled several questions without a new run.

| step | decision | child / sub-item | measure | decide | GLM-5.2 measured effect |
|---|---|---|---|---|---|
| 0 | GPU subset, NIC, NUMA per node | `gpu-nic-numa-selection` (inline) | sysfs NIC netdev + GID, GPU/NIC NUMA node, PCI address per HIP ordinal, foreign processes on GPUs | use a single-NUMA quad (GPU0-3 or 4-7) whose rails are all healthy | no score A/B; a straddling quad (2-5) was forced by node defects in the first runs |
| 1 | PD or aggregated | `shape-pd-vs-aggregated` (inline) | aggregated: eager (prefill) steps per hour vs the aligned bound, per-rank time in collectives; PD: prefill GPU busy, transfer stage | stay PD when one prefill rank's step stalls all DP-attention ranks and decode ITL dominates the lane cycle | agg TP4+DPA4 best 32,228/GPU (4 GPUs, C64) vs PD 4+4 37,310 (C80), both teammate (second-hand) - different images/dates, uncontrolled |
| 2 | same node or two nodes | `shape-same-vs-cross-node` | transfer_kv stage histogram, per-call sender log (transport, GiB/s, queue wait), TTFT, matched-load TPOT | go cross-node when the same-host transport is slower than RDMA under load | +14.4 / +16.9 % (A2, two G4 replicates vs 3-node same-node mean 21,289); +19.2 % (g3x1) is placement plus OffloaderV2 G3; confounded by node pair, decode NUMA and 4-7 % lower ISL |
| 3 | TP width per leg | `shape-tp-width` (inline) | per-chip score at matched per-GPU load, KV tokens per rank | prefer narrow (TP4) DP-attention instances | TP8 P8D8 C80 19,513 vs P4D4 C40 19,799 (uncontrolled); agg TP8/DP8 23,366 = 74.8 % of agg TP4 31,221 |
| 4 | layout inside each leg | `prefill-pp4-tp1`, `decode-dpa-vs-dcp` (other branches) | prefill queue p90, rank imbalance; decode step, KV, pre-allocation wait | PP4xTP1 prefill when TP/DPA prefill is queue-bound; DPA decode unless DCP buys KV that binds | PP4 prefill +8.8 % (bundle, 27,426 vs 25,197, C56); DPA4 decode over DCP4 +10.3 % (bundle: 34,288 vs 31,076, C80; decode mem 0.88 -> 0.95, graph max 96 -> 64, empty_cache patch dropped; single run each) |
| 5 | P:D ratio and instance count | `shape-pd-ratio-instances` | one prefill instance's req/s ceiling, prefill queue fraction, decode KV / busiest-rank step | fewest prefill instances that do not saturate at the target concurrency | 1P1D +27.7 %/GPU over 2P1D at C64 (teammate); 2P(PP4)+1D C176 38,392 (16 GPUs) |
| 6 | assemble the best shape and stack levers one at a time | `shape-4plus4-pp4-dpa4` | qps, ISL, TTFT/TPOT, decode KV and pre-allocation wait per run | keep a lever only above the noise band vs the named reference | 37,392 (llr1, kit reproduced) -> 48,204 (llr37, mean of 3, C104) = +28.9 % |
| 7 | concurrency | `concurrency-sweep` (other branch) | sweep from below the knee, bracket the peak | re-sweep after every shape change | peak moved C40 -> C52/C56 -> C72-C80 -> C104 |

Knobs the shape decision touches (exact names as used on GLM-5.2; per-child detail in the children):

| knob | values used | where |
|---|---|---|
| `--tp-size N --dp-size N --enable-dp-attention` | 4 or 8 per leg | baseline, TP width, agg |
| `--tp-size 1 --pp-size 4 --disable-overlap-schedule`, `SGLANG_PP_LAYER_PARTITION=20,20,20,18` | prefill of the 4+4 shape | `prefill-pp4-tp1`, `shape-4plus4-pp4-dpa4` |
| `--dcp-size 4` with TP4 EP4 DP1 | decode, rejected vs DPA4 | `decode-dpa-vs-dcp` |
| harness `PREFILL_GPU_DEVICES` / `DECODE_GPU_DEVICES` | `0,1,2,3` (single NUMA); `2,3,4,5` forced by defects; `4,5,6,7` for same-node decode | `gpu-nic-numa-selection`, `shape-same-vs-cross-node` |
| `--disaggregation-ib-device '{"0":"ionic_0",...}'` + `MC_TE_FILTERS` | per-GPU rail map keyed by container-local index | `rail-pinning`, `gpu-nic-numa-selection` |
| kit `PREFILL_WORKERS`, `PREFILL0_GPUS`, `PREFILL1_GPUS`, `DECODE_GPUS` | 1 or 2 prefill instances, 4 or 8 decode GPUs | `shape-pd-ratio-instances` |
| `--chunked-prefill-size` | global, divided by DP size (32768 at DP8 = 4096/rank; at DP4 use 16384 for 4096/rank); not divided under pure TP | baseline, TP width, two-workers-per-node checklist |
| aggregated: `--enable-dp-lm-head --enable-prefill-delayer --prefill-delayer-max-delay-passes 120` | agg only | `shape-pd-vs-aggregated`, `prefill-delayer-agg` |
| score denominator | all P+D GPUs (TP x PP x DCP per instance, summed) | every comparison |

Suggested rule for a shape change: compare it with a named reference at the reference's peak concurrency and at its
own re-swept peak; treat it as a win when the delta clears the measured noise band (same-node C56 band was -3.6 / +2.5 %
over 3 nodes; closed-loop mix drift reached ~6 % in ISL), and check that the leg you meant to relieve actually moved
(transfer stage, prefill queue, decode KV / pre-allocation wait). If several one-knob changes in a row land inside the
noise band, step back to the structural options in `## Open directions` rather than tuning further. The checks here
are a minimum bar; polishing trivia (table formats, exact run labels) is not worth the tokens.

## Result

On GLM-5.2 the shape path went from 20,711 (1P1D P4D4, C40, 2026-09-18) to 48,204 (4+4 PP4 prefill + DPA4 decode,
C104, mean of 3, 2026-10-28). The named shape steps were cross-node placement (+14.4 / +16.9 %, replicated but confounded), PP4xTP1 prefill
(+8.8 %, bundle) and DPA4 over DCP4 decode (+10.3 %, bundle: decode mem 0.88 -> 0.95, graph max 96 -> 64,
empty_cache patch dropped; single run each); the teammate's ratio studies (second-hand) showed one prefill
instance beating two until it saturates (+27.7 % per GPU at C64) and 4+4 beating 4+8 per GPU. Wider TP and the
aggregated (non-PD) mode did not win. Tables below: the children's headlines, the shape history, and pointers to the
inline sub-node tables.

### Children headline comparison

| child | reference | value | delta | concurrency | shape | status | evidence |
|---|---|---|---|---|---|---|---|
| `shape-same-vs-cross-node` | same-node 1P1D P4D4, mean of 3 nodes 21,289 (A2) | cross-node 24,362 / 24,896 (g4x1 / g4x2 = the cross-node C56 runs); 25,376 with OffloaderV2 G3 (g3x1) | +14.4 / +16.9 % (G4, A2); +19.2 % with OffloaderV2 G3 | C56 | TP4/DP4 DPA both legs, EAGLE 5/1/6; transfer_kv p50 ~7.5 s -> ~1.1 s; TPOT 12.5 -> 15.7 ms (more concurrent decode, not a slower step) | kept | experiment (G4 n = 2 + 3-node reference); confounded by node pair, decode NUMA, 4-7 % lower ISL; +4.3 / +6.5 % vs the same-node C52 peak |
| `shape-pd-ratio-instances` | 2P1D (2 x TP4/DPA4 prefill + TP8/DPA8 decode, 16 GPUs) C64 18,202 | 1P1D (12 GPUs) C64 23,241 | +27.7 % per GPU | C64 | SGLang v0.5.22, cold prefill | kept (teammate), P:D>1 / DEP decode open | second-hand, single runs |
| `shape-4plus4-pp4-dpa4` | llr1 37,392 (teammate kit reproduced at C80; teammate 37,310) | llr37 48,204 (mean of 3: 48,713 / 48,103 / 47,795) | +28.9 % | C104 | 1 x PP4xTP1 prefill + 1 x TP4/DP4-attention EP1 EAGLE 3/1/4 decode, cross-node, 8 GPUs | kept (not output-correct under real acceptance) | experiment, simulated acceptance 2.99 |

### Shape history on GLM-5.2 (best point per shape; tok/s/chip = total tokens / all P+D GPUs; simulated MTP acceptance throughout)

| date | label (run id meaning) | shape | GPUs | conc | value | reference / delta | status | evidence |
|---|---|---|---|---|---|---|---|---|
| 2026-09-18 | first AgentX baseline | 1P1D P4D4 cross-node, TP4/DP4 DPA both legs, EAGLE 5/1/6, GPUs 2-5 | 8 | C40 | 20,711 | C32 config 12,448 (six variables differ, not a sweep) | info | experiment, single run |
| 2026-09-19 | P8D8 sweep | 1P1D P8D8 cross-node TP8/DP8 DPA | 16 | C80 | 19,513 | P4D4 C40 19,799 (t2f) / 20,711 | info | inference (uncontrolled) |
| 2026-09-23 | same-node triton + index_share | 1P1D P4D4 same-node | 8 | C40 | 21,032 | cross-node t2f 19,799, +6.2 % (three variables changed) | kept | experiment, single run |
| 2026-10-10 | teammate P8D4 + R2 | P TP8 / D TP4 DPA | 12 | C80 | 23,051 | P8D8 22,521 (16 GPUs), +2.4 % | kept | second-hand, node-confounded |
| 2026-10-11 | v0.5.21 same-node | 1P1D P4D4 same-node, warm protocol | 8 | C40 | 22,114 | v0.5.19 21,032, +5.1 % | kept | experiment (warm mean 21,853) |
| 2026-10-15..20 | teammate aggregated a6b | 1 x TP4+DPA4 mixed instance, no PD | 4 | C64 | 32,228 | B300 Dynamo agg C48 42,047 (-23 %) | info | second-hand (teammate experiment; B300 = InferenceX artifact) |
| 2026-10-21 | same-node C56 reference / g4c1 | 1P1D P4D4 same-node | 8 | C56 / C52 | 21,289 mean of 3 / 23,367 | - | reference | experiment |
| 2026-10-21 | g3x1 cross-node | same config on two nodes, rail i <-> rail i | 8 | C56 | 25,524 (A1) / 25,376 (A2) | same-node mean, +19.2 % (A2) | kept | experiment |
| 2026-10-21 | teammate 4+8 PP4 | 1 x PP4 prefill + TP8/DPA8 decode | 12 | C112 | 29,540 | 1P1D TP4/DPA C88 27,453 | info | second-hand |
| 2026-10-22 | teammate 4+4 PP4 | 1 x PP4 prefill + TP4/DPA4 decode | 8 | C80 | 37,310 | 4+8 C112 29,540: +26.3 % per GPU (own arithmetic; different concurrency) | kept | second-hand |
| 2026-10-22 | teammate 2P(PP4)+1D | 2 x PP4 prefill + TP8 decode | 16 | C176 | 38,392 | cold 2P(TP4/DPA)+1D 35,637, +7.7 % | kept | second-hand |
| 2026-10-23 | ppdc2 (PP4 prefill + DCP4 decode) | 4+4, decode TP4 EP4 DP1 DCP4 | 8 | C72 | 31,128 | - | superseded | experiment |
| 2026-10-23 | ppda1 / ppda3 (PP4 prefill + DPA4 decode, +R2) | 4+4 | 8 | C80 | 34,288 / 36,543 | DCP4 31,076 (+10.3 %, bundle: decode mem 0.88 -> 0.95, graph max 96 -> 64, empty_cache patch dropped; single run each) / ppda1 (+6.6 %) | kept | experiment |
| 2026-10-23 | llr1 (teammate kit reproduced) | 4+4 | 8 | C80 | 37,392 | teammate 37,310, +0.2 % | info | experiment |
| 2026-10-28 | llr37 (best stack, mean of 3) | 4+4 | 8 | C104 | 48,204 | llr1, +28.9 %; vs first baseline 20,711: +132.7 % (most of it not shape) | kept | experiment |

The full shape-path delta (20,711 -> 48,204, +132.7 %) mixes shape, image versions, kernels, MTP depth, router and
memory changes. Shape-attributable steps with a named reference: cross-node +14.4 / +16.9 % (replicated, confounded A/B), PP4 prefill
+8.8 % (bundle), DPA4 over DCP4 decode +10.3 % (bundle: decode mem 0.88 -> 0.95, graph max 96 -> 64, empty_cache
patch dropped; single run each), 1P over 2P +27.7 % per GPU at C64 (teammate), 4+4 over 4+8 +26.3 % per GPU
(teammate, different concurrency). They do not compose multiplicatively (different stacks and dates).

### Inline sub-node runs

See `## Sub-items` for the tables of `shape-baseline-1p1d-dpa`, `shape-tp-width`, `shape-pd-vs-aggregated`,
`prefill-delayer-agg` and `gpu-nic-numa-selection`; machine-readable rows are in `items/result/summary.json`.

Noise and replicates: the same-node reference band was -3.6 / +2.5 % across 3 nodes at C56; the best stack was
replicated 3 times (48,713 / 48,103 / 47,795); most other rows are single runs, and the teammate rows are second-hand.
Aggregated-mode windows swung 22k-37k per 5 minutes (teammate). All throughput numbers use simulated MTP acceptance
(3.61, or 2.99 for K3), which waives correctness; the only exception is the P8D8 C72 row (real acceptance 2.57,
19,327).

## Environment

- Nodes: 8 x AMD MI355X (gfx950, 288 GiB HBM) per node, 2 x EPYC 9575F, GPUs 0-3 + NICs 0-3 on NUMA0 / PCI domain
  0002, GPUs 4-7 + NICs 4-7 on NUMA1 / 0003; 8 RDMA NIC rails (`ionic_0..7`, 400 Gb/s each), rail-isolated (NIC_i
  reaches only NIC_i on the peer), RoCEv2 GID index 1.
- PD shapes: `<prefill-node>` -> `<decode-node>` (cross-node) or `<tuning-node>` (same-node: prefill GPU0-3, decode
  GPU4-7); aggregated shapes on one node (`<node-A>`, `<node-B>`).
- Software by phase: `${IMAGE}` = SGLang-based ROCm image + local patches; SGLang 0.5.19.dev20260917+ga9fb1c3238
  (09-18..09-23), v0.5.21-based (10-09..10-21), 0.5.22.dev20261018+g8dee3f6bdb (10-22..10-28); ROCm 7.2 base;
  Mooncake transfer engine (RDMA, HIP transport for same-host peers); infera Rust router (kv-aware, session affinity,
  R1, R2) with etcd discovery; InferenceX 918524ff AgentX replay (3600 s, 10 warm-up requests per lane).
- Model: GLM-5.2-MXFP4 (`${MODEL_DIR}`): MoE, DSA (sparse MLA + indexer), NextN MTP draft layer; KV fp8_e4m3, page 64.
- Full table in `items/env/environment.md`.

## Watch out

- **Denominators.** Per-chip throughput must divide by all P+D GPUs of the deployment (TP x PP x DCP per instance,
  summed). Shapes with 4 / 8 / 12 / 16 / 20 GPUs are only comparable per GPU, and per-GPU wins of a smaller shape do
  not say it delivers more total throughput.
- **Most shape comparisons are confounded.** P8D8 vs P4D4 changed image, nodes, max-running, index_share and custom
  all-reduce; PD vs aggregated changed image and date; the teammate ratio points are single runs; P8D4 + R2 changed
  node. The same-node vs cross-node A/B is the only replicated shape comparison (same-node n=3, cross-node G4
  n=2). It is still confounded by node pair, decode NUMA placement (GPU0-3 vs GPU4-7) and a 4-7 % lower cross-node
  ISL. The +19-20 % end (g3x1) also changes OffloaderV2 G4->G3 (G3 alone +2-4 %).
- **"TP8 = 2 x TP4" is false.** TP4 and TP8 shard differently; DP-attention ranks share TP coupling; pure TP replicates
  the MLA latent KV (pure TP4 pool 2.49M tokens vs DP4 8.23M total) and does not divide the chunk (chunk 8192 under pure
  TP4 = 1/4 of the DP4 prefill capacity).
- **`--chunked-prefill-size` is global and divided by the attention-DP size** (code read: SGLang v0.5.22-based source,
  `_handle_data_parallelism`, `chunked_prefill_size // attn_dp_size`): 32768 at DP8 showed up as 4096 per rank in the
  live args. A teammate checklist (second-hand) derives from this that a second prefill worker per node at DP4 needs
  16384 to keep 4096 per rank.
- **Same-node is not free locality**: the same-host KV transport (HIP IPC over XGMI in Mooncake) ran ~7x slower than
  cross-node RDMA under load (transfer_kv p50 ~7.5 s vs ~1.1 s; why it is this slow is not established, see
  `same-node-hip-ipc`); verify the transport actually used from the startup / sender log.
- **TPOT rising after a shape change can be more concurrent decode, not a slower step**; use matched-load binning.
- **Peaks move per shape**: re-sweep concurrency; past the knee the drop is a cliff (llr39 C112 -6.3 %).
- **Node defects decide the GPU subset**: a foreign pod on one GPU and a dead NIC (no netdev, all-zero GID in sysfs
  while `ibv_devinfo` still printed a stale GID) forced a NUMA-straddling quad; never relax a free-VRAM check to hide a
  foreign process.
- **HIP ordinal != ROCm-SMI card index**: map by PCI address; Mooncake NIC selection stays keyed on HIP ordinal; the
  per-GPU RDMA map keys are container-local visible indices.
- **CPU affinity**: a base-image `SGLANG_SET_CPU_AFFINITY=1` pinned same-node decode schedulers to wrong-NUMA CPU sets
  identical to the prefill's (code read); the per-leg cpuset fix was prepared and never run - effect unknown.
- **Aggregated mode** (teammate, second-hand): session affinity off cost -70 % (9,694 vs 32,776); a prefill on one DP
  rank stalls the other ranks (traces); DP spec-prefill coordination crashed (HSA out of resources) or lost 9.1 %.
- **Simulated acceptance != correctness**; the best 4+4 stack garbles under real acceptance (see `shape-4plus4-pp4-dpa4`).
- Open: P:D > 1 and DEP (EP + all-to-all) decode were never run on our stack; the external GB300 3xPP4 + DEP8 (12:8)
  point (63,647 at C264, InferenceX) suggests they matter at high concurrency.

## Open directions

GLM-5.2 numbers are priors, not rules. Labels: (open) = not run or not isolated, (inference) = not measured.
- (open) P:D > 1 and DEP decode never ran on our stack; cross-node vs same-node has no clean same-pair A/B (node pair,
  decode NUMA, ISL confound it); straddling vs single-NUMA quad has no score A/B; the per-leg cpuset +
  `SGLANG_SET_CPU_AFFINITY=0` fix was never run; no aligning DP-attention prefill scheduler was tested (1,606 eager
  steps/h vs 984 aligned bound; DP spec-prefill coordination crashed or -9.1 %); the InferenceX prefill flags
  (cuda graph off, max-running 16, default overlap schedule) were not run on MI355X; why same-host HIP IPC is ~7x
  slower than RDMA is open (`same-node-hip-ipc`).
- (inference) Where the conclusions could flip: same- vs cross-node hinges on the same-host transport speed (a faster
  same-host copy path could reverse it; the cause of the slow HIP IPC path is open, see `same-node-hip-ipc`; the
  Mooncake PR #4340 port was already in the slow runs and is a correctness fix, not a speed fix); 1P over 2P holds only until one prefill saturates (more
  cold prefill or a lower hit rate than AgentX's ~95 % pushes toward P:D > 1); TP4 over TP8 rests on pure TP
  replicating the MLA latent KV, so a non-MLA KV layout changes the arithmetic; PD over aggregated rested on
  DP-attention prefill stalls plus 35-45 % busy prefill GPUs at high hit rate.
- If this lever stalls: P:D ratio / DEP decode (`shape-pd-ratio-instances`), decode DPA / DCP / hybrid
  (`decode-dpa-vs-dcp`, `dp2-dcp2-hybrid`), prefill PP (`prefill-pp4-tp1`), async CPU KV tier (`async-cpu-tier`),
  decode prefix reuse (`context-resend-decode-radix`), external recipes (`case-external-references`).
- Cheap analysis before a GPU run on a new model: read (LSP/serena) SGLang `_handle_data_parallelism` (chunk divided
  by attention-DP size), `set_gpu_proc_affinity`, Mooncake `get_ib_devices_for_gpu` and its transport priority (hip
  over rdma); search gh issues/PRs for DEP decode, DP-attention prefill alignment and P:D sizing (GLM-5.2 examples:
  InferenceX PR #3953 B300 recipe, Infera PR #209 (ATOM recipe analysis, second-hand), Mooncake PR #4340); read live server_args of both legs, the
  transfer_kv stage histogram and sender log (transport, GiB/s), prefill #running-req / queue fraction / GPU busy,
  decode KV and pre-allocation wait, per-rank `sglang:cuda_graph_passes` (eager steps vs aligned bound).
- (inference) What decides it: a cap that never binds (prefill #running-req always 0) needs no run; low prefill busy
  and no queue make extra prefill instances unnecessary; KV-bound decode with high pre-allocation wait makes a
  decode-capacity shape (DEP, DCP) decisive; a transfer stage small next to TTFT makes a placement A/B low-value.

## Cross-cutting lessons

1. Shape first, knobs second (inference from this campaign): on GLM-5.2 the largest replicated single step was a
   shape change (cross-node +14.4 / +16.9 %, confounded by node pair, NUMA and ISL), and PP4 prefill (+8.8 %, bundle), 1P vs 2P (+27.7 %/GPU at C64, teammate; one prefill saturated near C88 and 2P1D peaked higher, 35,637 at C176) and 4+4 were
   shape changes too; a shape choice also sets which knobs matter (P8D4 needed KV and decode-pick fixes, then R2, to
   pass P8D8 per GPU).
2. Every shape decision is a statement about which leg binds. Measure per leg (transfer stage, prefill queue fraction,
   decode KV / pre-allocation wait / busiest-rank step) before and after; a shape change that does not move the binding
   leg is noise.
3. Prefer narrow replicated instances (TP4 + DP-attention, PP for long-context prefill) over wide TP; DP-attention
   keeps the MLA KV non-replicated, which is the KV capacity that agentic traffic needs.
4. In DP-attention, rank imbalance is a shape property: one rank's prefill stalls all ranks (aggregated), one hot decode
   rank fills while others idle (PD; balanced by R2 in the teammate P8D4 run). Count requests per rank, not only totals.
5. Placement changes the transport: same-host paths can be slower than cross-node RDMA; check the transport from logs.
6. Peak concurrency is a property of the shape: re-sweep and compare peak with peak.
7. Reproduce the strongest known shape on your own nodes to within noise before stacking on it (37,310 -> 37,392).

## Sub-items

### shape-baseline-1p1d-dpa - Baseline: 1P1D P4D4 / P8D8 with TP+DP-attention on both legs

[specific] The repo baseline was 2P1D P8D8: TP8/DP8/EP1 DP-attention per worker, chunk 32768, mem 0.85, max-running and
graph max BS 64, EAGLE 5/1/6 with simulated acceptance 3.61, prefill KV events for the KV-aware router (code read, no
number). Our starting shape was 1P1D P4D4 cross-node on GPUs 2-5 (forced by node defects, see
`gpu-nic-numa-selection`), TP4/DP4 DPA both legs, EAGLE 5/1/6, prefill HiCache ratio 1.5 write_through, max-running /
graph BS 128, mem 0.85, chunk 32768.

| run | shape | conc | value (tok/s/chip) | reference | status | caveat |
|---|---|---|---|---|---|---|
| first AgentX baseline (09-18) | 1P1D P4D4 cross-node, v0.5.19 | C40 | 20,711.1 (TTFT p50 3.97 s, ITL p50 12.38 ms) | C32 config 12,448.1 | info | six variables differ from C32; custom AR on + sim acceptance - later shown to garble with real acceptance; single run |
| teammate P8D8 (09-22..29) | 1P1D P8D8 TP8/DP8 DPA | C80 | 20,115.59 (original) / 20,517.14 (aligned) total tok/s/GPU | - | info | second-hand; single runs; nodes changed; per-rank KV P 3,143,424 / D 3,003,264 tokens; effective chunk 4096/rank |
| P8D8 live args (09-20) | 1P1D P8D8 | - | live chunked_prefill_size 4096, max_prefill_tokens 16384 (config 32768); 3,143,680 KV tokens and 41.44 GB available per rank at mem 0.85 | - | info | reason not recorded in the run notes; consistent with SGLang dividing the chunk by the attention-DP size (code read, v0.5.22-based source); the 16384 max_prefill_tokens is unexplained |
| same-node triton + index_share (09-23) | 1P1D P4D4 same-node, v0.5.19 | C40 | 21,032 (TTFT p95 20.10 s) | cross-node t2f 19,799: +6.2 % | kept | three variables at once; single run |
| v0.5.21 same-node, warm protocol (10-12) | 1P1D P4D4 same-node, decode mem 0.95, HiCache 450 GB | C40 | 22,114 (warm mean 21,853) | 21,032: +5.1 % | kept | warm 2nd run vs a fresh reference; 1 of 4 warm runs above 22k |

### shape-tp-width - TP width per leg: wider TP does not raise per-chip throughput

[agnostic] Evidence (edge `related -> router-r2-decode-demand`):

| run | shape | value | reference | delta | status | evidence |
|---|---|---|---|---|---|---|
| P8D8 C80 vs P4D4 C40 (matched 5 lanes/GPU) | TP8/DP8 both legs | 19,513 tok/s/chip | P4D4 19,799 (t2f) / 20,711 | not computed | info | inference: images, nodes, max-running, index_share, custom AR differ |
| P8D8 C72, real acceptance 2.57 | TP8/DP8 | 19,327 (ITL 24.01 ms) | - | - | info | experiment |
| teammate P8D4 untuned (D TP4/DP4, 12 GPUs) | P TP8, D TP4 | 19,258.92 total tok/s/GPU | P8D8 22,521.42 | -14.5 % | info | second-hand; decode KV-bound: 2,111,808 KV tokens/rank, 1,597 requests blocked on D KV, TTFT p90 8.5 -> 57.2 s |
| + P-only session affinity, decode graph max bs 64, decode mem 0.90 | P8D4 | 21,081 | 19,259 | +9.5 % | kept | second-hand; three changes combined; D KV/rank +12.6 % |
| + R2 decode demand | P8D4 | 23,051 | P8D8 22,521 (16 GPUs) | +2.4 % on 12 vs 16 GPUs | kept | second-hand; node change confounds; ITL p50 21.1 vs 14.2 ms |
| teammate agg TP8/DP8 (8 GPUs), t8c with 4 tokenizer workers | agg TP8+DPA8 | 23,366 tok/s/GPU (C128) | agg TP4 a4 31,221 | -25.2 % (74.8 %) | rejected | second-hand; t8a OOM at chunk 8192/rank; t8b single tokenizer -> router 502; delayer pending 63-92 % of time |
| teammate agg pure TP4 (no DPA) | agg TP4 | abandoned | - | - | rejected | second-hand; GPU KV 2.49M tokens (MLA latent replicated) vs DP4 8.23M; chunk 8192 gave 1/4 of DP4 prefill capacity |

Rule: prefer narrow (TP4) instances with DP-attention; when a narrow decode leg runs KV-bound, first fix KV capacity
and the decode rank pick (graph bs, mem fraction, R2) before widening.

### shape-pd-vs-aggregated - PD vs aggregated (DPA) serving for agentic traffic

[agnostic] Analytical (teammate, inference): with ~95 % cache hit and ~5 % new tokens per turn, dedicated prefill GPUs
ran 35-45 % busy; each turn re-transfers the full context KV (6.4-6.8 GB) and decode keeps a second full copy that is
not reused across turns (no decode radix under EAGLE; see `context-resend-decode-radix`). PD still gives steadier ITL,
isolation of cold huge prompts and independent tuning per leg. The teammate measured (second-hand) the aggregated alternative on one
4-GPU instance (TP4 + DP4 attention, dp-lm-head, EAGLE 5/1/6 sim 3.61, chunk 32768, max-prefill 8192, max-running 128,
graph bs 64, HiCache 270 GB/rank, kv-aware router + session affinity both):

| round | change | conc | tok/s/GPU | reference | delta | status |
|---|---|---|---|---|---|---|
| a3 | write_through HiCache, delayer 60, mem 0.85 | C48 | 31,605 | B300 Dynamo agg C48 42,047 | -24.8 % | info |
| a3 | same | C64 | 30,027 | - | - | info |
| a4 | write_back + mem 0.92 | C64 | 31,221 | a3 C64 30,027 | +4.0 % | kept |
| a6b | a4 + delayer cap 120 + 4 tokenizer workers + mem 0.90 | C64 | 32,228 | a4 31,221 | +3.2 % | kept (best agg TP4) |
| b4 | b0r stack, session affinity off | C48 | 9,694 | b0r 32,776 | -70 % | rejected |
| B300 reference (InferenceX artifacts) | TP4+DPA4, write_back direct | C24 / C32 / C48 | 29,726 / 37,390 / 42,047 | - | - | second-hand |

B300 recipe facts (official source InferenceX PR #3953, read by the teammate; not reproduced): one 4-GPU TP4+DPA4
instance, session affinity at (worker, dp_rank) level (TTL 3600 s), HiCache write_back direct page_first_direct
270-295 GB/rank (C48 GPU hit 52.3 % + host 42.5 %), KV events disabled (all routes overlap_blocks=0); plain SGLang TP8
peaked at 18,357 at C24 on the same platform.

Mechanism evidence (second-hand: teammate experiment and traces): in a6b C64 there were 1,606 eager (prefill) steps per hour vs a lower
bound of 984 if the prefilling ranks were aligned (772 if also balanced); one rank prefilled alone in 55.0 % of eager
steps. While one rank ran a 665 ms bs-1 EXTEND, the other three spent 65-78 % of the window in collectives. Eager time
per rank-prefill was 387 ms on MI355X a3 vs 246 ms on B300 C48. Method (teammate, second-hand): take the per-second, per-rank `sglang:cuda_graph_passes`
counters (decode vs prefill mode) from the AIPerf `server_metrics_export.json`. In seconds where no rank ran a prefill,
pure decode step = 1 s / steps. B300 C48: 47.5 ms at 5.6 running, decode/eager time 72/28 %. MI355X a3 C48: 65.6 ms
at 7.1 running, 63/37 %. Use it to split decode-kernel time from prefill interruption before choosing kernel vs
scheduling work. With it, the per-decode-step wall gap vs B300 (65.8 vs 104 ms)
split about half from slower pure decode and half from more prefill interruption. Kernel-classification pitfall in the
trace breakdown: `coop_topk_kernel` was first counted as MoE and gluon `fp8_mqa_logits` as sampling.

#### prefill-delayer-agg - Prefill delayer, DP spec-prefill coordination, prefill max-running

[agnostic, mostly aggregated] (edge `related -> shape-pd-vs-aggregated`)

| knob | run | value | reference | delta | status | evidence |
|---|---|---|---|---|---|---|
| `--prefill-delayer-max-delay-passes 20` | a5 C64 | 29,810 | a4 (60) 31,221 | -4.5 % | rejected | second-hand (teammate); alignment rate 57 % -> 14 %, ITL +17 %) |
| `--prefill-delayer-max-delay-passes 120` + mem 0.90 | a6b C64 | 32,228 | a4 31,221 | +3.2 % | kept | second-hand (teammate); same req/s; partly longer inputs; 5-min windows swing 22k-37k) |
| `SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=1` | a7/a7b C64 | crashed (HSA_STATUS_ERROR_OUT_OF_RESOURCES) | - | - | rejected | second-hand (teammate) |
| same + `HSA_NO_SCRATCH_RECLAIM=0`, 2048-token chunks / 8192 chunks | a7c / a7d C64 | 27,607 / 29,307 | a6b 32,228 | -9.1 % (a7d) | rejected | second-hand (teammate); a7d also differs in mem |
| delayer piggyback patch `SGLANG_PREFILL_DELAYER_PIGGYBACK=1` | b2 C48 (same node as a3) | 31,004 | a3 31,605 | -1.9 % | rejected (TTFT trade-off) | second-hand (teammate); other node pair b0r -> b1 +2.7 %; TTFT p90 -24..-46 %, ITL p90 +12-14 % |
| PD prefill `--max-running-requests 16` (InferenceX GB300 prefill flag) | P6b | not run | - | - | rejected | code-read: prefill #running-req is always 0 in our logs, the cap does not bind (inference) |

Other InferenceX GB300 / B300 prefill flags (official source, not run on MI355X here): cuda graph off on prefill,
HiCache write_back with `--hicache-io-backend direct --hicache-mem-layout page_first_direct`, default overlap schedule
and schedule policy, chunk 8192 and mem 0.88 at c264.

### gpu-nic-numa-selection - GPU subset, NIC and NUMA selection per node

[agnostic rule, MI355X specifics] (edge `related -> rail-pinning`)

- Rail survey (experiment): on healthy nodes all 8 `ionic` rails were ACTIVE with a live netdev and a non-zero GID; GPUs
  0-3 + ionic_0-3 sit on PCI domain 0002 / NUMA0, GPUs 4-7 + ionic_4-7 on 0003 / NUMA1; the rail id per NIC index was
  identical on both nodes. Recommendation: a single-NUMA quad (0,1,2,3 or 4,5,6,7) on both nodes, with
  `MC_TE_FILTERS` listing the quad's NICs, so the same-index rail is used automatically with
  `MC_ENABLE_DEST_DEVICE_AFFINITY`. No score A/B of straddling vs single-NUMA quad was run.
- Node defects (experiment, point-in-time): on the first prefill node one GPU was held by a root-owned foreign pod
  (96.94 GB) and one NIC had no netdev and an all-zero sysfs GID[1] while `ibv_devinfo` printed a stale non-zero GID;
  two other nodes had docker masked. The first runs therefore used GPUs 2,3,4,5 (straddling NUMA) with
  `RDMA_DEVICE='{"0":"ionic_2","1":"ionic_3","2":"ionic_4","3":"ionic_5"}'` - keys are container-local visible indices
  (key 0 = physical GPU2 under `HIP_VISIBLE_DEVICES=2,3,4,5`).
- HIP ordinal != ROCm-SMI card index (second-hand, teammate experiment): observed HIP 0->card3, 1->card0, 2->card2, 3->card1,
  4->card7, 5->card4, 6->card6, 7->card5; map free-memory checks via PCI address (cache per boot_id, reject missing or
  duplicate PCI); Mooncake `get_ib_devices_for_gpu` stays keyed on HIP ordinal.
- CPU affinity (code read, not run): `SGLANG_SET_CPU_AFFINITY=1` came from the base image env (SGLang default False);
  it pins by local gpu_id, so same-node decode DPk got the same CPU set as prefill DPk, partly on the wrong socket.
  Measured placement did not track a penalty (migrations r +0.15, SMT co-location 3.2 % of samples). Prepared fix:
  `SGLANG_SET_CPU_AFFINITY=0` + per-leg `docker --cpuset-cpus` halves; `--numa-node` is a no-op on ROCm.
- Two prefill workers per node (teammate checklist, second-hand, not all items validated): keep effective chunk 4096
  per rank (launcher 16384 at DP4), confirm whether max-running / graph args are global or per rank, separate port
  ranges / bootstrap / KV-event ports / IPC ids / cache namespaces, NIC map by physical GPU (the second worker's local
  rank 0 is GPU4), a combined host HiCache quota per node, staggered start, session binding key = worker id + local DP
  rank, and warm each layout with the same flow.

## Sources

- Pack-up glm52-1p1d-samerail-c32-c40 (2026-09-18): README headline, notes §4, results README.
- Pack-up glm52-agentx-c40-realacc (2026-09-18): spec preflight report §2.
- Pack-up glm52-mtp-garbled-decode-rootcause (2026-09-18): config base (RDMA map keys).
- Pack-up glm52.p8d8.agentx-sweep (2026-09-20): environment §2/§8, results sweep_results, analysis hardware_prep §3-4, rdma_map.
- Pack-up glm52-agentx-t2sweep-simacc (2026-09-20): t2 summary, environment fabric.
- Pack-up glm52.samenode-triton-idxshare.c40-full (2026-09-23): README, RESULT.
- Pack-up v0521-1p1d-agentx-c44 (2026-10-12): README, environment, working_process R045/R046, notes §2.
- Repo bench/glm5p2_pd: README, config.sh, config.full.sh, topology.tsv, engine.sh.
- Teammate notes: experiment summary 2026-10-08; P8D8 tracing 2026-09-22; P8D4 optimization 2026-10-08; 3P1D analysis
  2026-10-12 §6; aggregated TP4+DPA single-node study 2026-10-15 (README, prof-a6b timelines and breakdown, agg_rounds,
  decode-vs-prefill summary); B300 Dynamo aggregated analysis 2026-10-15; GPU-mapping review 2026-09-28; session-affinity
  follow-up plan 2026-09-28 §5-6.
- ATOM / Dynamo vs SGLang analysis (2026-10-23): InferenceX SGLang / Dynamo recipes, REPORT §5.1.
- Optimization ledger (2026-10-28): sections B, C, F (P6b).
- Child handoffs: `shape-same-vs-cross-node`, `shape-pd-ratio-instances`, `shape-4plus4-pp4-dpa4`; related handoffs
  `prefill-pp4-tp1`, `decode-dpa-vs-dcp`.
