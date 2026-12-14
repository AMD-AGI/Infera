# Phase 2 (10-09..10-19): v0.5.21 same-node capacity push to 23.8k

## Purpose

This is a **case** node of the GLM-5.2 case study: the second phase of the campaign, in which the same-node 1P1D P4D4
deployment (prefill GPUs 0-3 and decode GPUs 4-7 of ONE 8 x MI355X node, KV over HIP IPC/XGMI) was migrated from
SGLang v0.5.19 to v0.5.21 and then pushed from 22,114 to 23,771 tok/s/chip on the AgentX agentic trace workload.
It is a worked example and a differential reference, not a lever. Transferability: **[specific]** (numbers, node,
image); the sequence of moves and the reasons they were made are **[agnostic]** method.

The phase in one line: bring-up of the new engine (a 27-entry debug ledger, R001-R027) -> a warm-stack measurement
protocol (A1 fresh unscored, flush, A2 scored) that by itself made the "22k" -> a capacity + concurrency recipe q1
(decode max running 96, prefill mem 0.88) peaking at C48 (22,306) -> a Little's-law read and a synthetic
expert-truncation probe that both pointed at **prefill device KV (prefix-cache) capacity** -> more prefill memory
(pf90, 23,127) -> weight offload to buy more prefill KV (OffloaderV2 G4, ofg4b 23,771). Decode admission policies
(runshare in-flight KV cap, `prefill_complete` late allocation) and the HiCache `write_through_selective` policy were
tried and rejected.

Takeaway for a new model:
1. Bring the new engine up with a relaxed config first, then restore the target config one group at a time; most of
   the bring-up engineering was worth ~0 throughput, so do not expect the migration itself to pay.
2. Fix the measurement protocol before tuning: on this stack the first run on a fresh stack was ~10 % slower than the
   second (C40 fresh band 19,335-20,371 vs warm 21,681-22,114; e2g A1 19,640 vs A2 22,114 = -11.2 %). Compare A2
   with A2, A1 with A1.
3. Raise per-DP running caps above the observed peak, then sweep concurrency on one warm stack; read qps, mean ISL and
   TTFT, not only the score.
4. When TTFT (prefill queue + KV send) grows with concurrency while decode residence stays flat, suspect prefill-side
   capacity; confirm causally (capacity probe with a capped control) before investing.
5. Buy prefill KV with memory levers in order of cost: `--mem-fraction-static`, then weight offload. Each of these
   gave a few percent; none of them changed the shape. The next phase's first point came with a shape change
   (cross-node prefill -> decode over RDMA, g3x1 25,524 = +7.4 % over 23,771, together with other recipe changes, so
   not attributable to the KV path alone; see `case-crossnode-g3x1`).

## Tree position

- Parent handoff: `glm52-case-study` (GLM-5.2 case study: the 20.7k -> 48.2k climb), under `root`.
- Child handoffs: none.
- Siblings (same parent, for the timeline): `case-v0519-start` (Phase 1, before this) and `case-crossnode-g3x1`
  (Phase 3, after this).
- Sub-items covered inline (no separate tree nodes): the v0.5.21 bring-up round chain (c44a..e2c), the e2g/q1 baseline
  recipe, the warm-stack result, the q1 concurrency sweep, the Little's-law residence read, the prefill-memory series
  (pf88/pf90/pf92), the OffloaderV2 ratio sweep and its C56/C64 points, the rejected items of the phase (runshare v1/v2,
  `prefill_complete`, `write_through_selective`, HiCache 360/50), the unattributed pc48 gap, and the v0.5.19 vs
  v0.5.21 attribution table.
- Cross-links (edges from the tree):
  - `exercised -> version-migration` (the v0.5.19 -> v0.5.21 bring-up method was developed here)
  - `exercised -> prefill-kv-capacity` (the phase found and exploited the prefill-KV limiter)
  - `exercised -> offloaderv2` (G8/G4/G3/G2 sweep, best ofg4b)
  - `exercised -> decode-admission-policy` (runshare and `prefill_complete`, both rejected)
- Related nodes where the details live (read these for the lever itself): `warm-stack-protocol`,
  `capacity-probe-truncation`, `prefill-mem-fraction`, `prefill-complete-policy`, `runshare-inflight-cap`,
  `hicache-size`, `hicache-write-policy`, `hicache-host-pool`, `samenode-pid-collision`, `same-node-hip-ipc`,
  `concurrency-sweep`, `shape-same-vs-cross-node`, `index-share-maf`.

## How to run

This node is a case, so "how to run" means: how to replay this phase's procedure on a new model and engine version.
`items/command` holds the launch recipe of the phase's reference stacks (e2g / q1 / pf90 / ofg4b) in placeholder form
plus the measurement and read-out commands.

The procedure below is what was done here, generalized. Treat it as guidance and adapt it: the GLM-5.2 numbers are
priors, and the decision rules are the ones used in this phase, not gates. Keep the safety and correctness points
(simulated acceptance is not correctness; verify that a knob reaches the running process). Steps 7-8 cost GPU hours
per arm, so start them with the cheap analysis of step 0 (detailed in `## Open directions`).

| Step | What | Knobs / commands | Read | Decision rule used here |
|---|---|---|---|---|
| 0 | Analysis before a costly capacity run | read the engine's pool sizing and admission code (see Open directions), search upstream issues/PRs, read the existing `/metrics` and startup logs | `max_total_num_tokens` per DP, GPU/CPU prefix hit, per-stage residence | run an arm only when it can separate named hypotheses (e.g. "prefill KV binds" vs "KV send binds") |
| 1 | Relaxed bring-up on the new engine | smaller HiCache (`--hicache-ratio 1.5`, ~154 GB), decode mem 0.85, optional features off (fused DSA indexer off) | full AgentX run passes: `AgentX passed`, 0 memory-access faults, 0 tracebacks | pass -> step 2; fail -> no-model micro-repro of the failure (see `version-migration`) |
| 2 | Restore the target config one group at a time | HiCache 450 GB/rank, decode mem 0.95, fused indexer on (= v0.5.21 default) | same pass criteria at the target concurrency | localize every new failure to one group before continuing |
| 3 | Fix the protocol | A1 = first run on a fresh stack (unscored), `POST /flush_cache` decode then prefill, A2 = second run (scored) | A2 score; spread of 4 warm runs | compare A2 only with A2 |
| 4 | Lift running caps | decode `--max-running-requests 96` (24 per DP rank at DP4); check the observed per-DP running peak in decode `/metrics` | per-DP `num_running_reqs` max vs cap | aim for a cap above the observed peak (C48 DP3 ran 18 > the old 16/DP) |
| 5 | Concurrency sweep on one warm stack | client `CONC` 44 / 48 / 52 as consecutive runs on one stack | score, qps, mean ISL, TTFT mean/p95, decode token usage, prealloc queue | keep the knee (C48 here) |
| 6 | Locate the limiter | 5 s `/metrics` sampler; Little's law per stage (queue, KV send, decode running) | stage residence vs concurrency | the stage whose residence grows is the limiter (prefill queue + KV send here) |
| 7 | Causal capacity probe (optional) | synthetic weight-reduced checkpoint on one leg + capped-KV control (`capacity-probe-truncation`) | score vs per-DP KV pool | upper bound of a capacity lever |
| 8 | Buy prefill KV with real levers | prefill `--mem-fraction-static` 0.88 -> 0.90 -> 0.92; OffloaderV2 `--offload-group-size G --offload-num-in-group 1 --offload-prefetch-step 1 --offload-mode cpu` (+ the `is_shuffled` patch) | `max_total_num_tokens` per DP from the startup log, GPU/CPU prefix hit, TTFT, score | keep if A2 score >= reference and correctness suite passes |
| 9 | Re-sweep concurrency after the stack change | C48 / C56 / C64 | as step 5 | here every C56 point was below every C48 A2 point |

## Result

Score = AgentX full mode, 3600 s profiled window, `request_metrics.throughput.per_gpu.total_tput_tps` (tok/s/chip,
8 GPUs). All runs: same-node 1P1D P4D4, TP4 + DP4 DP-attention on both legs, EP1, triton DSA both legs, fp8_e4m3 KV,
EAGLE 5/1/6 with `SGLANG_SIMULATE_ACC_LEN=3.61` (correctness waived by construction), KV over Mooncake HIP IPC.
Every row is n = 1 unless stated; the node changes between many rows (node-A ... node-L are distinct hosts).

### Anchor timeline (the phase in 9 numbers)

| Date | Run | What changed | Conc | Score | Delta | Status | Evidence |
|---|---|---|---|---|---|---|---|
| 09-23 (Phase 1) | v0.5.19 triton + index_share | starting reference (fresh stack) | 40 | 21,032 | ref | reference | experiment |
| 10-10 | e1c | v0.5.21 relaxed config passes (fresh) | 40 | 21,049 (168,389 total) | +0.1 % vs 21,032 | info | experiment |
| 10-10 | e2c | v0.5.21 target config passes (fresh) | 44 | 20,524 | - | kept (target pass) | experiment |
| 10-11 | e2g A2 | same config, warm-stack protocol (A1 was 19,640) | 40 | 22,114 | +5.1 % vs 21,032 | kept | experiment |
| 10-12 | q1 A3 | + decode max running 96, prefill mem 0.88 | 48 | 22,306 | +0.9 % vs e2g | kept | experiment |
| 10-13 | x8p A2 | synthetic: prefill 8 experts, prefill KV +50.8 % | 48 | 25,905 | +16.1 % vs q1 | info (probe, not faithful) | experiment |
| 10-14 | pf90 A2 | prefill mem 0.88 -> 0.90 (real model) | 48 | 23,127 | +3.7 % vs q1 | kept | experiment |
| 10-15 | ofg4b A2 | + OffloaderV2 G4K1 step 1 on prefill | 48 | 23,771 | +2.8 % vs pf90 (different node) | kept (phase best) | experiment |
| phase total | ofg4b A2 vs e2g A2 | all of the above | 40 -> 48 | 22,114 -> 23,771 | +7.5 % (+13.0 % vs 21,032) | - | experiment (n = 1 each, different nodes) |
| 10-15..19 | ofg2h21 A2 | G2K1, C56, decode tok/detok 4/4 | 56 | 21,780 | below every C48 A2 | info | experiment |

### Bring-up (v0.5.19 -> v0.5.21, 10-09..10-10)

Round chain: c44a..c44e (10-09, all failed) -> e1a..e1c (relaxed) -> e2a..e2c (target). Five blockers, each fixed and
kept; throughput effect of all of them together ~0 (attribution table below).

| Ledger | Failure | Fix (kept) | Evidence |
|---|---|---|---|
| R001 | prefill scheduler wedged after the first `/health` 200: the kv-events publisher's metrics PUSH connects to an endpoint nothing binds, a blocking ZMQ send hangs the event loop | runtime mount: NOBLOCK send, drop on EAGAIN | experiment + code-read |
| R003 | Triton LLVM abort in the hand-built absorb-bmm config at M=256 | runtime mount: config returns None (v0.5.19 behaviour) | experiment |
| R004 (H2) | decode memory-access fault with `index_share_for_mtp_iteration=true` | `--json-model-override-args {"index_share_for_mtp_iteration":false}`; cost ~0.3 % (second-hand); root-caused and fixed in Phase 3, see `index-share-maf` | experiment |
| R008/R010 (H1) | prefill fault past host slot 6,118,144: HiCache host pool > 256 GB registered in chunks, kernels translate only the base pointer | `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512` (one registration) | experiment + code-read |
| R012/R020/R022 | one leg dies at RCCL/IPC init: PID-namespace collision of two containers on one host | decode container PIDs offset by 30000 (`--pid host` was denied by the cluster's docker policy) | experiment (see `samenode-pid-collision`) |
| R015 | `Address already in use`: fixed derived ports inside the other leg's ephemeral range | all fixed ports < 30000 | experiment |
| R018/R019 | Mooncake HIP IPC interior-registration misplacement (KV lands ptr - base bytes off) | Mooncake PR #4340 ported into the image | experiment (GPU te_pair test); not exercised by this config (`interior=0`), kept anyway |

Passing rounds (single runs):

| Round | Config | Conc | ok / err | Total tok/s | TTFT p50 / p95 s | ITL p50 ms |
|---|---|---|---|---|---|---|
| e1c | relaxed: HiCache ratio 1.5 (~154 GB), decode 0.85, fused indexer off | 40 | 4174 / 2 | 168,389 | 2.85 / 17.6 | 13.2 |
| e2b4 | target minus fused indexer | 44 | 4138 / 1 | 162,774 | 5.41 / 30.5 | 14.0 |
| e2c | target (fused DSA indexer on) | 44 | 4179 / 2 | 164,194 (20,524/chip) | 4.63 / 28.65 | 14.7 |

### Warm-stack protocol (10-11..10-12)

| Run | Stack state | Score | TTFT mean / p95 s | TPOT ms |
|---|---|---|---|---|
| e2g A2 | warm (2nd run, flushed) | 22,114 | 5.30 / 19.21 | 12.1 |
| e2i R2 | warm (decode debug agent on) | 21,921 | 5.83 / 19.37 | 12.3 |
| e2c C40 | warm (after a C44 run) | 21,696 | 5.61 / 20.05 | 12.2 |
| e2j R2 | warm (+ decode host-variant, graph bs 1..16) | 21,681 | 5.21 / 16.57 | 12.4 |
| e2g A1 | fresh (1st run, same stack as A2) | 19,640 | 7.61 / 28.70 | 14.3 |

Warm mean of 4 = 21,853, spread -0.8 ... +1.2 %. Fresh band on the same node 19,335-20,371. The fresh penalty was
measured as a +7-12 % decode-step slowdown at matched load and localized by a kineto trace to a ~9 ms/step whole-GPU
idle gap (cross-stream dependency wait); **mechanism open**. Exception: e2d (fresh, index_share true) 21,383 with no
penalty. Details: `warm-stack-protocol`.

### Attribution: what made "22k" (inference, see caveats)

| Lineage step | Score | Protocol | Note |
|---|---|---|---|
| v0.5.19 cross-node t2f (tilelang DSA) | 19,799 | - | Phase 1 |
| v0.5.19 same-node, triton DSA both legs + index_share true | 21,032 | fresh | +12.5 % with triton (Phase 1) |
| v0.5.21 e1c relaxed | 21,049 | fresh | +0.1 % |
| v0.5.21 target C44 | 20,347 / 20,524 | fresh | e2b4 / e2c |
| v0.5.21 e2g A2 | 22,114 | warm | the protocol |

Reading [inference]: the engineering that made v0.5.21 run (chunk-register 512, Mooncake #4340 port, PID offset,
non-blocking kv-events, absorb-bmm mount, index_share false) is ~0 throughput, and the 22,114 headline is mostly the
warm protocol. "v0.5.21 itself ~0" is confounded (e1c ran without index_share, on another node than the v0.5.19 run),
so state it as "within noise", not as zero.

### Capacity and concurrency (10-12, q1 recipe)

| Run | Node | Change vs e2g recipe (HiCache 450, decode 0.95, max running 64) | Conc | Score | qps | Mean ISL | TTFT mean / p95 s | Status |
|---|---|---|---|---|---|---|---|---|
| e2g A2 (ref) | node-A | - | 40 | 22,114 | 1.181 | 148.7k | 5.30 / 19.2 | reference |
| X1 | node-A | e2j stack, 3rd run | 44 | 21,773 | 1.207 | 143.3k | 9.02 / 30.6 | info |
| k1 A2 / A1 | node-A | HiCache 360 | 44 | 21,342 / 20,729 | 1.186 | 143.0k | 8.55 / 28.9 | rejected (keep 450) |
| q1 A1 | node-B | decode max running 96, prefill mem 0.88 (fresh) | 44 | 21,433 | 1.195 | 142.5k | 5.91 / 19.1 | info |
| q1 A2 | node-B | same, warm | 44 | 21,862 | 1.208 | 143.7k | 7.79 / 28.2 | kept |
| **q1 A3** | node-B | same, 3rd run on stack | **48** | **22,306** | 1.220 | 145.3k | 11.97 / 38.2 | kept (best of 10-12) |
| q1 A4 | node-B | same, 4th run | 52 | 21,418 | 1.256 | 135.5k | 15.82 / 52.0 | info (past the knee) |

- C52 raised qps +3 % but mean ISL fell -6.7 % and TTFT grew ~4 s per +4 lanes; first decode prealloc admission
  block appeared at C52; 0 retractions anywhere.
- Little's law on 5 s `/metrics` (q1, C44/C48/C52): prefill queue residence 2.0 / 3.6 / 5.2 s, KV send
  (prefill in-flight) 4.5 / 6.5 / 8.2 s, decode transfer queue (waiting for KV to arrive) 7.0 / 11.0 / 15.0 s, decode
  prealloc ~0 s, decode running residence ~12-13 s flat (mean running ~15 over 4 DPs). Prefill per-batch hit 0.71 /
  0.63 / 0.57; the 450 GB host pool full after ~50 / ~36 / ~30 min. Reading [inference, the pack-up's own reading]:
  the prefill side (queue + KV send / transfer) is the limiter, not decode compute. Note that at C40 on the e2g stack
  the same team had read the score as decode-step bound (decode busy 93-96 %); the limiter moved with the recipe and
  concurrency.
- At C48 the decode KV also got tight (per-DP token usage max 0.99 on DP1) with 0 retractions.
- Decode radix cache (would cut the whole-context KV re-send of every turn; ~7.5-8 GB per request per the next
  phase's task note, not measured in this phase) is blocked by EAGLE in v0.5.21 (`pd_disaggregation_hook.py:97-113`, code read). See `context-resend-decode-radix`.

### Capacity probe and prefill memory (10-13..10-14)

Details and full table in `capacity-probe-truncation`. Summary at C48 A2 (score orders with prefill KV per DP rank;
the reading "prefill device KV binds at C48" is [inference]: one run per arm, different nodes, and the reduced leg
also changes MoE compute and weights; the source marks it not proven):

| Run | Node | Prefill KV tokens / DP | Score | Note |
|---|---|---|---|---|
| q1 A3 | node-B | 2,433,088 | 22,306 | real model, prefill mem 0.88 |
| x8pc | node-G | 2,433,088 (capped) | 22,489 | prefill 8 experts, KV capped: control = baseline |
| pf90 | node-C | 2,541,376 | 23,127 (A1 21,859) | real model, prefill mem 0.90 |
| pf92 | node-D | 2,649,600 | A1 23,003 (A2 lost to a node failure) | real model, prefill mem 0.92 |
| x8d2 | node-G | 2,433,088 (decode KV 3,670,016, +32.9 %) | 23,591 | decode 8 experts: +5.8 % only |
| x128p | node-D | 3,318,400 | 25,297 | prefill 128 experts (180 empty-content errors per run) |
| x8p | node-E | 3,670,016 | 25,905 | prefill 8 experts |

Prefill memory per DP rank (startup log; values as printed, labelled GB): available before weights 278.42, weights
119.84, after weights 158.58. Free after the KV pool: 0.88 -> 33.18, 0.90 -> 27.70, 0.92 -> 22.21. pf92 completed A1
at 22.21 GB free with no OOM. pf94/pf93 were prepared, never run. Estimated ceiling ~0.92-0.93 [inference]; even 0.94
would add only ~13 % prefill KV over 0.88 [inference], while the synthetic arms needed +36-51 % for 25-26k, which is
what motivated weight offload.

### OffloaderV2 on the prefill leg (10-14..10-19)

Prefill experts (w13/w2) of every G-th MoE layer in pinned host memory, K=1, prefetch step 1, `is_shuffled` patch on
in every offload round. Correctness suite (23 tests: smoke greedy+sampled, needle 8k-256k x 3 depths, 5-fact 100k)
passed 23/23 at G8, G3 and G2 (suite only, not a logit diff). At G4 (the kept ratio; correctness round ofg4c on
another node) it was 22/23: `needle_128k_d50` [sampled] ended by length with empty content (log read for this
handoff; cause not established; pf90 without offload, cx90, also failed one 128k needle by max_tokens). No unpatched
offload round was run, so what the `is_shuffled` patch changes is not shown by experiment here. Details: `offloaderv2`.

| Setting | MoE layers offloaded / rank | Weights after load GB | Prefill KV tokens / rank | vs pf90 |
|---|---|---|---|---|
| none (pf90) | 0 | 119.84 | 2,541,376 | - |
| G8K1 | 9 | 110.77 | 2,717,696 | +6.9 % |
| G4K1 | 19 | 99.40 | 2,938,752 | +15.6 % |
| G3K1 | 26 | 91.50 | 3,092,288 | +21.7 % |
| G2K1 | 39 | 76.78 | 3,378,496 | +32.9 % |

| Run | Node | Offload | Decode tok/detok | Conc | A1 | A2 (scored) | A2 TTFT mean / p95 s | A2 GPU / CPU hit | Status |
|---|---|---|---|---|---|---|---|---|---|
| pf90 (ref) | node-C | none | 1/1 | 48 | 21,859 | 23,127 | 9.30 / 28.76 | 0.860 / 0.071 | reference |
| ofs0 | node-C | G8K1 | 1/1 | 48 | 22,380 | 22,825 | 9.75 / 30.51 | 0.887 / 0.049 | neutral (A1 +2.4 %, A2 -1.3 %) |
| **ofg4b** | node-F | G4K1 | 1/1 | 48 | 22,506 | **23,771** | 9.71 / 28.77 | 0.925 / 0.018 | kept (phase best; within what the kit can attribute) |
| ofg3b | node-H | G3K1 | 1/1 | 48 | 22,484 | 23,200 | 10.78 / 29.35 | 0.936 / 0.010 | info |
| ofg2 | node-I | G2K1 | 1/1 | 48 | 21,157 | aborted | - | - | void |
| ofg4b A3 | node-F | G4K1 | 1/1 | 56 | - | 21,744 (3rd use of stack) | 20.04 / 51.99 | 0.857 / 0.067 | info |
| ofg3h2 | node-K | G3K1 | 4/4 | 56 | 20,559 | 21,310 | 20.27 / 58.47 | 0.882 / 0.048 | info |
| ofg2h21 | node-J | G2K1 | 4/4 | 56 | 19,650 | 21,780 | 21.13 / 54.37 | 0.918 / 0.019 | info |
| ofg4h5 | node-J | G4K1 | 4/4 | 64 | 18,192 | 18,535 | 35.10 / 80.49 | 0.737 / 0.165 | info |
| ofg3h14 | node-J | G3K1 | 4/4 | 64 | 17,669 | 18,333 | 35.57 / 88.68 | 0.773 / 0.131 | info |
| ofg2h22 | node-J | G2K1 | 4/4 | 64 | 17,605 | 18,392 | 37.26 / 81.33 | 0.837 / 0.073 | info |

- No like-for-like no-offload run exists at C56/C64 (the user chose not to run one); the gain of offload over no
  offload at high concurrency is **open**. At C48 the A2 spread G4/G3/none (23,771 / 23,200 / 23,127) is on three
  different nodes and is not attributable.
- C64 points for G2/G3/G4 are within 1.1 % of each other (same node); C64 is ~15 % below C56 for G2 on the same node.
- Node effect is open: G2 C56 A1 was 19,746 / 19,650 on node-J (two allocations) vs 21,766 on node-L.
- 26 rounds were lost to preemption in the C56/C64 window; of 11 holds on one partition, 10 ended after 20 min 00-03 s
  of run time and one at 31 min 30 s (partition preempt-exempt time 1200 s), so none of them reached a bench; all scored C56/C64 points came from a
  second partition.

### Rejected or neutral in this phase

| Item | Result | Reference | Caveat | Status |
|---|---|---|---|---|
| runshare v1 (decode in-flight KV cap 0.5, FIFO break), C40 | A2 21,271 (-3.8 %), TTFT 6.17 vs 5.30 s | e2g A2 22,114, same node | n = 1; warm spread on that node ~2 % | rejected |
| runshare v2 (skip + 5 s anti-starvation), C40 | A1 20,680 (top of the fresh band); warm A2 never run | fresh band 19,335-20,371 | driver host lost | open -> later rejected |
| runshare v2 at C56 / C64 (tb56 vs tb56n, node-D) | 17,611 vs 18,016 (-2.2 %); 15,070 vs 15,108 (-0.3 %) | same node, no patch | HiCache ~154 GB, mem 0.88 | rejected |
| `prefill_complete` decode allocation (pc48b vs pc48e, node-E) | A2 20,002 vs 19,158 (+4.4 %); A1 18,225 vs 19,313 (-5.6 %) | same node, policy `early` | signs disagree; both >10 % below q1; needs a 1-line attn-DP validation fix; forces prefill HiCache write_back | rejected (user abandoned the path) |
| `prefill_complete` at C64 (pc64) | A1 10,480, TTFT 82.8 s, GPU hit 0.493 | pc48b A1 18,225 | first smoke request hung 300 s (cause not established) | rejected |
| HiCache `write_through_selective` (wts48, node-F) | A2 21,226 (-4.8 %) | q1 A3 22,306 | node and image build differ; A1 cut at ~50 min | rejected |
| `write_through_selective` at C64 (wts64) | 8,681, TTFT 107.15 s mean | wts48 21,226 | 3rd bench on the stack; warm-up alone took 5,354 s | rejected |
| HiCache 360 vs 450 GB/rank (k1, C44) | A2 21,342 | X1 21,773 / q1 A2 21,862 | different nodes for q1 | rejected (keep 450) |
| HiCache 50 vs 450 GB/rank (hc50, C40) | A2 20,112 (-9.1 %) | e2g A2 22,114 | node + image build differ; says size matters, not that bigger helps | info |
| decode `--tokenizer-worker-num 4` (tw90, same node as pf90) | A1 22,231 (+1.7 %), A2 22,597 (-2.3 %) | pf90 21,859 / 23,127 | opposite signs, n = 1 | neutral (later made a standing rule with detok 4, unrelated to a measured gain here) |
| decode cuda-graph bs 1..16 + host variant (e2j) | warm R2 21,681 | warm band 21,681-22,114 | - | neutral |
| index_share true on v0.5.21 (e2d, fresh) | 21,383, no fresh penalty | - | decode MAF history at C44 -> kept false | deferred to Phase 3 |

### Open in this phase: the pc48 gap

Both `prefill_complete` arms (pc48b/pc48e) ran 10-14 % below q1 (19,158-20,002 vs 22,306). They differ from q1 in
HiCache write policy (write_back vs write_through), HiCache size (370 vs 450), decode mem (0.96 vs 0.95), node and run
position. None of the proposed split runs (pc48e with write_through; 450 vs 370 at fixed policy; decode 0.95 vs 0.96)
was run, so the gap is **unattributed**. Lesson: avoid stacking a feature A/B on top of several recipe changes against
the best reference.

Noise band and replicates: warm C40 replicates on one node spanned 21,681-22,114 (4 runs, -0.8 ... +1.2 % around the
mean); fresh C40 on that node 19,335-20,371 (~5 %). Everything else is n = 1, mostly on different nodes; node-to-node
spread was not measured in this phase (elsewhere in the campaign it reached ~9-10 % with identical argv, see
`noise-replicates`). Differences below ~3 % between rows on different nodes are not resolvable.

## Environment

See `items/env/environment.md`. Summary: one node of 8 x AMD MI355X (gfx950, 288 GiB HBM each), 2 x 64-core EPYC,
2.7 TiB RAM; prefill GPUs 0-3 (NUMA 0), decode GPUs 4-7 (NUMA 1), router and etcd on the same host; KV over
Mooncake HIP IPC/XGMI (no NIC). `${IMAGE}` = SGLang v0.5.21-based ROCm image + local patches (base
`lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261008`; server reports `0.5.21.dev20261008+g11b1fb21de`), torch
2.9.1 + ROCm 7.2.0, triton 3.7.0, aiter `0.1.23.dev183+ge7d2453f2`, Mooncake faae8dd4 + PR #4340 port. Model
GLM-5.2-MXFP4 at `${MODEL_DIR}`. Workload AgentX via InferenceX @ `918524ff94045b3f091115f1051c22a8588edf2b`, dataset
`semianalysisai/cc-traces-weka-062126`, full mode 3600 s, warm-up 10 per lane. Engines launched by the Infera
launcher (`python3 -m infera.engine.sglang`), Infera Rust router (kv-aware).

## Watch out

- **Simulated acceptance is not correctness.** Every score here used `SGLANG_SIMULATE_ACC_LEN=3.61`; smoke output is
  garbled by design. Only the 23-test suite (cx90 22/23 on pf90; 23/23 on G8/G3/G2 offload; 22/23 on G4) touched
  correctness.
- **Fresh vs warm.** A1 and A2 differ by ~10 % on this stack (C40: fresh 19,335-20,371 vs warm 21,681-22,114); a "version gain" or "knob gain" that compares a warm
  run with a fresh one is the protocol. Later concurrency points were 3rd/4th runs on the same stack (run position is
  a confound).
- **Node confounds everywhere.** q1 on node-B vs e2g on node-A; pf90 node-C; ofg4b node-F (which also ran its own
  image build). The phase best 23,771 is n = 1 and is within what the data can attribute vs pf90 23,127 and ofg3b
  23,200.
- **Score ~ qps x mean ISL.** Raising concurrency raised qps but lowered mean ISL and grew TTFT; at C52 the score fell.
  Read the three together.
- **Multi-variable arms.** The pc48 arms changed policy, HiCache size, decode mem and node at once; their 10-14 % gap to
  q1 is still unexplained.
- **`MC_DISABLE_HIP_TRANSPORT=1` did not decide the transport.** The harness set it on both legs, yet HIP IPC
  carried the KV (selected by `MC_TE_FILTERS` naming no RDMA device). That the name is read nowhere in Mooncake
  faae8dd4 is a code read recorded in `same-node-hip-ipc` (a teammate's config comparison says the same,
  second-hand); not re-verified for this handoff. Verify every env var against the code of the exact component
  version; see `mooncake-ionic-limits`.
- **A remembered knob is not an applied knob.** The v0.5.19 recipe "named" `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB` in
  a variable the launcher ignored; diff against the live container command of the proven run, not its README.
- **Operations cost the phase many runs.** HiCache-450 stacks took 20-35 min to release VRAM after stop (gate on
  idle GPUs twice); fixed `sleep 86400` holds ended at 24 h; preemptible allocations were cancelled after ~20 min;
  shared NFS quota and login-host memory limits killed drivers; a reused JIT cache with missing aiter `.so` plus a
  stale lock hung the PD warm-up. See `vram-teardown`, `cluster-preemption`, `storage-host-limits`, `jit-cache-warmup`.
- **Open questions:** mechanism of the fresh-stack decode penalty; offload vs no offload at C56/C64; node effect
  (19.7k vs 21.8k for one config); x128p empty-content errors; pc64 first-request hang.

## Open directions

- **Not tried or not isolated here:** offload vs no offload at C56/C64 (no like-for-like run); the pc48 gap split runs
  (write policy, HiCache 370 vs 450, decode 0.95 vs 0.96); pf92 A2 and pf93/pf94 (prepared, not run); a `prefill_complete`
  A/B at C52/C56 where decode KV got tight (usage max 0.98-0.99); upstream #43442 / #43719 (not in the image); the R3
  candidates xferfix (room-sharded send queue), prefill chunk 16384/DP, HiCache 500 GB and DP load balance
  (`PD_DP_RANK_AFFINITY=0`, decode lockstep pads to the busiest DP 1.46-1.6x, second-hand; needs a KV checksum first).
- **When the conclusion could flip [inference]:** "prefill device KV binds at C48" depends on high prefix reuse and on
  the same-node HIP IPC path (KV send was the largest TTFT phase); at P8D8 more prefill KV was neutral (teammate). With
  low reuse, a cheaper KV path, smaller weights (more free HBM) or a decode-bound regime, re-diagnose before buying KV.
- **If this lever stalls:** several steps here (G8/G3 offload, tok/detok 4, HiCache size) landed inside the ~2-3 %
  node band. Step back to the shape: cross-node legs (`shape-same-vs-cross-node`, `case-crossnode-g3x1`), PP prefill
  (`prefill-pp4-tp1`), P:D ratio / DEP decode (`shape-pd-ratio-instances`), decode prefix reuse
  (`context-resend-decode-radix`), async CPU KV tier (`async-cpu-tier`). Keep some budget for one of these.
- **Cheap analysis first (code, upstream, logs):** read pool sizing (`host_memory.py`, `pool_host/base.py`,
  `memory_hook.py`), admission/extra slots and the `prefill_complete` validation (`pd_disaggregation_hook.py`,
  `_validate_prefill_complete`, `handle_deprecated_dp_attention` in `parallel_hook.py`) and the policy check in
  `disaggregation/common/conn.py` with LSP/serena; search upstream PRs like #40703 / #43442 / #43719 and Mooncake #4340;
  verify every env name in code (`MC_HIP_STREAM_PRIORITY`, proposed here, is read nowhere: see `mooncake-ionic-limits`).
  Read `max_total_num_tokens` per DP, GPU/CPU hit and Little's-law stage residence from 5 s `/metrics`. If residence
  does not grow in the prefill queue / KV send with CONC, a prefill-KV run is unnecessary; if it does, a capped-KV
  control vs a larger-KV arm on one node is the decisive experiment.

## Sources

- Pack-up samenode-v0521 bring-up (2026-10-10): README, notes A-D, debug ledger R001-R027.
- Pack-up v0.5.21 same-node C40 warm-stack kit (2026-10-12): README, notes, environment, e2g dryrun.
- Pack-up v0521-cap-c44c48 (2026-10-13): README results and key findings; research R3 (capacity levers) and its
  verification.
- Pack-up v0521-decode-transfer-kvcap (2026-10-13): README (runshare v1/v2).
- Phase ledger working_process (2026-10-12..13): X1, k1, Q1 A1-A4, TB1-TB7, N1.
- Pack-ups v0521-prefill-kv-bottleneck, v0521-prefill-complete (notes 1-6), v0521-hicache-sensitivity,
  v0521-prefill-mem-hicache-policy (all 2026-10-14).
- Conclusions note v0521 (2026-10-14): sections 1-6.
- Pack-up v0521-c48-followups (2026-10-15): tw90, cx90, wts64.
- Pack-ups v0521-offloaderv2 and v0521-offloaderv2-highconc (2026-10-15), v0521-offloaderv2-burst-c56c64 (2026-10-19).
- Task note g4tune (2026-10-19): ofg4b recipe as the next phase's base; weekly report 10-19..10-26.
