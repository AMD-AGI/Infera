# Fresh vs warm stack protocol (A1 fresh, flush, A2 scored)

## Purpose

What it is: a measurement-protocol finding and the protocol we adopted because of it. In PD-disaggregated AgentX
serving of GLM-5.2, the score of a benchmark run depended on the history of the serving stack: the first full AgentX
run on a freshly started stack ("A1") scored 19,335-20,371 tok/s/chip, while a second run on the same stack after
`POST /flush_cache` on both legs ("A2", caches cold again) scored 21,681-22,114 (+7.6 % to +12.6 % per pair), with the same
image, args and node. `/flush_cache` did not reset the effect; a restart did. Without a fixed protocol this state effect
is as large as most config levers and silently masquerades as one: the "v0.5.21 beats v0.5.19" headline (22,114 vs
21,032, +5.1 %) was a warm A2 compared against a fresh run; fresh vs fresh, the same v0.5.21 target config scored
19,640 (-6.6 %) and a near-baseline config 21,049 (+0.1 %).

Where it applies: any closed-loop benchmark of a disaggregated (or colocated) server whose decode keeps process state
across requests: KV pools, speculative-decoding draft pools, allocator / graph state, host caches. It matters most when
the decode step is the binding stage (our C40 same-node runs: decode busy 93-96 %).

Transferability: **[agnostic]** for the protocol and the variance check. The cause of the GLM-5.2 cold penalty is NOT
established for our runs; one candidate cause measured on a teammate's stack is **[arch:MTP under PD]** (decode draft
layer reading uninitialized prompt KV when the prefill runs without the decode's EAGLE flags, see
`prefill-mtp-seed`).

Takeaway for a new model:
1. Before the first A/B, measure the run-order effect of the full stack: run the same config twice on one stack
   (fresh A1, flush, A2) and once more on a restarted stack. If A1 and A2 differ by more than your noise band, you
   have a state effect.
2. Fix ONE protocol for the whole campaign and label every number with it: which run since restart (A1 / A2 / A3),
   window length, concurrency, node. Never compare a warm number with a fresh one, or a 1800 s window with a 3600 s one.
3. Prefer removing the cold penalty over hiding it: the leaderboard (InferenceX AgentX) redeploys the server for every
   concurrency point and gives only 10 warm-up requests per lane, i.e. it scores the cold state. On GLM-5.2 the
   teammate's prefill-MTP fix made the first round on a fresh decode equal a warmed one (34,582 vs 34,862, -0.8 %,
   second-hand; different node pairs, the teammate saw about +-1.5 % node-to-node, and the -0.8 % includes the
   prefill cost of the extra MTP layer). After that our campaign ran fresh A1-only rounds with replicates only for the best candidates
   (same-config spread +-0.1 % to +-1 % at C80-C104).

## Tree position

- Parent handoff: `measurement-discipline` (Measurement discipline: is a delta real?), under `methodology` -> `root`.
- Child handoffs: none (leaf).
- Sub-items covered inline (no separate tree nodes): the A1/A2 pair table across the campaign; the "gap A"
  cross-stream stall trace and its untested env levers; causes ruled out; the time-of-day wrong turn; `/flush_cache`
  400 handling; position-on-stack (A3/A4) and client-only reruns; A1-only fast rounds; 1800 s vs 3600 s windows; the
  InferenceX redeploy-per-point rule.
- Cross-links (tree.final.json edges): `related -> prefill-mtp-seed` (that node records the teammate's measured cause
  of a cold/warm drift: decode draft reads uninitialized prompt KV without prefill MTP; its own edge is
  `explains -> warm-stack-protocol`).
- See also (not edges): siblings under `measurement-discipline`, written inside that parent handoff:
  `noise-replicates` (spread and replicate policy), `judge-beyond-score` (qps / ISL / TTFT next to the score),
  `live-config-verification`; and `matched-load-step-time` (under `bottleneck-localization`; the step-time binning
  used here to localize the penalty).

## How to run

Knobs and fixed parameters (exact values as run; `items/command` has the commands):

| Item | Value on GLM-5.2 | Note |
|---|---|---|
| Client | InferenceX AgentX (`aiperf profile --scenario inferencex-agentx-mvp`), InferenceX `918524ff`, aiperf 0.12.0 | closed loop, multi-turn |
| Window / warm-up | `--benchmark-duration 3600 --warmup-requests-per-lane 10` | 444 warm-up requests at C40 |
| Determinism | `--random-seed 42 --use-server-token-count` | dataset `semianalysisai/cc-traces-weka-062126` |
| Score | `request_metrics.throughput.per_gpu.total_tput_tps` | PD: total / (prefill GPUs + decode GPUs) = /8 for 4+4 |
| Flush between runs | `POST /flush_cache` on the decode first, then the prefill | prefill answers 400 while requests are pending: retry every 10 s, up to 60 times |
| Cold-check after flush | first prefill batches of the next run show `#cached-token: 0` | server log `Prefill batch` lines |
| Simulated acceptance | `SGLANG_SIMULATE_ACC_LEN=3.61` (K5) / `2.99` (K3) on the decode | perf only, never a correctness signal |

Procedure (a guide, not a gate; the order below is what worked on GLM-5.2, adapt it to your budget). The checks
here are a minimum bar for a trustworthy comparison; polishing labels or trivia beyond that is wasted effort.

0. Cheap analysis first (no GPU run): an A1/A2/restart triple costs about 4-5 h of machine time on GLM-5.2. Before
   it, read the existing logs and code listed under `## Open directions` (does the decode run speculative decoding
   without the prefill carrying the same flags? do earlier runs already show a fresh-vs-warm step-time gap at matched
   load?). If the stack carries prefill MTP and existing same-config fresh runs agree within your noise band, the
   triple may be unnecessary; if the analysis names a candidate cause, design the triple to discriminate it.
1. Establish the state effect once, before any lever: bring up the stack, run A1 (full window), flush decode then
   prefill (both should return 200, otherwise the next run is not cold), confirm `#cached-token: 0`, run A2 at the
   same concurrency on the same stack. Repeat on a restarted stack (another A1). Useful labels per run: n-th run since
   restart, decode steps served before the window (count of decode log lines on DP0 x the log interval, 40), window
   length, concurrency, node.
2. Read more than the score: decode step time at matched load (median step binned by the busiest DP rank's running
   requests), TPOT, qps, ISL mean, cache hit rates. On GLM-5.2 the fresh penalty was +7-12 % decode step at matched
   load; a pure mix change would move ISL / qps instead.
3. Choose the protocol:
   - If A1 ~= A2 within noise (the case on our three cross-node pairs, -2.5 % .. +2.0 %): run fresh A1-only rounds, one per config; replicate
     only the best candidates (2-3 runs).
   - If A1 << A2 and you cannot remove the cause yet: score A2 (warm) for tuning, compare A2 with A2 only, at the same
     position on the stack (A2 vs A3 is a deviation). Re-measure the final config fresh before quoting it.
   - In both cases: concurrency is a client knob, so extra concurrency points can run as A3 / A4 on the same stack,
     but those numbers carry the stack position in their label.
4. Hunt the cause in parallel (do not tune around it): (a) if the decode runs speculative decoding, check that the
   prefill runs the decode's speculative flags (`prefill-mtp-seed`); (b) record telemetry (clocks, power, temperature,
   CPU placement, JIT/compile lines, I/O) to rule out external causes; (c) py-spy the scheduler and a kineto trace of
   a fresh and a warm decode at matched load to find where the extra time sits.
5. Decision rule: a lever is "kept" only if it beats the reference under the same protocol by more than the measured
   spread; a protocol change (e.g. A1 -> A2) is never reported as a lever gain.

Cost of each protocol on GLM-5.2 (for planning): fresh run (bring-up + A1) about 1 h 50 min; a client-only rerun on a
live stack about 1 h 20 min; one 3600 s AgentX bench about 77-82 min (warm-up 13-18 min + 60 min + about 4 min
processing) in the founding series and 86-101 min in a later one; stack bring-up about 14-17 min; prefill HiCache
450 GB bring-up about 22 min and drain about 13 min; VRAM drain after stopping a HiCache-450 stack 28-35 min in one
series.

## Result

Unit: AgentX total tok/s per GPU ("tok/s/chip"), closed loop, simulated acceptance (no correctness claim). Status of
this node: **method** (protocol adopted 2026-10-11, replaced by fresh A1-only rounds from 2026-10-22 by user directive
to save machine time; the cross-node pairs of 10-21 had already shown no consistent A1/A2 order). Every row is n = 1 unless stated.

### The finding: same-node P4D4, v0.5.21, C40, 3600 s (2026-10-10..12, one node)

| Run (label) | Stack state | Config | tok/s/chip | TPOT mean (ms) | Evidence |
|---|---|---|---|---|---|
| e2g A1 | fresh | target config | 19,640 | 14.3 | experiment |
| **e2g A2** (headline) | warm (2nd run, flushed) | target config | **22,114** (+12.6 % vs A1) | 12.1 | experiment |
| e2i R1 / R2 | fresh / warm | target + decode ROCm debug agent | 20,371 / 21,921 (+7.6 %) | 14.1 / 12.3 | experiment |
| e2j R1 / R2 | fresh / warm | target + host-side variant choice + graph bs 1..16 | 19,335 / 21,681 (+12.1 %) | 14.7 / 12.4 | experiment |
| e2c C40 | warm (after a C44 run on the stack) | target config | 21,696 | 12.2 | experiment |
| e2e, e2f | fresh | target + chunk 65536 / transfer fix | 19,565, 19,864 | 14.7, 15.3 | experiment |
| e2d | fresh (exception, no penalty) | target + index_share TRUE + seed guard + debug agent | 21,383 | 12.4 | experiment |
| e1c | fresh | relaxed (near the v0.5.19 baseline: smaller HiCache, decode mem 0.85) | 21,049 | 13.3 | experiment |
| v0.5.19 reference | fresh | earlier image, index_share TRUE | 21,032 | 13.7 | experiment |

- Warm runs: 22,114 / 21,921 / 21,696 / 21,681, mean 21,853, spread -0.8..+1.2 % (4 samples only).
- Fresh target-config runs: 19,335-20,371. Fresh-vs-fresh, v0.5.21 target config vs the v0.5.19 reference: -6.6 %;
  relaxed config: +0.1 %. Warm mean vs reference +3.9 %; best warm +5.1 % (teammate's config comparison, which also
  notes the protocol and config/image contributions were never separated and the two runs used different nodes).
- Matched-load decode step (ms, binned by the busiest DP rank's running requests 3..8), e2g A2 vs e2c C40 (both
  warm): 33.1/33.9, 34.9/36.0, 37.4/37.9, 42.9/43.0, 44.7/45.1, 46.4/46.2 -> parity; fresh A1 +7-12 %. Decode
  ms/step/DP: e1c 45.6, A1 47.6, A2 40.9 (average running 3.86 / 3.81 / 3.57).
- Decode steps served before each profiling window: 0 for every fresh run, about 73k (e2c C40) and about 76k (e2g A2)
  for the warm ones; the separating covariate was stack history.

### A1 -> A2 pairs across the campaign (same stack, A2 after flush)

| Series (date) | Shape | Conc. | Pairs: A1 -> A2 (delta) | A2 > A1 |
|---|---|---|---|---|
| e2-series (10-10..12) | same-node P4D4, DPA decode, no prefill MTP | 40 | e2g 19,640 -> 22,114 (+12.6 %); e2i 20,371 -> 21,921 (+7.6 %); e2j 19,335 -> 21,681 (+12.1 %) | 3/3 |
| capacity probes (10-13..14) | same, expert-truncated legs (synthetic) | 48 | x8pc 21,591 -> 22,489 (+4.2 %); x8d2 22,511 -> 23,591 (+4.8 %); x128p 24,316 -> 25,297 (+4.0 %); x8p 25,347 -> 25,905 (+2.2 %) | 4/4 |
| prefill mem / OffloaderV2 (10-15..19) | same-node P4D4 | 48 | pf90 21,859 -> 23,127 (+5.8 %); ofs0 22,380 -> 22,825 (+2.0 %); ofg4b 22,506 -> 23,771 (+5.6 %); ofg3b 22,484 -> 23,200 (+3.2 %) | 4/4 |
| OffloaderV2 high conc. (10-16..19) | same-node P4D4 | 56 / 64 | ofg3h2 20,559 -> 21,310 (+3.7 %); ofg2h21 19,650 -> 21,780 (+10.8 %); ofg4h5 18,192 -> 18,535 (+1.9 %); ofg3h14 17,669 -> 18,333 (+3.8 %); ofg2h22 17,605 -> 18,392 (+4.5 %) | 5/5 |
| index_share fix + transfer probes (10-20..21) | same-node P4D4, three nodes | 56 / 52 | idxf1a 20,530 -> 21,814 (+6.3 %); idxf1b 21,243 -> 21,538 (+1.4 %); **idxf1c 21,291 -> 20,516 (-3.6 %)**; g4h1 20,657 -> 21,280 (+3.0 %); g4p1 21,247 -> 21,342 (+0.4 %); g4c1 (C52) 23,048 -> 23,367 (+1.4 %) | 5/6 |
| runshare / prefill_complete / HiCache size (10-13..14) | same-node P4D4 (HiCache ratio 1.5; prefill_complete policy; HiCache 50 GB) | 56 / 48 / 40 | tb56 17,545 -> 17,611 (+0.4 %); tb56n 17,791 -> 18,016 (+1.3 %); pc48b 18,225 -> 20,002 (+9.8 %); **pc48e 19,313 -> 19,158 (-0.8 %)**; hc50 (C40) 17,733 -> 20,112 (+13.4 %) | 4/5 |
| DCP4 decode (10-21) | same-node, decode TP4 EP4 + DCP4, v0.5.22 overlay | 40 | r2 16,670 -> 17,053 (+2.3 %); r4 17,473 -> 18,321 (+4.9 %) | 2/2 |
| **cross-node** baseline (10-21) | `<prefill-node>` -> `<decode-node>`, Mooncake RDMA | 56 | g4x1 24,976 -> 24,362 (-2.5 %); g4x2 24,398 -> 24,896 (+2.0 %); g3x1 25,524 -> 25,376 (-0.6 %) | 1/3 |

Read-out (measured, no mechanism claimed): on same-node stacks A2 exceeded A1 in 27 of 29 pairs (-3.6 % .. +13.4 %);
on the three cross-node pairs the order was mixed (-2.5 % .. +2.0 %). These are all the A1/A2 pairs found in the
pack-up summary tables we checked, not an exhaustive census of the campaign. The A2 > A1 gap is partly a mix effect
too (A2 can see a different ISL / hit mix); only the e2-series gap was localized (to the decode step, above). Every
pair row ran with a prefill that had no speculative algorithm (checked for the e2, cross-node and DCP4 series; the other
same-node series inherit the e2 target config, not re-checked run by run). Pairs are confounded with node: e.g. one G2
C56 OffloaderV2 config scored A1 19,746 / 19,650 on one node and 21,766 on another (cause unknown).

### Later protocol: fresh A1-only rounds (2026-10-22 .. 10-28)

| Comparison | Values | Spread | Evidence |
|---|---|---|---|
| 4+4 kit, C80, 3 runs each of two configs (llr14, llr21 = configs of our 4+4 series built on the reproduced teammate kit) | config means 42,689 (llr14) and 43,399 (llr21), 3 runs each | about +-0.9 % | experiment |
| llr35 vs replicate llr35r (llr35 = best stack at C96 on 10-27) | 47,843 / 47,950, mean 47,897 | +-0.1 % | experiment |
| llr37 x3 (llr37 = the best stack, C104) | 48,713 / 48,103 / 47,795, mean 48,204 | +-1 % | experiment |
| teammate S1-S3 DCP stages (one 1800 s run per stage, no repeats) | - | not measured | second-hand |

These stacks carry prefill MTP (the seed fix) on both legs; each `llr` run is a fresh stack -> one 3600 s AgentX run
-> stop. Same-config fresh runs agreeing within +-1 % is consistent with the cold penalty being gone, but no A1/A2
pair was run on them (inference).

### Related teammate measurements (second-hand)

| What | Value | Note |
|---|---|---|
| decode round after a decode restart (step time actual / fitted model) | round 1: 1.157 (new node), 1.123 (restart); round 2: 1.086; rounds 3-5: 1.020 / 0.995 / 0.992 | 2P1D C176-C192; triton / aiter caches on disk did not help; no JIT lines in the log; the teammate's rule: after a decode restart about 2 rounds (~4 h) before a fair comparison (before the prefill-MTP fix) |
| same decode, round 1 vs round 2, no prefill MTP | 33,793 vs 34,862 (-3.1 %); step @6 running 48.7 vs 37.6 ms | then prefill MTP: fresh round 34,582 (-0.8 % vs warm) |
| 3P1D first round after restart | decode step 3-8 % slower; another series 13-17 % | the teammate cross-references our "7-12 %, survives flush" |
| "remote cluster decode 14-20 % slower" | withdrawn: cold-start artifact; warm step @8 38.7 ms vs 40.7 ms on the reference nodes | compare at matched warmth |
| 1800 s vs 3600 s window, same run | 32,485 vs 34,635 (-6.2 %); 32,616 vs 34,894 (-6.5 %); interactivity p90 45.9 / 46.1 | lanes replay sessions in order; later turns are longer (tokens per request 113,441 vs 129,857) |
| 30-min unscored warm-up window vs a 3600 s reference run of another deployment | 24,958 vs 28,900 (-13.6 %), ISL 105.1k vs 122.6k (-14.3 %), request rate 3.77 vs 3.74 | teammate attributes it almost entirely to shorter inputs; the decode step was also ~20 % slower there (partly restart) |

## Environment

- Hardware: 8 x AMD Instinct MI355X (gfx950) per node. Same-node series: one `<tuning-node>`, prefill GPU0-3, decode
  GPU4-7, KV over XGMI (HIP IPC through Mooncake). Cross-node rows: `<prefill-node>` GPU0-3 -> `<decode-node>`
  GPU0-3 over Mooncake RDMA. Teammate rows: 2P1D / 3P1D on 12-16 GPUs on `<cluster>` and `<cluster-B>`.
- Software (e2-series): `${IMAGE}` (SGLang v0.5.21-based ROCm image + local patches): sglang
  0.5.21.dev20261008+g11b1fb21de, torch 2.9.1 + ROCm 7.2.0 (HIP 7.2.26015), triton 3.7.0, aiter 0.1.23.dev183,
  Mooncake with PR #4340 ported; amdgpu DKMS 6.14.14; Ubuntu 24.04, kernel 6.8. DCP4 rows and the later 4+4 stacks:
  `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches; DCP overlay sglang `93034eba91`).
- Serving config (e2-series): both legs TP4 + DP-attention 4, `kv_cache_dtype fp8_e4m3`, page 64, triton DSA backends,
  `max_running_requests 64`, index_share false; prefill mem 0.85, HiCache 450 GB/rank; decode mem 0.95, EAGLE 5/1/6,
  `SGLANG_SIMULATE_ACC_LEN=3.61`; the prefill had no speculative algorithm (mode N).
- Client: InferenceX `918524ff`, aiperf 0.12.0, scenario `inferencex-agentx-mvp`, dataset
  `semianalysisai/cc-traces-weka-062126`; the teammate checked it is equivalent to the official `agentx-harness` 1.0.9
  preset (scenario constraints, dataset, warm-up, throughput formula). Full placeholder environment in
  `items/env/environment.md`.

## Watch out

- The cold penalty's mechanism is open for our runs. The teammate's prefill-MTP finding is a measured cause of a
  cold/warm drift on their stack; that it is the same effect as our e2-series penalty is an inference (our e2g prefill
  had no speculative algorithm; e2d with index_share TRUE was the only fresh run without the penalty; py-spy showed the
  extra wait in the verify-prep sync, attributed to the draft phase by queue order, not kernel-traced). Our kineto "gap A" (below) is a different observation that was not reconciled with it.
- Do not "fix" a cold penalty by pre-loading traffic, initializing pools to non-zero values, or scoring only warm runs:
  the leaderboard protocol runs cold, and a warm-only number cannot be reproduced there.
- A2 is not always above A1 (same-node idxf1c -3.6 %, pc48e -0.8 %; cross-node g4x1 -2.5 %). A single A1/A2 pair does not measure the effect.
- Run position matters: q1's reference (an early capacity-probe baseline) was an A3 (3rd run on the stack:
  C44 -> C44 -> C48) while the arms compared at A2; an A2 after a partial A1 is a protocol deviation. A3/A4 at another
  concurrency are not fresh A2s.
- Window length: a 1800 s window reads about 6 % lower than 3600 s for the same run (shorter inputs early in each lane);
  unscored warm-up windows are lower for the same reason. Compare equal windows only.
- Simulated acceptance (`SGLANG_SIMULATE_ACC_LEN`) makes every number here a throughput number only; text output is
  garbled by design.
- `/flush_cache` returning 400 in a loop means requests are pending, i.e. a bench is still running. One launch reported
  as rejected had actually run; the relaunch then saw 60 x 400 and exited. Check for a live bench process and output dir
  before relaunching.
- Node-to-node differences can exceed the protocol effect; keep A/B arms on one node or replicate across nodes.
- Small sample: 4 warm runs in the founding series; 2-3 replicates later.

Details in `items/watchout`.

## Open directions

GLM-5.2 numbers here are priors, not rules.
- Not tried / not isolated: the mechanism of our e2-series cold penalty (open); a warm kineto trace to compare with the
  fresh "gap A" (never taken); the decode env levers `GPU_MAX_HW_QUEUES=1|2|16`, `ROC_CPU_WAIT_FOR_SIGNAL=0`,
  `HSA_ENABLE_INTERRUPT=0` and the cross-stream event-wait microbenchmark (prepared, never run); why e2d (index_share
  TRUE) was the only fresh run without the penalty (unexplained); no A1/A2 pair on the prefill-MTP 4+4 stacks (the
  "penalty gone" reading there is an inference from +-1 % replicate spread); the node-dependent 19.7k vs 21.8k gap.
- Could flip on another model / hardware (inference): a decode without speculative decoding, or a prefill that
  already carries the decode's draft flags, may show no state effect; a non-decode-bound stack may hide it; the
  cross-node pairs already showed no consistent order; gap A is tied to ROCm HW-queue mapping on gfx950 and may not
  appear on another runtime.
- If this lever stalls (A1/A2 noise you cannot explain): stop chasing protocol and fix the cause or the measurement
  instead: `prefill-mtp-seed` (seed the draft KV), `noise-replicates` (replicate across nodes), `matched-load-step-time`
  and `bottleneck-localization` (find whether decode is binding at all), `kernel-profiling-graphs` (trace graph mode).
- Cheap analysis before a GPU run on a new model:
  - Code to read (LSP / serena on the engine source): the EAGLE verify preparation and its `seq_lens.max().item()`
    sync in the DSA graph-variant choice; `assign_req_to_token_pool` on the schedule stream and
    `forward_stream.wait_stream(schedule_stream)`; the draft extend path and what initializes draft KV for a
    PD-transferred prompt (see `prefill-mtp-seed`); ROCm CLR `ROC_CPU_WAIT_FOR_SIGNAL` handling.
  - Upstream: no GLM-5.2 issue/PR is recorded for this node; `gh search issues/prs` for e.g. "draft KV uninitialized
    disaggregation", "first run slower" (suggested terms, inference).
  - Logs/metrics: decode step binned by running requests on fresh vs warm runs already on disk, decode steps served
    before each window, GPU power vs step time (lower power at equal load = idle gaps), py-spy share of that sync.
  - Decision: fresh == warm at matched load -> skip the triple, run A1-only; they differ and the decode drafts without
    a prefill seed -> the prefill-MTP A/B is decisive; env levers only if a trace shows cross-stream idle gaps.

## Mechanism (evidenced)

What was measured on the fresh e2-series stacks (our experiment, 2026-10-11):

1. The penalty is a decode-step slowdown of +7-12 % at matched load, with a rise-peak-decay over the hour (worst at
   profiling minutes 10-20); decode was 93-96 % busy, so throughput followed it.
2. py-spy (about 2000 main-thread samples x 4 schedulers, fresh e2i R1 vs warm A2 at minute 15): the second
   device-to-host sync in verify preparation (`seq_lens.max().item()` in the DSA graph-variant choice) took
   22.3-22.7 % of samples fresh vs 11.5-12.1 % warm; total blocked-on-GPU about 88 % in both. That sync waits for the
   GPU work queued after the previous verify (draft extend + draft steps), so that GPU phase was about 4-5 ms longer
   when fresh (inference from the queue order, not kernel-traced).
3. Kineto (fresh e2j R1, minute 12, 8 steps, all 4 DP ranks; DP0 batch 8-9, about 64 ms/step): two idle gaps per step.
   "Gap A", 8.5-10 ms: the schedule stream finishes its token-pool assignment / host-to-device copy, then the forward
   stream stays idle 8.5-10 ms before a kernel the CPU had launched 3.5-4.5 ms before the idle began (after
   `hipStreamWaitEvent`, consistent with `forward_stream.wait_stream(schedule_stream)`); no kernel or copy of the decode
   process runs on any stream during the gap. "Gap B", 2.4-4.3 ms: CPU-late launch around draft extend. Gap A is about
   14 % of the step, the size of the penalty. A warm trace was never taken, so "gap A is the fresh-only part" is not
   shown.
4. Runtime facts read for the hypothesis (first-hand reads of KFD sysfs and the ROCm 7.2.0 CLR source): each decode
   process owns 4 compute hardware queues (24 per GPU, HWS scheduling); the queue set is fixed at startup; CLR
   `ROC_CPU_WAIT_FOR_SIGNAL` defaults to true, which waits on the CPU for a signal from another hardware queue instead of
   a GPU barrier. Inference (not shown): the cross-queue dependency is resolved slowly while the GPU is idle.
5. Ruled out with recorded telemetry: config (A1 is an exact replicate of the 21,696 config), time of day, CPU
   placement / NUMA (rank correlations <= 0.25), clocks / power / thermal (decode sclk about 2384 MHz, about 760 W of
   1400 W, 66 C; no idle downclock), runtime JIT / autotune (all steps replay CUDA graphs; no compile lines in any
   window), the ROCm debug agent (e2i R1 was slow with it), NFS / logging I/O. Decode GPU power anti-correlated with
   step time (r = -0.64; slow windows drew about 30-46 W less): idle gaps, not throttling.

Candidate env levers prepared for the decode and never run in a scored round: `GPU_MAX_HW_QUEUES=1|2|16` (not 32,
which exceeds the 24 hardware queues), `ROC_CPU_WAIT_FOR_SIGNAL=0`, `HSA_ENABLE_INTERRUPT=0`, plus a cross-stream
event-wait microbenchmark. The host-side variant choice and graph bs 1..16 (e2j) removed the CPU block in py-spy but
gave no measurable gain warm (21,681).

## Sub-items

### Wrong turn: "only 16-19 UTC is fast"
A 10-minute-bin residual over nine runs first suggested clean windows only at 16:15-19:17 UTC. A2 then ran fast at
07:31 UTC; counting decode steps served before each window separated fresh (0 prior steps, slow) from warm (73-76k
prior steps, fast). Lesson: tabulate every candidate covariate (stack age, prior work, wall clock, config, node) across
all runs, and get a falsifying run before a correlation drives scheduling. (Also withdrawn for the same reason:
"chunked prefill 65536 costs -9.8 %": the compared runs were both first runs.)

### `/flush_cache` handling
Order: decode then prefill. Prefill returns 400 while requests are pending: retry every 10 s up to 60 times; the
round stops if either never returns 200 (a later harness tolerated a decode 400 but kept the prefill flush mandatory).
After the flush, confirm the first prefill batches log `#cached-token: 0`.

### Client-only reruns and stack position
Concurrency is a client knob: with max-running-requests and the decode graph max batch already covering the new
concurrency, a second scored point can run on the live stack (our DCP plan: C56 on the warm C40 stack because a
restart with HiCache drain + prefill bring-up, about 30 min, would leave time for only one run). Such a point is
labelled with its stack position and is not comparable with fresh A1 runs. If you must combine variables, keep step-
level logging on (`SGLANG_LOG_DECODE_SEQ_LENS=1` in our DCP branch) so step time can be binned against context later.

### A1-only fast rounds
From 2026-10-22 (user directive): one fresh A1 per round, stop the stack right after A1 (our chain scripts always
queued an A2, so the orchestrator stopped the round after the A1 "bench ok" line); diagnostic rounds may stop A1 once
the profiling window is captured. Rationale: machine time; a replicate rarely changes the next decision. Replicate only
the best candidates (llr35r, llr37r, llr37r2).

### Leaderboard protocol (InferenceX AgentX)
The teammate's check: our client (InferenceX `918524ff`) matches the official `agentx-harness` 1.0.9 preset (scenario
constraints, closed-loop lanes, dataset, 3600 s, 10 warm-up per lane, seed, failure threshold, golden acceptance 3.61).
The official runs redeploy the server for every concurrency point, without flush and without reusing a live server,
and the official runner refuses several concurrencies on one deployment. Tuning numbers from a reused stack after a
warm-up can therefore differ (decode first round 3-17 % slower in the teammate's series). Re-measure the final config
under that protocol before quoting it.

### Window length
Lanes replay sessions sequentially and later turns carry longer context, so the first 1800 s of a 3600 s run reads
about 6 % lower in tok/s with unchanged p90 interactivity (teammate: -6.2 %, -6.5 %). A run of a teammate kit at
1800 s (26,462) that looked below a 3600 s reference (27,453; another cluster and a prefill without MTP) had a 3.5 % higher request rate; the teammate's
window-scaled estimate was about 28,200 (inference).

## Sources

- Pack-up v0521-1p1d-agentx-c44 (2026-10-12): README "The one thing to know", notes §1-§4, REPRODUCE §4-§5,
  results/analysis/runs_summary.csv, environment.md, debug ledger R044-R057.
- Teammate config comparison v0.5.19 (09-23) vs v0.5.21 (10-12), §0, §11-§13.
- Pack-up v0521-cap-c44c48 (2026-10-13): HANDOFF §6, research R3 §6.
- Pack-ups v0521-prefill-kv-bottleneck (2026-10-14) README + notes "Caveats"; v0521-hicache-sensitivity research
  notes; v0521-runshare-highconc notes §4; v0521-c48-followups notes §1; v0521-prefill-mem-hicache-policy gotchas §7.
- Pack-ups v0521-offloaderv2 (2026-10-15) results.csv; v0521-offloaderv2-burst-c56c64 (2026-10-19) README.
- Pack-up v0521-baseline-xnode-g3g4 (2026-10-22) README + results/summary.tsv + notes; handoff tune.p4p4 (10-22) §6.
- Pack-up dcp4-pd (2026-10-22): REPRODUCE (a.4, a.5), environment "Benchmark client", notes §14, spec/design r5_plan.
- Pack-up of the teammate's DCP stages S1-S3 (2026-10-22) notes §2.
- Pack-ups v0521-c48-followups (2026-10-15) session summary table (capacity probes, tb56, pc48, hc50 pairs);
  v0.5.21 conclusions summary (2026-10-15) §1-§3.
- Optimization ledger of the 4+4 campaign (2026-10-28): header, rows 35r / 37r / 37r2.
- Teammate results: 2P1D remote-cluster series (§2.2, §2.12, §2.13), 1P1D decode-balance series ("window length"),
  3P1D series (§4.9, §5).
- Session memory note "A1-only fast rounds" (2026-10-22).
