# Fresh vs warm stack protocol (A1 fresh, flush, A2 scored)

Completed diagnostic/reproduction procedure and selected observed outputs.

What it is: a measurement-protocol finding and the protocol we adopted because of it. In PD-disaggregated AgentX serving of GLM-5.2, the score of a benchmark run depended on the history of the serving stack: the first full AgentX run on a freshly started stack ("A1") scored 19,335-20,371 tok/s/chip, while a second run on the same stack after `POST /flush_cache` on both legs ("A2", caches cold again) scored 21,681-22,114 (+7.6 % to +12.6 % per pair), with the same image, args and node. `/flush_cache` did not reset the effect; a restart did. Without a fixed protocol this state effect is as large as most config levers and silently masquerades as one: the "v0.5.21 beats v0.5.19" headline (22,114 vs 21,032, +5.1 %) was a warm A2 compared against a fresh run; fresh vs fresh, the same v0.5.21 target config scored 19,640 (-6.6 %) and a near-baseline config 21,049 (+0.1 %).

Where it applies: any closed-loop benchmark of a disaggregated (or colocated) server whose decode keeps process state across requests: KV pools, speculative-decoding draft pools, allocator / graph state, host caches. It matters most when the decode step is the binding stage (our C40 same-node runs: decode busy 93-96 %).

Transferability: **[agnostic]** for the protocol and the variance check. The cause of the GLM-5.2 cold penalty is NOT established for our runs; one candidate cause measured on a teammate's stack is **[arch:MTP under PD]** (decode draft layer reading uninitialized prompt KV when the prefill runs without the decode's EAGLE flags, see `prefill-mtp-seed`).

## Source and conditions

Original recorded handoff: `warm-stack-protocol`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| e2i R2 vs R1 (decode debug agent on) | 21921 | e2i R1 20,371 |
| e2j R2 vs R1 (host-variant + graph bs 1..16) | 21681 | e2j R1 19,335 |
| warm mean of 4 (22,114 / 21,921 / 21,696 / 21,681) | 21853 | v0.5.19 fresh reference 21,032 |
| e2g A1 (fresh, v0.5.21 target config) vs v0.5.19 fresh reference | 19640 | 21,032 |
| e2d fresh exception (index_share TRUE + seed guard + debug agent) | 21383 | v0.5.19 21,032 |
| same-node A1->A2 pairs, 10-11..10-21 |  | A1 of the same stack |
| cross-node A1->A2 pairs g4x1 / g4x2 / g3x1, C56 | 25376 | g3x1 A1 25,524 |
| llr35 / llr35r fresh A1-only, C96 | 47897 | mean of 2 |
| teammate: same decode round 1 vs round 2, no prefill MTP (second-hand) | 33793 | round 2 34,862 |
| teammate: first 1800 s vs full 3600 s of one run (second-hand) | 32485 | 34,635 |

## Procedure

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

## Applicability

Use the exact context and applicable correctness/measurement boundary in the retained evidence. Required controls supply comparison context; they carry the selected solution's scope and measurement constraints.
