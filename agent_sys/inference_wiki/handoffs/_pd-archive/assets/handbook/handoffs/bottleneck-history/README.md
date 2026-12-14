# How the binding stage moved during the campaign

## Purpose

**What this is.** A case history. It records which PD stage limited AgentX throughput at each phase of the GLM-5.2
campaign (20.7k -> 48.2k tok/s/chip). For each phase it gives the evidence that identified the stage and the change
that moved the limit somewhere else. It is the worked example for the method in the parent handoff
`bottleneck-localization` (queue states, Little's law, busy fractions). It is not a lever.

**Bottleneck / architecture it applies to.** Any prefill/decode-disaggregated deployment serving a closed-loop,
multi-turn, long-context agentic workload. In such a workload every turn re-sends the whole context and the prefix
cache does most of the prefill work. Transferability: **[agnostic]** for the pattern: the limit moves, it moves
upstream when decode gets faster, and you re-diagnose after every structural win. **[specific]** for the stage
order and every number below (GLM-5.2-MXFP4, MI355X, SGLang v0.5.19/0.5.21/0.5.22-based images, Mooncake, MTP with
simulated acceptance).

**Takeaway for a new model.** Do not carry over "the bottleneck" from one shape or concurrency to the next. On
GLM-5.2 the limiting stage was read at seven successive points (P1-P7), and it changed between consecutive points:

1. decode step (same-node C40);
2. KV send residence as the largest and fastest-growing TTFT phase (C44; a TTFT reading, its effect on the score
   was not separately established);
3. prefill device KV / prefix-cache capacity (C48);
4. KV transfer stage dominating TTFT (same-node C56-C64);
5. TP4/DP-attention prefill queue (cross-node C56);
6. decode compute plus decode KV (4+4 PP4 stack, C96);
7. the prefill queue again (C104).

Two transitions are worth expecting on any model:
- **Moving to cross-node RDMA** turned a transfer-bound system into a prefill-queue-bound one (the prefill config also
  changed between P4 and P5, so this is not a clean A/B).
- **Making the decode faster** moved the queue upstream into prefill.

Where it was tested (the P3 one-leg probe, the P7 prefill knobs), the leg that was queued or capacity-bound was
the one that responded to its own knobs; this was not tested at every phase. Earlier readings were
twice withdrawn once busy fractions or matched-load measurements were added. Measure at the operating concurrency,
after every structural change.

## Tree position

- Parent handoff: `bottleneck-localization` (Locate the binding PD stage (queue states, Little's law)).
- Ancestors: `methodology` -> `root`.
- Child handoffs: none (leaf).
- Sub-items covered inline: none are defined as separate tree nodes. The phases below are this node's own
  subsections (`## Sub-items`, P0-P7).
- Cross-links (edges): `case-of -> tuning-flow`.
- Related nodes referenced in the text, one per phase:
  - P1: `matched-load-step-time`, `decode-step-anatomy`, `decode-dp-balance`;
  - P2: `context-resend-decode-radix`, `same-node-hip-ipc`;
  - P3: `prefill-kv-capacity`;
  - P4: `kv-transfer`, `transfer-metric-semantics`, `offloaderv2`;
  - P5: `shape-same-vs-cross-node`, `prefill-pp4-tp1`;
  - P6: `shape-4plus4-pp4-dpa4`, `kf-decode-overlay`, `decode-kv-capacity`, `decode-mem-fraction`,
    `concurrency-sweep`, `saturation-signatures`;
  - P7: `hicache-evict-headroom`, `hicache-size`, `pp-lockstep-bubbles`;
  - P0: `prefill-chunk-size`, `prefill-scheduling`.
  - Tools: `analysis-toolkit`, `request-tracing`.

## How to run

This is a method replay, not a knob. Apply it at every phase of a new-model campaign. The commands are in
`items/command` (log greps, `bneck`-style per-rank stats, Little's-law residence from /metrics, stage histograms).

**Signals to read, per leg, at the operating concurrency (steady window, warm-up excluded):**

| signal | where (SGLang names) | what it says |
|---|---|---|
| decode busy fraction / GPU use | decode log step times vs wall; `rocm-smi` 1-s probe | ~0.93-1.0 = decode is the service bottleneck |
| decode step ms vs busiest-rank running | `Decode batch` lines (one per 40 steps per DP rank) | matched-load step cost; separates slower steps from more load |
| decode `#prealloc-req` frac>0, `token usage` | `Decode batch` lines | decode KV capacity binds when prealloc-wait is high and usage is ~0.9+ |
| decode `#transfer-req` | `Decode batch` lines | requests whose KV is still arriving |
| prefill `#queue-req`, `#pending-token`, share of bins with a queue | `Prefill batch` lines (PP0 for a PP prefill) | prefill service binds when its queue is non-empty most of the time |
| prefill `#bootstrap-req` | `Prefill batch` lines | prefill waiting for the decode to allocate (decode backpressure) |
| prefill `#inflight-req` and residence | `Prefill batch` lines; `num_prefill_inflight_queue_reqs` gauge | KV send in flight (last chunk sent -> transfer Success) |
| stage latency histograms | /metrics `per_stage_req_latency_seconds{stage=prefill_transfer_kv_cache}`, `queue_time_seconds`, `kv_transfer_total_mb`, decode `kv_transfer_alloc` | per-request stage time; transfer bytes per request |
| Little's-law residence | mean(sum over DP ranks of a gauge) / lambda, lambda = profiled ok requests / duration | splits TTFT into queue / forward / KV send; validate: #running/lambda == e2e - TTFT within ~0.2 s |

**Procedure (suggested order; adapt it, the point is the diagnosis, not the checklist).**

0. Before a costly run, do the cheap analysis in `## Open directions` (read the scheduler / transfer code path for
   the suspected stage, search upstream issues/PRs, read the logs and /metrics you already have). Run the GPU
   experiment only when it can tell named hypotheses apart (for example "decode step-bound" vs "prefill queue-bound").
1. Run the real workload at the operating concurrency. Use the full scored duration (3600 s here); take the steady
   window (here: skip 10 min, drop the last 3 min).
2. For each leg compute the signals above. The leg whose queue is non-empty most of the time, or whose GPU is busy
   about 95-100 % while the other has slack, is the candidate.
3. Confirm with a **one-leg capacity or speed probe** before you optimize. Enlarge or speed up one leg only, and add
   a control that changes the same code path without the capacity. Example: P3, expert reduction with a KV-capped
   control.
4. Apply the lever for that leg. **Re-run step 2 after every structural win.** In a closed loop the queue usually
   moves to the adjacent stage (P6: llr3 -> llr7).
5. Re-run step 2 at each new concurrency. The binding stage changed between C40, C44 and C48 on the same stack.

**Decision guidance.** Most GPU time pays off on the knobs of the leg that is queued at the operating point. If a
lever for a non-binding leg (for example TTFT or transfer while decode is saturated) shows no score change, record it
as "non-binding at this point" rather than "rejected forever", and re-test it after the limit moves. If about three
consecutive kept-or-neutral one-knob changes each gain less than ~2x the noise band (< ~2 % here), and every ~5 scored
runs regardless, step back: re-diagnose the binding stage and
consider a structural option from `## Open directions`, and keep some budget for exploratory runs. The GLM-5.2 stage
order is a prior, not a rule; the signal table and steps are a minimum aid, and polishing their trivia is wasted time.

## Result

Score = AgentX total tok/s per GPU (InferenceX AgentX, 3600 s). All GLM-5.2 runs use MTP with **simulated acceptance**
(`SGLANG_SIMULATE_ACC_LEN` 3.61 for EAGLE 5/1/6, 2.99 for 3/1/4). This is not a correctness claim.

| phase | date | shape / point | binding stage (as measured) | key evidence | what moved it | evidence class |
|---|---|---|---|---|---|---|
| P0 | 2026-09-23 | teammate P8D8, C80, v0.5.19 | prefill service / queue (heavy-tail misses at 4K chunk per rank) | P waiting mean 14.97, P queue mean 5.576 s vs D allocation 0.034 s | (teammate campaign; chunk / scheduling studies) | second-hand experiment |
| P1 | 2026-10-11 | same-node 1P1D P4D4 (TP4/DP4 DPA both legs), C40 | decode step cost | decode busy 0.93-0.96 per DP; step ~23-26 ms + ~3.0-3.5 ms per request on the busiest rank | - (earlier "prefill/transfer is the critical path" reading withdrawn) | experiment |
| P2 | 2026-10-12 | same, C40 -> C44 | KV send (inflight) residence grows the most | KV send 2.95 -> 5.25 s; decode transfer-queue residence 4.54 -> 8.19 s | - | experiment |
| P3 | 2026-10-13 | same, C48 | prefill device KV (prefix-cache capacity) | score orders with prefill KV: 22,306 -> 25,905 (+16.1 %) when the prefill pool grew +50.8 % | HiCache / prefill memory work | experiment (non-faithful arms) |
| P4 | 2026-10-19 | same-node P4D4 (pf90 / OffloaderV2 G2 configs), C48-C64 | KV transfer stage dominates TTFT | inflight 5.7 s (pf90, C48) -> 14.9 s (G2, C56) -> 23.0 s (G2, C64); 7.3-8.1 GB per request | move to cross-node RDMA | experiment |
| P5 | 2026-10-21/23 | cross-node 1P1D P4D4, C56 | TP4/DPA prefill queue | prefill queue_time p90 18.66 s (g3x1), transfer stage avg 1.18 s | PP4xTP1 prefill: queue p90 0.14 s | experiment (confounded) |
| P6 | 2026-10-24/26 | cross-node 4+4 PP4 prefill + DPA4 decode, C80 -> C96 | decode compute + decode KV | C96: decode GPU 100 %, KV mean 0.90, prealloc-wait 0.59; prefill GPU 61-81 % | decode kernels, MTP K3, decode mem | experiment |
| P7 | 2026-10-27/28 | best stack (llr37) + the teammate's PP chunk-wait patch v3 (48,360, teammate node pair), C104 | prefill queue again | prefill queue non-empty in 82 % of bins; prefill knobs moved the score +2.6..+4.6 % | eviction headroom, larger host tier (teammate) | second-hand experiment |

Details and per-run tables are in `## Sub-items`; a machine-readable phase list is in `items/result/summary.json` and
`items/result/phases.csv`.
Noise band on the 4+4 stack: same-config replicates spread about 1-2 % (C104 x3: 48,713 / 48,103 / 47,795;
mean 48,204). Most rows in this history are single runs.

## Environment

Placeholder form; details in `items/env/environment.md`.

- Hardware: 8 x AMD Instinct MI355X per node.
  - Same-node phases: one node, prefill GPU0-3 and decode GPU4-7, KV over HIP IPC / XGMI.
  - Cross-node phases: <prefill-node> -> <decode-node>, KV over Mooncake RDMA, one rail per GPU.
- Model: GLM-5.2-MXFP4 at `${MODEL_DIR}`, KV fp8_e4m3, page 64, DSA sparse attention with indexer, MoE 256 experts,
  EAGLE MTP.
- Images: `${IMAGE}`, SGLang-based ROCm images with local patches:
  - P0: sglang 0.5.19.dev20260916+ge7f7447333;
  - P1-P5: sglang 0.5.21.dev20261008+g11b1fb21de with a port of Mooncake PR #4340;
  - P6-P7: sglang 0.5.22.dev20261018+g8dee3f6bdb.
- Bench: InferenceX AgentX, closed loop, 3600 s scored. Scores are per GPU over all 8 GPUs of the PD pair.

## Watch out

- **Two readings were withdrawn in this history.**
  - At C40 a TTFT decomposition said "prefill/transfer is the critical path". Busy fractions and matched-load step
    regression showed decode was saturated (P1).
  - "More running requests -> slower steps" had the causality reversed: slower steps -> longer residence -> more
    running.
  - Do not name a bottleneck from TTFT shares or throughput alone.
- **Improving a non-binding stage does not raise a closed-loop score.** At C40, decode generation per DP was
  roughly constant (~328-344 tok/s), so TTFT gains only made requests wait longer in decode (P1).
- **The limit moves upstream when decode gets faster** (P6). A prefill-side idea rejected while decode was saturated
  may pay later; re-test it.
- **Confounds.**
  - P3 arms change the model (fewer experts) on the reduced leg; one run per arm on four different nodes.
  - P5 changed SPF, write_back and OffloaderV2 together with PP4, and the decode leg differs (DCP4 vs DPA4).
  - P4 same-node vs P5 cross-node also differ in prefill config.
- **Mix drift.** AgentX is closed loop: later turns are longer (ISL ~100k in the first 30 min vs 147k-169k in the
  last 20 min at C96). Fewer requests fit the decode KV pool late in the run. Judge with qps, stage histograms and ISL,
  not the score alone.
- **Simulated acceptance != correctness.** Every number here is a perf number under `SGLANG_SIMULATE_ACC_LEN`.
- **Second-hand phases.** P0 and P7 are a teammate's measurements; P7 ran on a copy of our best stack on other nodes.
- **Mechanisms are mostly not established.**
  - Code-read only: the P2 resend arithmetic (whole context per turn) and the P0 chunk-continuation priority path.
  - Measured but unexplained: the P6 queue shift and the P7 queue share.
  - Open: whether the P2 inflight residence is wire time or wait-for-decode-ack.

## Open directions

- **Not isolated on GLM-5.2.** P2/P4 inflight residence: wire time vs waiting for the decode acknowledgement. The P6
  upstream shift and the P7 queue share were measured, not explained. The binding stage at C72-C80 on the PP4 + DCP4
  stack (P5) was not measured. P3 (non-faithful arms, single runs) and P5 (SPF / write_back / OffloaderV2 / decode
  leg changed with PP4) are confounded. The x128p empty-content errors were not investigated. Most rows are single runs.
- **Where the GLM-5.2 order could flip (inference).** A model with less KV per token, or a decode with prefix reuse
  (`context-resend-decode-radix`), shrinks the ~7.3-8.1 GB per request that made transfer dominate (P2/P4). A faster
  transport than same-node HIP IPC removes P4 as a stage. A lighter-tailed miss distribution weakens the P0 prefill
  queue. Different decode/prefill speed ratios on other hardware move the queue the other way from P6.
- **Structural options if a leg's knobs stall:** P:D ratio / instance count or DEP decode (`shape-pd-ratio-instances`,
  untested on our stack); decode layout DPA vs DCP (`decode-dpa-vs-dcp`); prefill parallelism (`prefill-pp4-tp1`, one
  instance tops out ~3 req/s); async CPU KV tier (`async-cpu-tier`, open); decode prefix reuse
  (`context-resend-decode-radix`); eviction headroom / write-fence removal (`hicache-evict-headroom`, E2 unmeasured).
- **Cheap analysis before a GPU run on a new model.**
  - Code to read (LSP/serena on the engine source): the prefill inflight path `send_kv_chunk(last_chunk)` -> poll
    Success -> `release_kv_cache` (verified at 11b1fb21de); the scheduler path that adds `chunked_req` before the waiting
    queue (P0); `evict_for_alloc` for HiCache write fences (P7). Check that each gauge you rely on is actually set
    (one pending-prealloc gauge was declared but never set).
  - Upstream: search issues/PRs for decode radix with speculative decoding in PD, and Mooncake transport changes
    (GLM-5.2 example: Mooncake PR #4340, interior registration on same-node).
  - Logs/metrics: per-leg busy fraction, queue share of bins, `#prealloc-req`, `#bootstrap-req`, stage histograms and
    a validated Little's-law split from a run you already have.
  - Decisive vs unnecessary (inference): if one leg is busy ~95-100 % with a non-empty queue and the other has slack,
    a probe on the slack leg is unnecessary; if both legs show slack, look at transfer/admission before any compute
    lever; run a one-leg probe plus control only when two legs remain plausible.

## Sub-items

### P0 — teammate P8D8 C80 (second-hand): prefill queue shaped by heavy-tail misses
- Shape: one P8 + one D8 instance (TP8 / attention-DP8 / EP1 both), SGLang 0.5.19, chunked prefill 32,768 on the
  command line. The prefill server log records it **adjusted from 32768 to 4096**. FCFS policy, prefill HiCache
  write_through, decode radix off, simulated acceptance 3.61.
- Measured at C80:
  - P waiting mean **14.97** requests, P queue mean **5.576 s**; D allocation only **0.034 s**.
  - Misses >= 32K tokens: **3.44 %** of requests (332) but **41.58 %** of miss tokens. They averaged **18.80**
    chunks and a **19.13 s** forward envelope. Requests with < 1K miss still had a **1.848 s** forward.
  - **54.82 %** of requests queued <= 10 ms, but **18.06 %** queued > 10 s.
  - P GPU busy 98.77-98.93 %, memory activity 7.43-8.32 %. Not an MFU reading.
  - P KV was not the limit by the teammate's reading: non-evictable KV averaged 7.44 % of capacity, and ~2.995 M
    reclaimable tokens remained on a rank while it had a queue.
- Mechanism (code path named by the teammate, not measured as a cost): the scheduler re-runs the unfinished chunked
  request before it takes from the waiting queue, so one long-miss request uses the rank's chunk budget for many
  rounds.
- Lesson: the prefill queue follows the **second moment** of service time (a few huge misses), not mean tokens.
  Measure the miss distribution and per-chunk service.

### P1 — same-node C40: decode step is the bound (2026-10-11)
- Shape: same-node 1P1D P4D4 (TP4/DP4 DPA both legs), v0.5.21, decode mem 0.95, EAGLE 5/1/6, sim 3.61.
- Adversarially reviewed analysis (3 analysts + 2 adversarial reviewers):
  - decode busy **0.93-0.96** per DP rank; no global gap > 4 s;
  - step ~**23-26 ms + ~3.0-3.5 ms per request** on the busiest rank. Busiest/mean running 1.46-1.60; DP lockstep
    pads every step to the busiest rank's batch.
  - Score ~99.3 % input tokens.
  - Admission never bound: prealloc>0 0 %, queue>0 <= 0.1 %, retracted 0.
- Matched-load regression: median step vs busiest-DP running 3/4/5/6/7/8 = 33.9/36.0/37.9/43.0/45.1/46.2 ms on the
  reference window (e2c40). The e2e/e2f windows were ~4-5 ms (~10 %) slower at equal load; a later kNN comparison
  found 5 of 7 windows 1.08-1.14x slower, including runs without the e2e/e2f config changes, so the slowdown was not
  attributed to config (cause not established; node / time-of-day drift was the leading candidate). "Slower steps ->
  longer residence -> more running -> lower score", not the reverse.
- Decode generation per DP was roughly constant (~328-344 tok/s), so TTFT gains could not raise the score.
- Superseded: an earlier reading of the same C40 load profile said "server-side, prefill/transfer is the critical
  path; decode lightly loaded". The busy fraction refuted it.

### P2 — same-node C40 -> C44: KV send is the largest and fastest-growing TTFT phase (2026-10-12)
- Little's-law split from 5-s /metrics gauges (residence = mean sum-over-DP gauge / lambda):

  | phase | C40 warm (e2g A2) | C44 warm (X1) |
  |---|---|---|
  | prefill queue | 0.97 s | 2.26 s |
  | bootstrap | 0.02 s | 0.02 s |
  | forward / chunking | 2.06 s | 3.05 s |
  | **KV send (inflight)** | **2.95 s** | **5.25 s** |
  | decode transfer-queue residence | 4.54 s | 8.19 s |

  (e2g A2 = the warm C40 control replicate; X1 = the C44 warm run with a live /metrics sampler.)
- Validation of the method: #running/lambda matched e2e - TTFT within 0.2 s in every window. TTFT - #transfer/lambda
  stayed at ~0.7-1.0 s.
- Closed loop: lambda * e2e = 21-26 requests in the system at C40/C44 (lanes idle between turns). +4 lanes added only
  +3 % lambda (1.171 -> 1.207) and nearly doubled the transfer-queue residence.
- Volume (ledger arithmetic): each turn re-ships the **whole context**, ~143k tok x 55 KB ~ 7.9 GB per request,
  because the decode has no prefix cache. The SGLang decode radix cache refused EAGLE in this version.
  See `context-resend-decode-radix`.
- Open: whether inflight residence is wire time or waiting for the decode acknowledgement.
- Status of this reading: it is a TTFT decomposition. P1 had shown that at C40 the score was bound by decode step
  cost, so whether the KV send bound the C44 score was not established by this measurement.

### P3 — same-node C48: prefill device KV binds (2026-10-13)
- Probe: free MoE weight memory on **one leg** with synthetic expert reduction, grow that leg's KV pool, and keep a
  control that reduces experts but caps KV back. Recipe q1 (HiCache 450 GB/rank write_through, prefill mem 0.88,
  decode mem 0.95, decode max_running 96). Score = A2 warm run, C48.

  | run | change | prefill KV/rank | decode KV/rank | score | vs q1 | TTFT mean s | prefill GPU hit |
  |---|---|---|---|---|---|---|---|
  | q1 | reference, 256 experts both legs | 2,433,088 | 2,762,176 | 22,306 (A3) | - | 11.97 | 0.839 |
  | x8pc | prefill 8 experts, KV capped (control) | 2,433,088 | 2,762,176 | 22,489 | +0.8 % | 12.28 | 0.847 |
  | x8d2 | decode 8 experts | 2,433,088 | 3,670,016 | 23,591 | +5.8 % | 10.43 | 0.857 |
  | x128p | prefill 128 experts | 3,318,400 | 2,762,176 | 25,297 | +13.4 % | 6.23 | 0.944 |
  | x8p | prefill 8 experts | 3,670,016 | 2,762,176 | 25,905 | +16.1 % | 5.45 | 0.950 |

- Reading (inferred, suspended): the score orders with prefill device KV (radix reuse); decode KV is secondary.
- Caveats: one run per arm; four different nodes; the reduced leg is a non-faithful model. No faithful 256-expert
  config exceeded 23k. x128p had 180 `InvalidInferenceResultError` (empty content) in each of its two runs (others
  0-5); cause not investigated. q1's reference score is its A3 run (the others are A2).
- Knobs used by the probe: `--max-total-tokens 3670016` on the reduced leg, `--max-total-tokens 2433088` for the
  x8pc control, `--ep-size 4` on the expert-8 leg, `--disable-shared-experts-fusion` on the reduced leg.

### P4 — same-node C48-C64: the transfer stage dominates TTFT (2026-10-19)
- TTFT split queue / run / inflight (Little's law on prefill gauges; sums match TTFT within ~2 s). G2/G3/G4 are
  OffloaderV2 prefill configurations of that round; pf90 = prefill mem 0.90; x8p = the P3 arm.

  | run | conc | queue s | run s | inflight s |
  |---|---|---|---|---|
  | x8p | 48 | 1.1 | 1.7 | 2.9 |
  | pf90 | 48 | 2.5 | 3.0 | 5.7 |
  | G2 | 56 | 4.4 | 4.2 | 14.9 |
  | G2 | 64 | 11.1 | 4.8 | 23.0 |

- The inflight semantics were verified at the image commit 11b1fb21de: `send_kv_chunk(last_chunk)` -> poll
  Success -> `release_kv_cache`.
- Histogram `prefill_transfer_kv_cache` avg:
  - C48: pf90 4.9 s, x8p 2.6 s, G3 5.1 s;
  - C56: G2 11.6 s, G3 9.9 s;
  - C64: G2 18.6 s, G3 15.1 s, G4 15.8 s.
- `kv_transfer_total_mb` avg 7.3-8.1 GB per request (p50 ~5 GB) at every concurrency.
- Decode `kv_transfer_alloc` avg 0.3 s (C48) -> 1.0-1.4 s (C56) -> 2.6-4.9 s (C64).
- Prefill `queue_time` avg 4.8 s -> 8-16 s -> 15-32 s over the same concurrencies.
- Inflight requests pin prefill KV: kv_used / (n_run + n_inflight) = 120-130k tokens per request (~ISL).
- The campaign then moved to cross-node RDMA (P5). See `same-node-hip-ipc` and `shape-same-vs-cross-node`.

### P5 — cross-node C56: the TP4/DP-attention prefill queue binds; PP4 removes it (2026-10-21..23)
- Same metric definitions as P4: `prefill|queue_time_seconds` and
  `prefill|per_stage_req_latency_seconds|prefill_transfer_kv_cache`, A1 runs.

  | run | prefill | decode | conc | score | prefill queue p90 / avg s | transfer stage avg s |
  |---|---|---|---|---|---|---|
  | g3x1 A1 | TP4/DP4 DPA + OffloaderV2 (v0.5.21) | TP4/DP4 DPA | 56 | 25,524 | 18.66 / 7.33 | 1.18 |
  | g3x1 A4 | same | same | 64 | 22,860 | 39.50 / 14.35 | 1.49 |
  | dpax1 | TP4/DPA (v0.5.22 overlay) | TP4/DPA4 | 56 | 26,321 | 15.85 / 6.92 | 0.95 |
  | dcpx11 | TP4/DPA | DCP4 | 56 | 25,197 | 13.74 / 5.64 | 1.06 |
  | ppdc1 | **PP4xTP1** + SPF + write_back + no OffloaderV2 | DCP4 | 56 | 27,426 | **0.14** / 1.66 | 0.91 |
  | ppdc2 | same | DCP4 | 64 | 29,817 | 0.26 / 1.96 | 1.16 |
  | ppdc2 | same | DCP4 | 72 | 31,128 | 0.64 / 2.57 | 1.70 |
  | ppdc4 | same | DCP4 | 80 | 31,076 | 1.13 / 3.00 | 2.04 |

  (g3x1 = our v0.5.21 cross-node best; dpax1 / dcpx11 = DPA4 / DCP4 decode on the newer overlay; ppdc = PP4 prefill
  + DCP4 decode.)
- Cross-node, the transfer stage averaged ~1 s at C56. On same-node it was 9.9-11.6 s at C56 (P4). The prefill
  configs also differ, so this is not a clean A/B. The prefill queue then dominated, and the score **fell** with
  concurrency on the DPA prefill (C56 25,524 > C60 23,905 > C64 22,860).
- The user directed to use PP on the prefill (load imbalance) rather than tune the router. With PP4 the prefill
  stopped being the limit up to C64. Past C72 the score plateaued while TTFT p90, TPOT and ISL drift moved. Which of
  these binds at C72-C80 was not measured.
- Confounded: SPF, write_back and no OffloaderV2 changed together with PP4.

### P6 — 4+4 PP4 + DPA4 decode: faster decode moved the queue upstream; at C96 decode binds (2026-10-24..26)
- llr3 = the teammate's 4+4 kit reproduced + index_share. llr5 adds fused decode kernels from a kernel team, llr6 adds
  decode custom all-reduce, and llr7 adds decode `SGLANG_OPT_USE_TOPK_V2=false`. All at C80, steady window 42-45 min; step = per-rank p50 range, running = mean over the 4 ranks:

  | run | score | decode step p50 ms | running/rank mean | prefill #queue-req mean (frac>0) | prefill pending-token mean | decode transfer-req/rank | decode prealloc frac>0 |
  |---|---|---|---|---|---|---|---|
  | llr3 | 37,743 | 69.9-70.4 | 13.1 | 1.17 (0.39) | 148k | 2.6-3.1 | 0.14-0.21 |
  | llr5 | 40,777 | 54.9-55.6 | 11.2 | 2.16 (0.56) | 289k | 3.8-4.2 | 0.14-0.16 |
  | llr6 | 40,937 | 52.6-53.0 | 10.7 | 2.49 (0.57) | 339k | 3.7-4.5 | 0.25-0.28 |
  | llr7 | 41,679 | 50.3-50.6 | 10.5 | 2.87 (0.61) | 367k | 4.4-4.7 | 0.22-0.24 |

  llr3 -> llr7: score +10.4 %, qps +6.6 %, TPOT 19.8 -> 15.4 ms, mean ISL +3.6 %. Mechanism of the shift not
  established (observation).
- Concurrency on the next stack (llr21 config = llr7 + mem 0.93 + stream-interval 30 + clip 8 + PP async depth 1 +
  PP comm overlap):

  | | C80 (llr21r) | C88 (llr23) | C96 (llr24) |
  |---|---|---|---|
  | score | 43,716 (mean of 3 = 43,399) | 44,233 | 44,432 |
  | req/s | 2.875 | 2.931 | 2.941 |
  | TTFT p50 / p90 s | 2.99 / 6.62 | 4.09 / 11.96 | 5.51 / 16.27 |
  | decode KV usage mean | 0.75 | 0.85 | 0.90 |
  | decode prealloc-wait frac | 0.11 | 0.35 | 0.59 |
  | decode step p50 ms | 52.5 | 53.3 | 55.3 |
  | prefill PP0 batch/s | 2.25 | 2.07 | 1.96 |
  | prefill bootstrap-req | 0.8 | 3.1 | 7.2 |

- C96 probe (1-s, 3 min):
  - decode GPUs 100 % use (min 98), VRAM 286-288 of 288 GiB, 843-881 W, one decode CPU core at 100 % (the DP
    controller busy-poll);
  - prefill GPUs 61-81 %, VRAM 240-256 GiB.
  - C80 -> C96 (+20 % lanes) gave +2.3 % req/s. The extra requests waited for decode KV.
- Within the C96 run, decode running peaked ~66 at 20-40 min and then fell to ~36 while KV usage stayed 0.92-0.94.
  Later turns are longer (ISL mean ~100k early vs 147k-169k in the last 20 min).
- What followed (other handoffs): MTP K3, FP8 draft, GEMM retune and decode mem 0.95 brought the C96 mean to 47,897;
  C104 gave 48,713 / 48,103 / 47,795. Prealloc-wait as a saturation gauge: C96 0.35, C104 0.58, C108 0.73,
  C112 0.90 on the K3 stack.

### P7 — C104 on the best stack: the prefill queue binds again (2026-10-27/28, second-hand)
- A teammate re-ran our llr37 stack (prefill one PP4xTP1 instance, chunk 8192, HiCache write_back 250 GB per PP rank;
  decode TP4/DPA4; MTP 3/1/4, sim 2.99) with their PP chunk-wait patch v3, on two other nodes (<node-C> -> <node-D>).
  Their analyzer reports "bins with a queue" for prefill rank 0. C104, 3600 s:

  | run | change vs v3 base | score | prefill waiting mean | bins with a queue | full-chunk median ms | uncached tok/s | decode running total median |
  |---|---|---|---|---|---|---|---|
  | base (v3) | - | 48,360 | 6.27 | 82 % | 380 | 15,076 | 47 |
  | E1 | eviction headroom 512K tokens | 49,807 (+3.0 %) | 4.92 | 78 % | 328 | 15,624 | 50 |
  | E1 r2 | replicate | 49,631 (+2.6 %) | 4.94 | 78 % | 321 | 15,522 | 50 |
  | HC300 + E1 | host tier 300 GB/rank | 49,583 (+2.5 %) | 4.90 | 75 % | 331 | 15,107 | 51 |
  | HC500 | host tier 500 GB/rank | 49,909 (+3.2 %) | 4.04 | 65 % | 382 | 14,741 | 48 |
  | HC500 + E1 | both | 50,574 (+4.6 %) | 3.16 | 63 % | 324 | 14,991 | 52 |

- Reading: at C104 the prefill was queued most of the time, so prefill-side knobs moved the score. As the prefill got
  faster, decode running rose 47 -> 52 and TPOT 15.1 -> 15.7 ms, and the two gains stacked only partially. This is
  the teammate's reading: "decode starts to tighten".
- Caveats:
  - single runs except E1 (2 runs, mean +2.8 %);
  - HC500 exceeds the benchmark's host-DRAM budget (the teammate's own audit), so it is reference only;
  - E1 correctness gate: 4 garbled of 200 on a 300k-token capped pool, the same as its control without E1.

## Sources

- pack-up 1p1d-v0521-agentx-c44 (2026-10-12), analysis/working_process §R031, §R040-R042
- pack-up v0521-cap-c44c48 (2026-10-13), research R2 §4-§5, working_process §N1
- pack-up v0521-prefill-kv-bottleneck (2026-10-14), README §Headline, results/results.csv
- campaign debug ledger, entries 2026-10-19 06:3xZ and 07:0xZ; task notes of 2026-10-19 (inflight work item)
- pack-up ppdc-pp4-dcp4 (2026-10-23), README, results/summary.tsv (summary script metric map)
- pack-up llrepro-kf-ar-topk (2026-10-24), README §Where the time goes, results/llr/bneck.llr{3,5,6,7}-c80
- pack-up llrepro-c96-bottleneck (2026-10-26), README §Concurrency, §Bottleneck at C96
- pack-up llrepro-c104-conc (2026-10-27), README
- teammate notes: P8D8 C80/C112 tracing (2026-09-23) §1, §2.1, §4.1, §5.3; prefill-opt (2026-10-27/28) README and
  results/run-llr37-v3-*.txt
