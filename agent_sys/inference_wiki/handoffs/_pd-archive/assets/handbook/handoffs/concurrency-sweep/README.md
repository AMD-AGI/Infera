# Concurrency sweep; re-sweep after every stack change

## Purpose

What this node is: the client concurrency (CONC = number of parallel AgentX trajectory lanes in the closed-loop
benchmark) treated as a first-class tuning knob of a PD-disaggregated deployment, plus the signatures that tell you
when you are past the throughput peak (inline sub-node `saturation-signatures`).

Transferability: **[agnostic]**. Nothing here depends on GLM-5.2's architecture; the numbers do. It applies to any
closed-loop, multi-turn, long-context agentic workload served PD-disaggregated (prefill leg, KV transfer, decode leg).
The binding stage that sets the peak differs per stack (prefill queue / prefix-cache capacity, KV transfer, or decode KV
capacity and step time), which is why the peak moves.

Takeaway for a new model: never tune at a fixed concurrency inherited from somebody else's stack. Every time the stack
gets faster or gets more KV capacity, the peak moves (on GLM-5.2 it moved C40/C48 same-node -> C56 cross-node ->
C72-C80 with a PP4 prefill + DCP4 decode -> C96 on the 4+4 stack -> C104 on the K3 stack, where the mean of 3 runs is
48,204 tok/s/chip). Sweep from below the expected knee in steps of ~8 lanes (4 near the peak), bracket the peak with at
least one point on each side, and read qps, mean ISL, TTFT and the decode prealloc-wait fraction next to the score.
Past the knee the drop is steep (-6.3 % for +8 lanes on the best stack; -26 % for +16 lanes on an early KV-capacity-bound
stack), and when an unsafe throughput flag is removed the peak moves down again (garble-free stack: C88).

## Tree position

- Parent handoff: `workload-concurrency` - Workload and concurrency (closed-loop AgentX).
- Ancestors: `root` - PD-disaggregated AgentX throughput tuning knowledge tree.
- Child handoffs: none (leaf handoff).
- Sub-items covered inline: `saturation-signatures` - Saturation / collapse signatures past the knee (pitfall), see
  section "Sub-items" below.
- Cross-links (edges from tree.final.json):
  - `depends-on -> bottleneck-localization` (the peak is set by the binding stage; locate it with the queue-state and
    Little's-law method there before and after each sweep).
  - from the inline sub-node: `related -> transfer-timeouts` (1800 s KV-wait timeouts rise with concurrency).
- Related reading in the same area (siblings, not edges): `score-anatomy` (score ~ qps x mean ISL),
  `workload-characterization` (ISL drift within a run, mix variance > 3 %).

## How to run

Knobs (exact names as used; `items/command` shows them with placeholders):

| knob | where | values used on GLM-5.2 |
|---|---|---|
| `CONC` | AgentX/AIPerf client (InferenceX agentic-coding replay, `CONC=$CONC` in its runtime.env) | 40 ... 256; best stacks 88-104 |
| `DURATION`, `WARMUP_PER_LANE` | same client | 3600 s, 10 warm-up requests per lane (all reference numbers) |
| decode `--max-running-requests`, `--cuda-graph-max-bs` (`--cuda-graph-max-bs-decode`) | decode server | must not cap the sweep: e.g. 96 when per-rank running exceeded the old 16/DP cap at C48; on the 4+4 stack per-rank running mean 12 / p90 18 at C96, so a per-rank graph cap of 64 did not bind |
| decode `--mem-fraction-static` | decode server | interacts with the peak (KV capacity): llr51 = mem 0.96 at C104 cut prealloc-wait 0.58 -> 0.51 (single run, +1.2 %, at the edge of the +-1 % spread) |

Suggested procedure (guidance, adapt to your budget; each sweep point costs ~1 h of a full P+D deployment, so the
analysis step comes first):

1. Analyse before sweeping (cheap, no extra GPU hours): run `items/code/bneck_prealloc.py` on the logs of the run you
   already have and locate the binding stage at the current CONC (`bottleneck-localization`). If the decode
   prealloc-wait fraction is already ~0.6+ or the prefill queue / transfer residence is growing, more lanes will mostly
   add TTFT; if a cap (max-running, graph max bs) binds, raise it instead of sweeping. See "Open directions" for the
   code paths and metrics to read.
2. Choose points: start at or below the last known peak, step ~+8 lanes (~+4 near the knee), and continue until one
   point above the best one has dropped. If the lowest point is the best, add a lower point: the peak is not bracketed.
3. A fresh deployment per point is the cleaner protocol (the 4+4 kit restarts per point). Sweeping on one live
   deployment is cheaper; then say so, because the first point runs colder than later ones.
4. Per point, the useful minimum is score, qps, mean ISL, TTFT p50/p90 and the count of
   `Decode transfer failed ... timed out after 1800.0s in KVPoll.WaitingForInput` lines; decode KV usage,
   prealloc-wait fraction, prefill batches/s and prefix hit come from `bneck_prealloc.py` at no extra cost. Do not spend
   effort polishing the table beyond what the decision needs.
5. Replicate when the candidate is within ~2 % of its neighbour (the run-to-run spread on the best stack was +-1 % over
   3 replicates; the closed-loop mix varies > 3 %). A clear cliff (-6 % and worse) does not need a replicate.
6. Re-sweep after a capacity or step-time change (new shape, faster decode kernel, more KV memory, spec-decoding
   change, removal of an unsafe flag). If two or three consecutive CONC or one-knob changes land inside the noise band,
   stop sweeping and step back to the structural options in "Open directions".

Decision rule: adopt the CONC with the highest replicated score; prefer the lower of two points inside the noise band
(lower TTFT, fewer timeouts). These steps are a minimum bar to keep the numbers interpretable, not a checklist to
complete for its own sake. On GLM-5.2 throughput peaked where the decode prealloc-wait fraction was ~0.5-0.6 and
fell beyond ~0.7 (empirical, this stack family only). Reject a point whose gain comes only from qps while mean ISL
falls by the same amount (score ~ qps x mean ISL; a lighter mix is not more capacity).

## Result

All scores are AgentX total tok/s per GPU over all P+D GPUs (tok/s/chip), 3600 s, MTP/EAGLE with **simulated
acceptance** (`SGLANG_SIMULATE_ACC_LEN` 3.61 at EAGLE 5/1/6, 2.99 at K3 = EAGLE 3/1/4): timing only, no correctness
claim. Single runs unless stated. Noise: +-1 % score spread on 3 replicates of the best stack (C104: 48,713 / 48,103 /
47,795); qps spread +-0.1 % on 2 replicates; the closed-loop ISL mix differs > 3 % between runs.

### A. Where the peak sat, stack by stack (peak history)

| date | stack (label) | points (tok/s/chip) | peak | reference / delta | status | evidence |
|---|---|---|---|---|---|---|
| 2026-09-19 | v0.5.19 P4D4 cross-node, KV-capacity bound (t2f) | C40 19,799 / C56 14,676 / C72 8,764 / C96 3,028 | C40 (lowest point; peak not bracketed below) | C56 -25.9 %, C96 -84.7 % vs C40 | info | experiment |
| 2026-09-20 | v0.5.19 P8D8 cross-node, TP8/DP8 both legs | C80 19,513 / C112 19,014 / C144 12,555 / C192 7,409 / C256 5,329 | <= C80 (lowest point) | C112 -2.6 %, C144 -34 % vs previous | info | experiment |
| 2026-10-10 | v0.5.21 same-node P4D4 (e2c) | C44 20,524 / C40 21,696 | C40 (confounded) | +5.7 % C40 vs C44, confounded: C40 was a warm (2nd) run and C44 a fresh run; warm vs warm (e2j, next row) C40 vs C44 was flat (+0.4 %) | info | experiment |
| 2026-10-12 | v0.5.21 same-node P4D4 (e2j, warm stack) | C40 21,681 / C44 21,773 | flat | +0.4 %, TTFT mean 5.21 -> 9.02 s | neutral | experiment |
| 2026-10-12 | v0.5.21 same-node q1 (decode max_running 96, prefill mem 0.88) | C44 21,862 / C48 22,306 / C52 21,418 | C48 | +2.0 % vs C44; C52 -4.0 % vs C48 | kept | experiment |
| 2026-10-12 | same-node decode-expert8 stack (x8d2) | C48 23,591 / C52 21,713 | C48 | C52 -8.0 % | info | experiment |
| 2026-10-13 | v0.5.21 same-node small HiCache (tb56n, ratio 1.5) | C56 18,016 / C64 15,108 | C56 | -16.1 % | info | experiment |
| 2026-10-21 | v0.5.21 same-node G4 (new rule) | C56 mean 21,289 / C52 23,048, 23,367 | C52 | +9.8 % (A2) vs C56 mean | kept | experiment (n=1) |
| 2026-10-21 | v0.5.21 cross-node P4D4 rail i <-> i (G3 g3x1, G4 g4x2) | G3 C56 25,524 / 25,376, C60 23,905, C64 22,860; G4 C56 24,398 / 24,896, C60 23,056, C64 22,670 | C56 | G3 C60 -5.8 %, C64 -9.9 % vs C56 A2 | kept (C56) | experiment |
| 2026-10-23 | PP4 prefill + DCP4 decode (ppdc) | C56 27,426 / C64 29,817 / C72 31,128 / C80 31,076 | C72-C80 plateau | C72 +13.5 % vs C56; C80 -0.2 % vs C72 | kept | experiment |
| 2026-10-25/26 | 4+4 PP4 prefill + DPA4 decode, EAGLE 5/1/6 (llr21 config) | C80 mean of 3 43,399 / C88 44,233 / C96 44,432 | C96 (saturating) | C88 +1.9 %, C96 +0.45 % vs C88 | kept | experiment |
| 2026-10-27 | same + K3 + FP8 draft + GEMM csvs + decode mem 0.95 (llr35/llr37 stack) | C96 mean 47,897 / C104 mean of 3 48,204 / C108 47,322 / C112 45,668 | **C104** | C104 +0.6 % (mean vs mean); C112 -6.3 % vs llr37 | kept | experiment |
| 2026-10-28 | same stack with PP comm overlap OFF + decode custom AR OFF ("garble-free settings") | C88 44,245 / C96 42,543 / C104 42,186, 37,919 / C112 39,475 | <= C88 (C80 not run) | C88 -8.2 % vs 48,204 | open | experiment |

Second-hand (a teammate's runs, own deployments): P8D8 with request tracing C80 20,115.59 -> C112 18,203.50 total
tok/s/GPU (-9.51 %); 3P1D v0.5.21 r2 C112 20,545 > C128 19,758 > C144 18,001 > C160 17,754 > C176 16,298 (-20.7 %
C176 vs C112).

### B. The final two sweeps in detail (4+4 PP4xTP1 prefill -> TP4/DPA4 decode, cross-node)

llr = run id of the 4+4 reproduction campaign; llr37 = the best-stack run.

| run | CONC | score | qps | TTFT p50 s | decode KV usage | prealloc-wait frac | other | status |
|---|---|---|---|---|---|---|---|---|
| llr21r (mean of 3; this run 43,716) | 80 | 43,399 | 2.875 | 2.99 | 0.75 | 0.11 | TPOT 16.2 ms, decode step p50 52.5 ms, prefill PP0 2.25 batch/s | ref |
| llr23 | 88 | 44,233 | 2.931 | 4.09 | 0.85 | 0.35 | TPOT 16.9, step 53.3, PP0 2.07, bootstrap-req 3.1 | kept then |
| llr24 | 96 | 44,432 | 2.941 | 5.51 | 0.90 | 0.59 | TPOT 17.6, step 55.3, PP0 1.96, bootstrap-req 7.2 | kept (base) |
| llr35 / llr35r | 96 | 47,843 / 47,950 | 3.126 | 5.0 | 0.86 | 0.35 | new stack (K3 etc.) | base |
| llr37 / llr37r / llr37r2 | 104 | 48,713 / 48,103 / 47,795 (mean 48,204) | 3.209 / 3.213 | 6.0 | 0.92 | 0.58 | TTFT p90 15.0 s, 2-4 1800-s timeouts per run | **kept (best)** |
| llr43 | 108 | 47,322 | - | 8.0 | - | 0.73 | step p50 41.7 ms | rejected |
| llr39 | 112 | 45,668 | 3.066 | 10.0 | 0.95 | 0.90 | GPU prefix hit 0.43 -> 0.39, TTFT p90 23.4 s | rejected |
| llr48 | 88 | 44,245 | 2.947 | 4.8 | 0.81 | 0.23 | garble-free; 1 timeout | open (best garble-free) |
| llr46 | 96 | 42,543 | 2.831 | 5.9 | - | 0.42 | garble-free; 5 timeouts | - |
| llr45 / llr45r | 104 | 42,186 / 37,919 | 2.896 / 2.639 | 7.6 / 11.3 | - | - | garble-free; 14 / 17 timeouts (unstable run to run) | - |
| llr47 | 112 | 39,475 | 2.744 | 11.8 | - | 0.94 | garble-free; 21 timeouts | rejected |

At C96 on the llr21 config the decode leg was the bottleneck: decode GPUs 100 % busy, VRAM 286-288 of 288 GiB, prefill
GPUs 61-81 %; raising CONC 80 -> 96 (+20 %) gave +2.3 % req/s, the extra requests waited for decode KV (prealloc /
bootstrap). The garble-free stack is prefill-bound instead (prefill PP0 1.5-1.7 batches/s vs 1.93), and its peak is
lower.

### C. Earlier same-node / cross-node sweeps in detail

| sweep | CONC | score | qps | mean ISL | TTFT | binding signal |
|---|---|---|---|---|---|---|
| q1 same-node | 44 / 48 / 52 | 21,862 / 22,306 / 21,418 | 1.208 / 1.220 / 1.256 | 143.7k / 145.3k / 135.5k | mean 7.79 / 11.97 / 15.82 s | Little's law: prefill queue 2.0 / 3.6 / 5.2 s, KV send 4.5 / 6.5 / 8.2 s, decode running ~12-13 s flat -> prefill side limits |
| G3 cross-node (g3x1) | 56 / 56 / 60 / 64 | 25,524 / 25,376 / 23,905 / 22,860 | 1.557 / 1.554 / 1.461 / 1.492 | 130.2k / 129.6k / 129.9k / 121.5k | p50 4.28 / 4.53 / 5.56 / 8.29 s | transfer p50 1.0-1.25 s (barely moves); prefill queue avg 7.3-7.7 -> 11.6 -> 14.4 s; GPU hit 0.906 / 0.873 -> 0.838 -> 0.814 |
| ppdc (PP4 + DCP4) | 56 / 64 / 72 / 80 | 27,426 / 29,817 / 31,128 / 31,076 | 1.671 / 1.898 / 2.075 / 2.208 | 130.3k / 124.8k / 119.1k / 111.7k | p90 3.59 / 5.40 / 15.14 / 21.28 s | GPU prefix hit 0.877 -> 0.711; TPOT 19.3 -> 23.5 ms; KV xfer p50 0.55 -> 1.74 s; binding limit at C72-C80 not measured |

Same-node C52 vs C56 (G4, 2026-10-21): transfer_kv p50 7.5 -> 4.3 s, prefill queue avg ~9.5 -> 5.4 s, GPU hit
0.89 -> 0.91-0.93: with a slow (same-node) transfer stage near saturation, a small concurrency cut collapsed that queue
and raised the score +9.8 % (n=1).

## Environment

Placeholder environment (details in `items/env/environment.md`): 1P1D PD on two 8-GPU MI355X (gfx950) nodes,
`<prefill-node> -> <decode-node>` over Mooncake RDMA (one ionic rail per GPU) for the cross-node sweeps, or both legs
on one node (KV over HIP IPC/XGMI) for the same-node sweeps. Model GLM-5.2-MXFP4 (`${MODEL_DIR}`). Serving
`${IMAGE}` = SGLang-based ROCm image + local patches: v0.5.19 (sglang 0.5.19.dev20260917+ga9fb1c3238) for the 09-19/20
sweeps, v0.5.21 (sglang 0.5.21.dev20261008+g11b1fb21de, Mooncake transfer engine) for 10-10..10-21, a v0.5.22-based
image for the ppdc and 4+4 (llr) sweeps. Client: InferenceX AgentX agentic-coding replay (InferenceX 918524ff, trace
set cc-traces-weka-062126) driven by AIPerf, 3600 s, 10 warm-up requests per lane.

## Watch out

- **Simulated acceptance is not correctness.** The 48,204 stack garbles with real acceptance (mainly prefill
  `SGLANG_PP_COMM_OVERLAP=1`, plus decode custom all-reduce, per a teammate's bisect); without those flags the peak
  moves to <= C88 (44,245, single run). Re-find the peak after any correctness fix.
- **Mix drift confounds the score.** Mean ISL falls as CONC rises (measured: ppdc 130.3k -> 111.7k from C56 to C80;
  mean turn index 27.4 -> 26.3 from C56 to C64 in one read-only analysis; that fewer deep turns per lane fit in the
  hour is a ledger reading, not measured), so part of a "gain" can be a lighter mix; report qps and ISL with the score.
- **Single runs.** Most points are n=1. The C104 single-run gain over C96 was +1.7 %; with 3 replicates it is +0.6 %.
- **One-deployment sweeps carry cache state.** Several v0.5.19/v0.5.21 sweeps ran points sequentially on one live stack
  (A2/A3/A4); the first point is colder; later points see a full HiCache.
- **Bracket the peak.** Two early sweeps had their best value at the lowest point measured, so the true peak was never
  bracketed.
- **Do not use ITL/TPOT as a capacity signal** (see sub-items): near the knee TPOT rises slowly, past collapse ITL falls.
- **Timeouts are part of the result.** 1800-s KV-wait timeouts rose with CONC (garble-free C88 1 -> C112 21); count them.
- **Caps can masquerade as a knee.** Check decode `--max-running-requests` / graph max bs / per-rank running before
  reading a plateau as saturation (the C144 teammate RCA ruled out caps, graph coverage, per-rank imbalance and NIC).
- Open: what binds the PP4+DCP4 plateau at C72-C80; the prefill-side cause of the 1800-s timeouts; replicate of the
  garble-free C88 point (cancelled 10-28).

## Open directions

GLM-5.2 numbers here are priors, not rules.

- Not tried / not isolated: garble-free stack below C88 (C80 not run) and its C88 replicate (cancelled); C100 on the K3
  stack (points were C96 / C104 / C108 / C112); what binds the PP4+DCP4 plateau at C72-C80 (prefill prefix capacity vs
  decode step time, not measured); the prefill-side cause of the 1800-s timeouts; the recompute vs HiCache I/O vs
  network split of the miss-amplification loop; the size of the one-deployment cache-carryover confound (never A/B'd);
  llr51 decode mem 0.96 at C104 (+1.2 %, single run); `decode_sum_seq_lens` semantics (unconfirmed).
- Could flip on another model / hardware (inference from the per-stack history): the peak follows the binding stage,
  so a different KV size per token, decode step time or transfer speed moves it. A slow transfer stage made a lower CONC
  win (same-node C52 > C56 +9.8 %); a small host cache made C64 collapse (-16 % to -59 %); the prealloc-wait ~0.5-0.6
  peak gauge was calibrated on one stack family only. With a latency SLO (not a constraint here from 10-26) the chosen
  point would be lower.
- If this lever stalls (consecutive points in the noise band): the extra lanes are queueing at a saturated stage, so
  change the stage, not CONC: `shape-pd-ratio-instances` (tree summary: one PP4 prefill instance sufficed up to ~C88,
  2P1D won above it; teammate 1P1D C128 GPU hit 0.691 vs 2P1D 0.937), `decode-kv-capacity` / `decode-mem-fraction`,
  `decode-dpa-vs-dcp`, `prefill-kv-capacity` / `hicache-size`, `async-cpu-tier`, `context-resend-decode-radix`.
- Cheap analysis before a sweep on a new model: (a) read the existing run's decode/prefill logs with
  `bneck_prealloc.py` ("Decode batch," `#prealloc-req`, `#transfer-req`, `token usage`; prefill batches/s, bootstrap,
  cached vs new tokens) and the 5-s `/metrics` series for Little's-law residence per stage (`bottleneck-localization`);
  (b) code read with LSP/serena of the PD decode prealloc / transfer queues and the KVPoll wait that emits the 1800-s
  timeout (locate by the log strings above; module names differ per SGLang version - inference, not read here);
  (c) search upstream issues/PRs for the HiCache and PD-admission changes in your image (GLM-5.2 example: HiCache kernel
  PR #37152 was absent from the v0.5.19 image of the early sweeps). Decisive: decode prealloc-wait already ~0.6+ or
  prefill queue residence growing with flat decode residence means more CONC will not help - skip the sweep and act on
  that stage; prealloc-wait < ~0.3 with no stage saturated suggests (inference) a 2-3 point upward sweep is worth it.

## Sub-items

### saturation-signatures - Saturation / collapse signatures past the knee (pitfall)

[agnostic] What the system looks like once CONC exceeds capacity, measured on GLM-5.2 sweeps (own runs unless marked
second-hand):

| signature | measured | source run |
|---|---|---|
| Throughput cliff, not plateau | C40 19,799 -> C56 14,676 -> C72 8,764 -> C96 3,028; TTFT mean 7.41 -> 38.74 -> 124.52 -> 418.61 s | t2f P4D4 v0.5.19 (2026-09-19) |
| Prefix-cache hit collapse vs theoretical | server GPU hit 93.9 % -> 65.0 % -> 27.3 % -> 11.5 % (overall 95.2 % -> 86.8 % -> 75.3 % -> 22.3 %) while the trace's theoretical hit stays ~95.7 %; kv_gpu_usage pinned 1.0 from C56; 9-15-request wait queue at C56 | t2f |
| ITL falls while throughput collapses | ITL mean 13.58 -> 13.77 -> 12.10 -> 11.08 ms (C40 -> C96) | t2f |
| Phase-conditioned inversion | C112 -> C256: ITL p50 15.92 -> 10.18 ms, interactivity 62.8 -> 98.2; effective decode concurrency p50 40 -> 25 -> 10 -> 7; effective prefill concurrency p50 69 -> 169 -> 243 -> 305; TTFT p50 11.30 -> 159.51 s; aggregate active decode throughput 2,502.30 -> 966.39 tok/s while per-user 69.75 -> 118.98 | P8D8 v0.5.19 (2026-09-20) |
| Survivor bias toward short requests | successful mean ISL 118,523 (C80) -> 83,649 (C256); failed requests at C256 mean ISL 396,554 (n=51), at C192 492,627 (n=18) | P8D8 |
| Prefill busy, decode idle at the cliff | C144 stall: all decode ranks num_running_reqs 0, prefill logging batches with queues, no dead rank, rails 0 faults, health endpoints 200 | P8D8 C144 |
| Prealloc-wait fraction marks the peak (empirical correlation) | C80 0.11 / C88 0.35 / C96 0.59 (llr21 config); C96 0.35 / C104 0.58 / C108 0.73 / C112 0.90 (K3 stack); peak around 0.5-0.6 | llr runs (2026-10-26/27) |
| Prefill KV pinned by in-flight transfers | in-flight share of prefill KV C48 12-14 %, C56 21-23 %, C64 28-32 %; G2 C56 -> C64 qps -9.3 %, ISL -6.9 %, GPU hit 0.918 -> 0.837, new tok/request +29 % | v0.5.21 offload runs (2026-10-19, read-only analysis) |
| HiCache-light configs collapse at C64 | pc64 (prefill_complete write policy) C64 10,480 vs same config C48 18,225 (-42.5 %), TTFT mean 82.77 s, GPU hit 0.493; wts64 (write_through_selective) C64 8,681 vs C48 21,226 (-59.1 %), TTFT mean 107.15 s, GPU hit 0.428, TPOT 9.2 ms, warm-up alone 5,354 s | v0.5.21 same-node (2026-10-14), single runs |
| Caps ruled out at an overloaded point (second-hand) | P8D8 C144: 12,015.5 tok/s/chip; max running 20/65 vs cap 256 (32/rank never hit); decode graph 472,683 passes, eager 0; prefill compute CV 1.17 %; rails 1.01-1.54 GB/s, no retransmit; prefill waiting queue p50 135, transfer queue 146, decode KV ~90-95 % | teammate C144 RCA (2026-09-22) |
| Timeouts grow with CONC | `Decode transfer failed ... timed out after 1800.0s in KVPoll.WaitingForInput`: garble-free C88 1 / C96 5 / C104 14, 17 / C112 21; overlap-on C104 2-4 | llr44-48 (2026-10-28) |
| Coupled queue / decode-KV loop (second-hand) | C80 -> C112: P queue 5.576 -> 22.409 s, D transfer wait 9.421 -> 28.029 s, D allocation wait 0.034 -> 0.793 s, miss tokens +29.92 %, D running did not grow | teammate P8D8 tracing (2026-09-22/23) |
| Miss amplification (second-hand) | C144: actual hit 82.96 % vs theoretical ~95.5 %; host pool 99.96 % full; compute tokens ~3.8x the infinite-cache ideal; 1P1D C128 hit 0.691 vs 2P1D C128 0.937 | teammate C144 RCA |
| Overflow in 3P1D (second-hand) | C112 -> C176: prefill cache share 93.5 % -> 83.4 %, new-compute rate 26.6k -> 53.9k tok/s, decode KV > 90 % time 1.9 % -> 41.4 %, decode running per rank 5.87 -> 3.75 | teammate 3P1D r2 |

Reading order for a saturated point (from the P8D8 analysis): (1) tok/s/chip, output throughput, completed requests;
(2) TTFT p50/p90 and error count; (3) effective prefill vs decode concurrency (where congestion sits: before or after the
first token); (4) aggregate vs per-user active decode throughput; (5) theoretical vs actual cache hit and cache usage;
(6) ITL last, labelled as conditioned on requests that reached generation.

Mechanism status: the feedback loop "longer prefill queue -> longer reuse distance -> prefix eviction -> more misses ->
longer prefill service; meanwhile decode KV is pre-allocated for requests still waiting for their KV, shrinking decode
admission" is supported by the teammate's request tracing (second-hand) and by the correlated counters above; its
per-component time split (recompute vs HiCache I/O vs network) was not measured in our runs. The prefill-side cause of
the 1800-s timeouts is not measured.

## Mechanism (evidenced)

- Score ~ qps x mean ISL (closed loop): this is arithmetic on the metric (score = total input+output tokens per second per GPU; output is ~1k tokens/request, input ~110-145k), not a mechanism; measured example: at C52 on q1, qps +3 % but mean ISL -6.7 % and the score fell.
- Where the extra lanes reside (Little's law on 5-s /metrics, q1): prefill queue and KV-send residence grew, decode
  running residence stayed flat -> extra lanes queued on the prefill side (experiment).
- On the 4+4 stack at C96 the extra requests waited for decode KV allocation (prealloc / bootstrap counters, decode GPU
  100 %, VRAM 286-288 of 288 GiB) (experiment).
- Why the peak moves: it follows whichever stage binds; this is shown by the sequence above (inference from the
  per-stack binding signals, not a controlled experiment).

## Sources

- pack-up p8d8 agentx-sweep (2026-09-20): README, results.csv, ITL-inversion root-cause analysis (sections 3.13, 4, 5, 7, 11).
- pack-up agentx-t2sweep-simacc (2026-09-20): README, t2-summary.csv, notes section 3.
- pack-up v0521-1p1d-agentx-c44 (2026-10-12): working process R028/R030.
- pack-up v0521-cap-c44c48 (2026-10-13): README key findings, working process X1 / Q1 A3 / Q1 A4.
- pack-up v0521-runshare-highconc (2026-10-14): tb56 vs tb56n A/B; v0.5.21 conclusions document section 2.
- pack-up v0521-baseline-xnode-g3g4 (2026-10-22): notes sections 2 and 5, results summary.tsv.
- pack-up ppdc-pp4-dcp4 (2026-10-23): README, results summary.tsv.
- pack-ups llrepro-ppcomm-c88 (2026-10-25), llrepro-c96-bottleneck (2026-10-26, incl. bneck script),
  llrepro-c104-conc (2026-10-27), llrepro-garblefree-sweep (2026-10-28); optimization ledger rows A-23, A-24, A-37,
  A-37r, A-37r2, A-39, A-43..A-48, A-51.
- debug ledger / working-process notes (2026-10-12..10-21); weekly report 2026-10-19..26.
- teammate analyses (second-hand): P8D8 C80 vs C112 request tracing, P8D8 C144 runtime RCA, 3P1D v0.5.21 review.
