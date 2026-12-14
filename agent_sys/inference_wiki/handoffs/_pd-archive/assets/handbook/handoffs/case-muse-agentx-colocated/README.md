# Muse Spark AgentX, aggregated SGLang campaign on MI355X

## Purpose

This case preserves the initial C40 checkpoint and indexes the later campaign. Use the follow-up handoffs for the final configuration and measured boundary. [Campaign and source packups](../../references/muse-evidence-index.md)

This is the root case study of the Muse Spark AgentX campaign (2026-10-27 .. 2026-11-12): **one colocated SGLang
instance (no prefill/decode split, no Mooncake) of `amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4` + DFlash draft on
MI355X, scored with the InferenceX AgentX replay**. Its last phase (11-10 .. 11-12) took the published InferenceX PR
#4881 point (47,866 tok/s/GPU, image `muse-spark-open-mi355-1106`, TP4/EP4 at C40 on GPUs 0-3), reproduced it on our
harness (47,441.5 / 48,011.1), added a stability fix and one cache lever to reach a replicated **new base of 50,634
(mean of 5, +5.8 %)**, and a static expert placement to reach **51,003.4 (one run, +6.6 %)**. The goal set by the user
was +30 % = **62,226**; the best run is 82.0 % of it [A]. The goal is not met.

It is a contrast case for this PD handbook: the method is the same as `case-llrepro-48k` (reproduce the strongest
published recipe, then one variable per scored run against a named same-node reference), but the engine is a single
instance, so every PD-specific node (router, KV transfer, P:D ratio) does not apply.

Transferability: **[specific]** for all numbers and knobs (Muse Spark MXFP4 + DFlash, 1106 image, MI355X, AgentX
replay). **[layout:colocated]** (proposed tag: holds for a single-instance engine where prefill and decode share GPUs;
on PD, re-test on the leg that has the same mechanism) for the levers. **[agnostic]** for the procedure:

1. Reproduce the published point on your own harness before changing anything (here -0.9 % / +0.3 %), and match qps,
   tokens per request and TTFT, not only the score.
2. Decide on same-node interleaved pairs at full duration (3600 s, 10 warm-ups per lane); across nodes the spread of
   one config was 0.7 % (50,454.8 .. 50,792.4).
3. Before each costly run, write the hypothesis and a cheap mechanism check (match-stats counters, routing
   histograms, a 20-step in-server profile, a kernel micro); after a kept run, confirm the mechanism in-server.
4. Close kernel lines with byte / traffic bounds before building (here: the small-M dense GEMM line was closed at
   <= ~1 ms/step without an e2e run).
5. In a closed-loop replay the score is qps x mean tokens per request; more concurrency trades one for the other
   (C48 +0.6 %, C56 -5.1 % here).

Takeaway for a new model: the first +5.8 % came from a **cache-policy env var that the upstream recipe sets and the
model hook defaults off** (FOOWW, fewer prefilled tokens), not from kernels; a decode step already at the HBM ceiling
for MoE left only small, imbalance-type wins (EP4 placement, ~0.7 ms/step). The remaining +22 % to the goal has no
identified lever inside the fixed precision; the levers that remain change precision and were left to the user.

## Tree position

- Parent handoff: `root`. Registered in the knowledge map as section 2.15 (colocated Muse Spark contrast case, not PD);
  this case node is the head of that section, there is no separate Muse area overview.
- Child handoffs:
  - `muse-fooww-prefix-reuse` — FOOWW (`SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1`): +5.4 / +5.8 / +6.3 %
    same-node, prefilled tokens -18 %, full chunks -34 %, match-stats mechanism.
  - `muse-ep4-expert-placement` — static per-layer EP4 permutation from routing histograms: rank spread 43.9 -> 23.2
    us/layer, wait 1.39 -> 0.72 ms/step, e2e +1.0 % (one run).
  - `muse-tp4-scratch-crash` — TP4 `HSA_STATUS_ERROR_OUT_OF_RESOURCES` on TP1 (4 of 6 runs on one node),
    `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0`, first misattributed to FOOWW.
  - `muse-tp4-decode-step-anatomy` — TP4 C40 VERIFY 42.6 ms anatomy, closed small-M GEMM line, prefill bounds,
    closed-loop concurrency trade-off.
- Sub-items covered inline: the decision ledger (kept / neutral / rejected / open), the phase 1-2 history (TP8 on the
  1020 image), incidents, open items.
- Cross-links (tree edges):
  - `related -> case-llrepro-48k` (same reproduce-then-stack method on GLM-5.2 PD)
  - `related -> shape-pd-vs-aggregated` (this is an aggregated / colocated data point)
  - `exercised -> gap-analysis-vs-reference` (WHY_47K: why the published TP4 point beat our TP8 stack)
  - `exercised -> measurement-discipline` (same-node pairs, live-config proof, short-window detection)
  - `exercised -> concurrency-sweep` (closed loop: C48 / C56 at TP4, C96 / C112 / C128 at TP8)

Later experiment handoffs: `muse-tp8-kv-topology`, `muse-tp8-sdma-baseline`, `muse-tp8-kernel-composition`, `muse-tp4-c58-operating-point`, `muse-tp4-prefill-pipeline`, `muse-tp4-c58-public-sweep`.

## Propose reason

Layout tags: `layout:aggregated`, `mix`.

Reproduce the strongest public recipe, then compare the earlier campaign levers under that effective configuration. Separate the C40 cache and stability corrections before changing concurrency.

## How to run

`items/command` reproduces the new base and the best config (one colocated TP4/EP4 server on GPUs 0-3 + the AgentX
client), with placeholders for image, weights and work dirs. Procedure as executed:

0. **Analyse before a costly run.** Phase 3 started with a written comparison of the published point and our own
   best (`WHY_47K`): shape (TP4/EP4 on 4 GPUs vs TP8), image (1106 = 1020 + 14 overlay layers, 66 files differ),
   recipe (page 128, shortest-prefill-first, pdi 24, ...), and operating point (10 vs 14 sessions per GPU; 152.7k vs
   117.6k tokens per request).
1. **Reference** = InferenceX #4881 TP4 C40 recipe on the 1106 image, as published (run 42394597374).
2. **Reproduce** it (official mode: 3600 s, 10 warm-ups per lane, simulated DFlash acceptance 4.05). Accept when score,
   TTFT, tokens per request and req/GPU/h match (R1: 47,441.5 vs 47,866; TTFT p50/p95 1.47/3.35 vs 1.45/3.35 s; 152.3k
   vs 152.7k tok/req; 1,121 vs 1,128 req/GPU/h).
3. **Fix stability first**: TP4 runs crashed on one node (4 of 6); `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0` is part of
   every later config (`muse-tp4-scratch-crash`).
4. **Port earlier levers one at a time** in same-node pairs (FOOWW first, it was +15.3% across two vs two TP8 runs in phase 2).
5. **Mechanism check of every kept lever**: FOOWW with a behaviour-neutral match-stats overlay (m0 / m1 pair); EP4
   placement with expert-hit histograms -> offline model -> in-server 20-step profile.
6. **Decision rule** (as applied): keep when the same-node delta exceeds the ~0.7 % node-to-node spread and the
   mechanism is confirmed; neutral inside it; rejected when worse beyond it; a run whose qps window is short
   (`request_metrics.qps.samples` well below ~3,620) or with few profiled requests (healthy ~4,700) means the server
   died and is not a result.
7. **Replicate** a single-run keep before calling it the base (EP4 replicate A B A B was queued and interrupted on
   11-13; still open).

## Result

All scores: InferenceX AgentX replay via AIPerf (`total_tput_tps` per GPU, input + output tokens incl. cached input,
4 GPUs for TP4, 8 for TP8), **simulated DFlash acceptance length 4.05** (`SGLANG_SIMULATE_ACC_LEN=4.05`,
`match-expected`, `real-draft-token`; set by the launcher for every run, `scripts/server_launch.py:50-51` [F]), official
mode 3600 s / 10 warm-ups per lane unless marked, one fresh server per run. Evidence: experiment, own runs, numbers
from `results/json/<tag>/inferencex_result.json` [F]; deltas computed from the two numbers [A]. Nodes are named A..F
(run-tag letters in parentheses).

### Phase 3 headline (1106 image, TP4/EP4, C40, GPUs 0-3)

| step | run(s) | per GPU | vs reference | status |
|---|---|---|---|---|
| InferenceX #4881 published | run 42394597374 | 47,866 | - | target reference |
| R1 reproduction, our harness | n0433r1 (node F) / o139r1a (node A) | 47,441.5 / 48,011.1 | -0.9 % / +0.3 % | reproduced |
| + reclaim0 (`HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0`) | o139nr (A) / b06a1 (B) / v026m0 (E, neutral match-stats overlay) | 47,995.1 / 47,777.3 / 47,478.8 | ~0 % | kept (stability, not speed) |
| + FOOWW = **new base** | o139nrf (A), b06f1 (B), v117a1, v117a2 (C), v003a3 (D); v026m1 (E, overlay) | 50,581.5 / 50,560.0 / 50,792.4 / 50,779.2 / 50,454.8; (50,485.2) | same-node +5.4 % (A), +5.8 % (B), +6.3 % (E); mean of 5 = **50,634**, +5.8 % vs 47,866 | **kept** |
| + EP4 expert placement (kf2-epperm-ep4-r1) | v026e1 (E) | **51,003.4** | +1.0 % vs same-node v026m1 50,485.2; +0.7 % vs base mean | provisional keep, **one run** |

Best single = 51,003.4 = +6.6 % over 47,866 = 82.0 % of 62,226 [A]; the goal needs +22.0 % more from the best run,
+22.9 % from the base mean [A]. Node-to-node spread of the new base: 50,454.8 .. 50,792.4 (0.7 %).

Supporting counters (TTFT p50 / p95 s): R1 o139r1a 1.42 / 3.31; base v117a1 1.31 / 2.79; EP4 v026e1 1.28 / 2.78; ITL
mean 9.73 ms (v026e1) vs 9.96 ms (v026m1).

### Decision ledger on the 1106 TP4 stack

| lever | run(s) | result | status | why / note |
|---|---|---|---|---|
| FOOWW | 3 same-node pairs | +5.4 / +5.8 / +6.3 % | kept | prefilled tokens -18.3 %, full 16k chunks -34 %, prefill queue 1.2 -> 0.5; `muse-fooww-prefix-reuse` |
| reclaim0 | o139nr, b06a1, all later TP4 runs | ~0 % | kept (stability) | without it 4 of 6 TP4 runs on node A died; `muse-tp4-scratch-crash` |
| EP4 static expert permutation | v026e1 vs v026m1 | +1.0 % (one run) | open / provisional keep | in-server: spread 43.9 -> 23.2 us/layer, wait 1.39 -> 0.72 ms/step; `muse-ep4-expert-placement` |
| gemm-r6-det BF16 tuned csvs | o139r6 vs o139nrf | 50,570.4 vs 50,581.5 (0.0 %) | neutral, not kept | median verify uses <= 128 rows on FP8 / row-major paths; BF16 rows rarely apply |
| client C48 (no FOOWW) | o139nr48 vs o139nr | 48,266.5 vs 47,995.1 (+0.6 %) | not kept | closed loop: mean tokens per request 152k -> 140k |
| client C56 (no FOOWW) | o139nr56 vs o139nr | 45,528.0 (-5.1 %) | rejected | 123k tok/req; TTFT p95 10.45 s |
| stream-interval 50 (vs 20) | v117s1 vs v117a1; v003s3 vs v003a3 | 50,799.1 vs 50,792.4 (0.0 %); 50,530.5 vs 50,454.8 (+0.15 %) | neutral | ITL -9 %, TTFT +0.2-0.3 s |
| prefill-decode-interval 48 (vs 24) | v003p3 vs v003a3 | 48,649.6 vs 50,454.8 (-3.6 %) | rejected (1 pair) | TTFT p95 3.01 -> 5.90 s; 2nd pair lost to an NFS quota error |
| Ulysses prefill off | v026u1 vs v026m1 | 49,224.6 vs 50,485.2 (-2.5 %) | rejected (Ulysses stays on at TP4) | at TP8 / 1020 the opposite held (Ulysses on -13.5 %) |
| small-M dense GEMM kernels (K1, D1-D3, LDS reuse) | micros only | tuning exhausted; row-tiled bound <= ~2.9 TB/s on weights; LDS-reuse best case -2.3 ms/step, planning ~-1.4, ~-0.8 if overlap does not improve | line closed | no e2e run; `muse-tp4-decode-step-anatomy` |
| prefill dense GEMM tuning | paper bound | <= ~0.9 % e2e | parked | |
| prefill reduce-scatter via aiter | micro | 685.0 vs 757.6 us at 134 MB -> ~0.2 % e2e | parked | link-bound |
| TP8 + 1106 levers (before the goal reset) | swafly, JRP r2, C96 / C128 | swafly 40,515.9 / 45,223.2; JRP r2 44,291.0 / 44,136.5; C128 -9.7 %, C96 -1.9 % vs C112 | out of scope | TP8 1106 runs bimodal (~45k vs ~40k) |

Not applied, user decision pending (precision-changing): FP8 QKV above 128 rows (-0.9 .. -1.6 ms/step), quantizing
the BF16 expert layers 0 / 61 (<= -2 ms/step), FP8 all-reduce transport.

### Where the TP4 decode step goes (bs 26, VERIFY 42.62 ms + DRAFT 2.41 ms, GPU busy 99.3 %)

MoE MXFP4 12.66 ms (at the HBM read ceiling, ~6.2 TB/s) | full attention 9.72 ms (81 % of attainable) | dense GEMMs
8.51 ms (weight floor ~2.3 ms) | all-reduce 6.08 ms (incl. ~1.4 ms EP-imbalance wait) | BF16 MoE layers 0/61 2.53 ms |
norms ~1.8 ms. EXTEND (16k chunk, 462-503 ms): full attention 27 %, MoE 18 %, dense 17 %, collectives ~110 ms exposed.
Details and the closed lines: `muse-tp4-decode-step-anatomy`.

### Earlier phases (TP8 on the 1020 image; context only)

| phase | span | point | per GPU | note |
|---|---|---|---|---|
| 1 | 10-27..10-30 | InferenceX PR4377 peak, C64 / local reproduction B01 | 32,849.79 / 32,983.48 | original recipe, TP8/EP8 |
| 1 | | A21 config, C96 | ~36.7k (+11.9 %) | mem 0.85 honored, pdi 0, Ulysses off, compact A4 MAX_ROWS 1024 |
| 2 | 11-02..11-10 | + FOOWW (same node) | 33,683 / 33,673 vs 29,384 / 29,054 | +15.3 %; two warmups per lane |
| 2 | | + `HSA_ENABLE_SDMA=1` (interleaved, same node) | 42,342 .. 42,507 vs 33,065 / 33,493 | +27.5 % |
| 2 | | + C112, extattn MAX_SPLIT=1, JRP r1c | best 45,331.2 (one run); replicated 44,483 mean | |
| 3 | 11-10..11-12 | 1106 TP4 C40 (this README) | 50,634 mean / 51,003.4 best | goal reset to +30 % over 47,866 |

WHY_47K reading: the published TP4 C40 point completes fewer requests per GPU-hour than our TP8 C112 (1,128 vs 1,387)
but each is ~30 % larger (152.7k vs 117.6k tokens) [A]; that fewer sessions per GPU and lower latency let sessions reach
their longer turns is inference [I].

## Environment

- One node, 8 x MI355X (gfx950, 288 GiB); every TP4 run on GPUs 0-3 (`HIP_VISIBLE_DEVICES=0,1,2,3`); no RDMA.
- `${IMAGE}` = `lmsysorg/sglang-rocm:muse-spark-open-mi355-1106@sha256:d231181df079a5b271a0459d024492c84a36caf8cb26ee019abad29e17eea4d2`
  (= 1020 image + 14 overlay layers; 1020 comparison image `@sha256:7343002d...`).
- Model `amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4` (HF main `c7bc74fd...`), DFlash draft (`46c90f41...`), 484 GB
  node-local; FP8 E4M3 KV; 8 draft tokens; simulated acceptance 4.05.
- Benchmark: InferenceX AgentX replay (AIPerf 1.0.12, dataset `semianalysis_cc_traces_weka_062126`), official mode
  3600 s, 10 warm-ups per lane; client image `python@sha256:e70237b2...`.
- Details: `items/env/environment.md`.

## Watch out

- **Simulated acceptance.** Every score forces DFlash acceptance 4.05; no output-correctness gate was run in phase 3.
- **Single-run keep.** EP4 placement (+1.0 %) is one run; the A B A B replicate is pending.
- **Dead-server runs look like low scores.** o139r1b (FOOWW without reclaim0) scored 48,790.4 with only 2,511 qps
  samples (vs ~3,620): the server died mid-window. Check `request_metrics.qps.samples` and
  `request_accounting.records_profiled` before reading a score.
- **Misattribution.** "FOOWW crashes at TP4" was the first reading; R1 without FOOWW crashed too; the cause was the
  scratch reclaim path (`muse-tp4-scratch-crash`).
- **Closed loop.** More concurrency raises req/step but lowers tokens per request; read tok/req with every score.
- **Counters count calls.** The match-stats "50 % lost" counted match calls of waiting requests, not recomputed tokens.
- **TP8 on 1106 is bimodal** (~45k vs ~40k; low runs lose ~11 % device prefix hits): >= 2 runs per arm.
- **Profiler limits on 1106**: 50 / 60-step captures hung or wrote no traces; 20-30 steps work.
- **Machine churn**: preemptions, an NFS quota error that lost a result, a foreign-node start; start only on the pool
  manager's grant.

## Open directions

- EP4 placement replicate (A B A B: `infx1106-tp4-nb-c40-r{1,2}a` vs `...-nb-ep4perm-c40-r{1,2}b`); residual wait
  0.72 ms/step is ~4.5x the uniform-routing floor (per-batch placement would be needed).
- Precision-changing options above (user decision).
- Kernel items without a design: FlyDSL full-layer extend attention (~1.35 PFLOP/s, 27 % of a 16k chunk), the
  full-attention rank skew (0.35-0.8 ms/step, GPU-specific).
- FOOWW first-match `trunc_split` truncation: <= ~7 % of prefill tokens, <= ~2 % e2e upper bound.
- Why TP8 1106 runs are bimodal (out of scope after the reset).
- A structural direction for the remaining +22 % is not identified.

## Feed back

The C40 chapter below records the November 12-13 checkpoint. Across the complete campaign, the C40 base averaged 50,633.6 across four nodes. The local C58 static-EP4 stack averaged 57,571.8. The official no-perm C58 sweep reported 57,685.76 under its own comparison contract. See the indexed follow-ups for latency and the distinct baselines.

## Sources

- Phase-3 pack-up `muse_agentx_opt_20261027.packup_20261112/`: `README.md` (sha256 108ccfef...), `notes.md`
  (b8bacd3e...), `REPRODUCE.md` (cc7c8507...), `environment.md` (42c63e9f...), `results/summary_json.md` (a31193c5...),
  `configs/`, `patches/kf2-epperm-ep4-r1/README.md`, `scripts/server_launch.py`, `SHA256SUMS` (dba524b8...).
- Phase-2 pack-up `muse_agentx_opt_20261027.packup_20261110/README.md` (FOOWW / SDMA / C112 / JRP history); phase-1
  pack-up `muse_agentx_opt_20261027.packup_20261030/README.md` (PR4377 baseline).
- Campaign ledger `working_process.md` (11-10 .. 11-13 entries); `research/phase3_plan.md`;
  `research/infx_4881/WHY_47K.md`; kernel analysis `kf2/tasks/phase3/ANALYSIS.md` §7, §11-15; GEMM notes
  `gemm/tasks/phase3/{TP4_GEMM_MOE,SMALLM_DESIGN,EXTEND_GEMM}.md`, `gemm/tasks/d1qkv/{VERDICT,LDS_REUSE_SCOPE}.md`.
- Large artefacts not copied (paths on the campaign's shared NFS, `<user>` = campaign owner): server logs
  `${SHARED_ARCHIVE}/muse_agentx_opt_20261027/iterations/<tag>/server.log`; profiles
  `${SHARED_ARCHIVE}/muse_agentx_opt_20261027/profiles/{infx1106-tp4-prof-f-v3006p1,infx1106-tp4-prof-f-v3139p3,infx1106-tp4-prof-ep4-v026p1}-traces/`;
  histograms `.../iterations/infx1106-tp4-a4hist-c40-{v026h1,v003h2}/a4hist/*.npz`; VRAM trace
  `.../bringup_v3139/vram.tsv`. sha256 of these were not recorded in the pack; result JSON hashes are in
  `items/result/summary.json`.
