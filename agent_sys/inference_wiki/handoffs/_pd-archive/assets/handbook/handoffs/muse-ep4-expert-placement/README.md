# Static per-layer EP4 expert placement from expert-hit histograms (Muse Spark, TP4/EP4 C40): EP wait 1.39 -> 0.72 ms/step in-server, e2e 51,003.4 vs 50,485.2 (+1.0 %, one run)

## Purpose

This is the C40 investigation checkpoint. See [Feed back](#feed-back) for the later C56, C58 and release results.

What this node is: a load-balancing lever for expert parallelism (EP) in a MoE decode step. With EP4 each of 4 ranks holds
64 of the 256 routed experts of a layer. When the per-layer routing is skewed (some experts are hot for this workload),
one rank's MoE takes longer and the fused finalize + all-reduce that follows spins until the slowest rank is done. The
lever measures which experts are hit (a histogram logger in the MoE kernel wrapper), fits a static per-layer
permutation offline (which rank and slot holds which logical expert), and applies it at load time plus one
`topk_ids = perm[topk_ids]` remap after routing. The math is unchanged; only placement changes.

Measured on Muse Spark 816B-A42B MXFP4 + DFlash, one MI355X node, colocated TP4/EP4 on GPUs 0-3, AgentX closed loop C40,
image 1106 (new base = InferenceX #4881 recipe + `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0` + FOOWW), 2026-11-12:

- model (held-out half of one histogram run): imbalance wait 1.42 -> 0.80 ms per verify step;
- transfer (perm fitted on run h1, evaluated on run h2 on another node): 1.29 -> 0.78 ms/step, ~80 % of h2's self-fit gain;
- in-server profile: per-layer expert-time rank spread (median) 43.9 -> 23.2 us, wait 1.39 -> 0.72 ms/step;
- e2e (official 3600 s): 51,003.4 vs same-node 50,485.2 per-GPU total tok/s (+1.0 %), **one run, replicate pending**.

Status: **open (provisional keep)**. The mechanism is confirmed in-server; the e2e gain is one run inside the noise band.

Transferability: method **[arch:MoE+EP] [agnostic to PD vs colocated]**; numbers and the perm file **[specific]** (Muse
Spark 1106 image, this workload, TP4/EP4, `[layout:colocated]`). On a PD deployment the same mechanism applies to any EP
leg (decode EP and prefill EP); re-measure the wait on that leg.

Takeaway for a new model:
1. First measure whether EP imbalance costs anything: per-layer expert-kernel time per rank from a multi-rank trace
   (max - mean summed over layers = wait per step) and the finalize / all-reduce time per rank vs its deficit to the
   slowest rank. Here the wait was 1.39 ms of a 42.62 ms verify step (~3 %), the upper bound of this lever.
2. Then decide whether it is placement-fixable: compare the histogram imbalance with a uniform-routing floor at the same
   row counts. Here 1.42 ms vs 0.16 ms floor -> mostly persistent hot experts -> a static perm can help. If the measured
   imbalance is near the floor, it is batch-random and a static perm will not help.
3. Fit on older data and evaluate on newer data, and on a second run on another node, before any e2e.
4. Expect micro-to-e2e conversion well below 1: modelled -0.63 ms/step (~2 % of step) gave +1.0 % e2e; the phase-2 EP8
   version predicted ~3 % and measured +1.1 % (bundled with another change).

## Tree position

- Parent: `case-muse-agentx-colocated` (colocated Muse Spark contrast case, knowledge map section 2.15); exercised in
  its phase 3 (1106 TP4) and part of its best-stack composition (pending replicate).
- Cross-links:
  - `related -> muse-tp4-decode-step-anatomy`: the TP4 C40 step breakdown where the ~1.4 ms EP wait inside the
    all-reduce was found.
  - `analogue-of -> decode-step-anatomy`: the PD decode-leg step anatomy; EP wait shows up there as collective time too.
  - `related -> sweep-tp4-ep4-dpa`: same TP4/EP4 shape on a GLM-5.2 decode leg (EP dimension, not placement).
- No children. Inline: none.

## Propose reason

Layout tags: `layout:aggregated`, `mix`.

Rank timelines attributed part of collective latency to repeated hot expert imbalance. Fit a static assignment on one histogram interval and measure the held-out prediction, then verify end-to-end benefit.

## How to run

Full command set: `items/command` (placeholders; faithful to what ran; not a turnkey launcher). Procedure:

1. **Histogram data run (unscored, 900 s screen).** New base + overlay `kf2-a4hist-1106`: one file
   (`mxfp4_compact_a4_moe.py`, additions only, `items/code/a4hist-vs-1106.diff`) mounted read-only over the image path
   `/sgl-workspace/sglang/python/sglang/kernels/ops/moe/mxfp4_compact_a4_moe.py`, env
   `SGLANG_YIHOU_KF2_A4_HIST=<dir inside the container>` (dump period `SGLANG_YIHOU_KF2_A4_HIST_PERIOD`, default 40 s).
   It keeps a graph-capturable device ring (last 1024 calls x 256 experts per MXFP4 layer, 33.5 MB/GPU) of routed-row
   counts for every compact-A4 (verify, rows <= 512) call; global rank 0 dumps `a4hist_rank0_<unix time>.npz`.
   Engagement line: `[kf2-a4hist] active: dir=... ring=1024 period=40s`. Ran twice: h1 (37 dumps) and h2 on another node
   (39 dumps). Logger cost was not measured in a server, so the run is data only.
   Note: SGLang's `--expert-distribution-recorder-mode` records nothing for this model (no hooks in the Muse model code).
2. **Offline fit / evaluate (CPU only).** `python3 ep4_analyze.py <dump_dir> <out_dir> --skip 300 --fit 0.5`
   (`items/code/ep4_analyze.py`): merges dumps by call index, drops the first 300 calls per layer (capture/warm-up),
   fits per layer on the older half with LPT (experts by decreasing mean compact-A4 blocks, each to the least-loaded rank
   with a free slot, 64 slots per rank), evaluates on the newer half. Time model: blocks = ceil(routes / BM)
   (BM 16 below 384 rows, else 32), 4.3 us per block, step waits for the slowest rank. Output `ep4_balance.json` and
   `perm_ep4.json` (`{"<model layer>": [physical id of logical expert e]}`, physical = ep_rank * 64 + slot, layers 1..60).
   Transfer check: `--perm <perm from run h1>` on run h2's dumps.
3. **Apply.** Overlay `kf2-epperm-ep4-r1` (`items/code/epperm-ep4-vs-1106.diff`): the model file
   `/sgl-workspace/sglang/python/sglang/srt/rocm_muse_spark/model.py` with (a) the stacked-expert loader taking rows by the
   inverse permutation and the per-expert loader mapping `expert_id -> perm[expert_id]`, (b) `topk_ids = perm[topk_ids]`
   (one `index_select`) right after `route()` in the MoE forward, before SP gathers / finalize-AR / compact A4 / a4w4.
   Switch: `SGLANG_YIHOU_KF2_EP_PERM=<perm json in the container>`; unset = image behaviour. Engagement lines (WARNING):
   `[kf2-ep-perm] loaded <path>: 60 permuted layers` and per rank `[kf2-ep-perm] -> KF2 ep_rank=<r> first permuted layer=1
   experts/rank=64`. Count them on all ranks before scoring.
4. **Offline correctness gate (one GPU emulating 4 EP ranks):** per-(token, slot) expert rows bitwise equal identity vs
   permuted placement, eager and CUDA-graph replay (M 112 and 208, layers 23 and 43); finalized and summed over ranks:
   rel max diff 3.1e-3..4.0e-3 (tolerance-level, because which rank sums which slots changes). Passed (ALL_OK).
5. **In-server mechanism check.** Bounded profile at the served shape (20 steps; 50/60-step captures hung on this image),
   4 rank traces, `python3 ep_trace_cmp.py <identity_dir> <perm_dir>` (`items/code/ep_trace_cmp.py`): per-layer
   `_expert_a4` spread, sum of (max - mean), `muse_finalize_allreduce` median per rank, VERIFY window median.
6. **e2e A/B.** Same-node pair, official 3600 s, 10 warmups/lane, base vs base + perm. Decision needs an interleaved
   replicate (A B A B); only one B run exists.

## Result

All runs 2026-11-12, TP4/EP4 on GPUs 0-3 of one MI355X x8 node, simulated DFlash acceptance (AL 4.05).

Offline model (`ep4_analyze.py`; 60 MXFP4 layers; h1: 20,620 verify calls per layer after the first 300, fit 10,310 /
eval 10,310; median 144 rows per call) [model on first-hand histograms]:

| per verify step, sum over 60 layers | identity (image) placement | fitted static placement |
|---|---|---|
| slowest-rank expert time (h1, eval half) | 12.51 ms | 11.88 ms |
| imbalance wait = slowest - mean (h1, eval half) | 1.42 ms | 0.80 ms (recorded as ~-0.63 ms) |
| uniform-routing floor, same row counts (h1) | 0.16 ms | |
| h2 (other node, all calls), h1-fitted perm | 1.29 ms | 0.78 ms (-0.51 ms) |
| h2 self-fit reference (older half -> newer half) | 1.42 ms | 0.80 ms (-0.63 ms) |

Transfer across runs/nodes: -0.51 / -0.63 = ~80 % of the self-fit gain. Largest per-layer gains (h1): layers 43, 27, 23,
60, 13 (37-49 us -> 13-14 us). The identity wait from histograms (1.42 ms) matches the trace-measured 1.39 ms (different
run and node).

In-server profile, identity = base trace (19 VERIFY steps at bs 26, node B) vs perm = e1 config trace (16 VERIFY at bs
24-26, node A):

| metric | identity | EP4 perm | model prediction |
|---|---|---|---|
| per-layer `_expert_a4` spread max - min, median | 43.9 us | **23.2 us** | ~25 us |
| sum over layers of (max - mean), per step | 1.39 ms | **0.72 ms** | 0.80 ms |
| sum over layers of mean expert time | 12.39 ms | 12.51 ms | unchanged |
| `muse_finalize_allreduce` median TP0/1/2/3 | 43.2/45.1/39.8/38.5 us | 33.7/32.6/33.5/35.2 us | ~24 us floor (micro 22.3 us at 208 rows) |
| finalize-AR per step (TP0) | 2.88 ms | 2.13 ms | |
| VERIFY window median | 42.62 ms | 41.61 ms | not a clean A/B (node, bs mix) |

The perm halves the cross-rank spread and removes ~0.67 ms/step of wait; total expert work is unchanged. Residual
0.72 ms is ~4.5x the uniform floor (would need per-batch placement).

e2e, official 3600 s, 10 warmups/lane, per-GPU total tok/s (machine-readable: `items/result/runs.csv`):

| run | config | per_gpu | TTFT p50 / p95 s | ITL mean ms | requests profiled | qps mean |
|---|---|---|---|---|---|---|
| m1 (A) | new base (+ behaviour-neutral match-stats overlay) | 50,485.2 | 1.30 / 2.98 | 9.96 | 4,716 | 1.30285 |
| e1 (B) | new base + EP4 perm | **51,003.4** | 1.28 / 2.78 | 9.73 | 4,756 | 1.31645 |
| delta | | **+1.0 %** | | -2.3 % | | +1.0 % |

vs new-base mean 50,634 (5 runs on 4 nodes, 50,454.8..50,792.4): +0.7 %. Node-to-node spread of the new base: 0.7 %.
Log-based clean decode-step bins m1 vs e1 (`stepbins.py`, running 1-8/9-12/13-16/17-20): 21.11/26.19/30.82/35.57 vs
21.76/26.50/30.42/35.05 ms, within +-0.6 ms with mixed signs: inconclusive.

History: the phase-2 EP8 version (`kf2-epperm-r0`, TP8 C96, 1020 image) scored 39,155 vs 38,724 tok/s/chip (+1.1 %, one
run, predicted ~3 %), bundled with a GEMM config change in the same rung, so its own effect is not separated.

Replicate: a 4-run interleaved pair (`r1a, r1b, r2a, r2b`) is staged; the first run (r1a) was interrupted on 2026-11-13
for another priority and is not a result.

## Environment

| Item | Value |
|---|---|
| Hardware | 1 node, 8 x AMD Instinct MI355X; server on GPUs 0-3 (`HIP_VISIBLE_DEVICES=0,1,2,3`); per-GPU throughput = total / 4 |
| Image | `${IMAGE}` = `lmsysorg/sglang-rocm:muse-spark-open-mi355-1106@sha256:d231181df079a5b271a0459d024492c84a36caf8cb26ee019abad29e17eea4d2` |
| Model | `${MODEL_DIR}` = Muse Spark 816B-A42B MXFP4, HF revision `c7bc74fd64371315a091bc15f9723882eead0dc1`; DFlash draft `${DRAFT_DIR}` revision `46c90f412549c472941a68382d91a99e5e6372a0` |
| Shape | colocated, TP4 / EP4, 256 routed experts, 64 per rank; MXFP4 MoE layers 1..60 (BF16 layers 0 and 61 untouched) |
| Server args | page 128, hicache 310, swa-full-tokens-ratio 0.2, shortest-prefill-first, max-running 80, cuda-graph-max-bs-decode 80, chunked-prefill 16384, prefill-decode-interval 24, stream-interval 20, mem-fraction 0.86 |
| Env (new base) | `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1`, `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0`, `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1`, `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` |
| Acceptance | simulated: `SGLANG_SIMULATE_ACC_LEN=4.05`, `SGLANG_SIMULATE_ACC_METHOD=match-expected`, `SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token` |
| Benchmark | InferenceX AgentX replay (dataset `semianalysisai/cc-traces-weka-062126`), closed loop C40, official 3600 s, 10 warmups/lane |

Details: `items/env/environment.md`.

## Watch out

- **One e2e run.** +1.0 % is inside the node-to-node spread (0.7 %) plus run noise; keep only after an interleaved
  same-node replicate. The A run also carried a behaviour-neutral diagnostic overlay that the B run did not.
- **Simulated acceptance.** Histograms, fit and scores were all made with forced acceptance (AL 4.05). Which tokens the
  model processes, and so which experts are hot, may differ under real acceptance; re-collect histograms then.
- **The perm is workload-specific.** Fitted on one replay; it transferred to a second run of the same workload (~80 %).
  A different dataset, ISL mix or model revision needs new histograms.
- **Numerics are tolerance-level, not bitwise** (rank-local partial sums regroup before the all-reduce).
- **Placement only changes wait, not work.** Mean expert time is unchanged (12.39 vs 12.51 ms); the ceiling is the
  measured wait (~1.4 ms/step here).
- **Trace comparison is cross-node.** Identity and perm traces come from different nodes, times and batch mixes; use the
  per-layer spread metrics, not the VERIFY-window difference.
- **Engagement must be proven from the live process** (60 permuted layers, 4 rank lines); the loader silently keeps
  identity for any layer absent from the json.

## Open directions

- Interleaved replicate (A B A B, same node, 3600 s) is the deciding run.
- Prefill also uses EP4; the prefill MoE reduce-scatter waits for the slowest rank, so the perm may help prefill too
  (not measured).
- Residual wait 0.72 ms (~4.5x the uniform floor): per-batch / dynamic placement or replication of hot experts (EPLB
  style) would be the next step; at most the residual 0.72 ms/step (an earlier TP8 estimate priced EPLB at <= 0.4 ms);
  not built.
- Re-fit under real acceptance once a correctness-preserving run mode is in use.

## Feed back

The C40 +1.0% result remained a single result; the later same-node replicate was −0.14%. C56 gave +1.44% in a two-vs-two test. C58 gave +0.46% in one pair. The online placement port lost 4.2% with one separate hang. The final public-image sweep omitted the permutation. Histogram method transfers only after checking routing and reduction semantics.

## Sources

- Phase-3 pack-up (2026-11-12): README (headline table), notes (mechanisms, open questions), REPRODUCE (section 3-4),
  environment (pins, external artefact paths), `results/summary_json.md`, `configs/` (e1, m1, h1, h2, p1, r1a/r1b),
  `patches/kf2-a4hist-1106/README.md`, `patches/kf2-epperm-ep4-r1/README.md`, `scripts/server_launch.py` (simulation env).
- Kernel-analysis notes for phase 3 (`kf2/tasks/phase3/ANALYSIS.md`), sections 12 (all-reduce micro, EP imbalance in the
  trace) and 14 (placement fit, transfer, e2e, in-server check).
- Phase-3 plan (item 0) and the campaign working-process log (2026-11-12 entries for h1, h2, e1, p1; 2026-11-13 replicate
  status).
- Phase-2 pack-up (2026-11-03) notes: EP8 `kf2-epperm-r0` result and the micro-to-e2e conversion lesson.

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/a4hist-vs-1106.diff` (unreleased historical overlay, diff or raw log).
- `items/code/epperm-ep4-vs-1106.diff` (unreleased historical overlay, diff or raw log).
