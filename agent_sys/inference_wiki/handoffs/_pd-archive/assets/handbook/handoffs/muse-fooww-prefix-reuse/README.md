# FOOWW: free out-of-window SWA slots so hybrid-SWA prefix hits survive (+5.4 / +5.8 / +6.3 % same-node, Muse TP4 C40)

## Purpose

This node covers one env-only lever for SGLang serving of a **hybrid sliding-window-attention (SWA) model** with the
unified radix cache, chunked prefill and long multi-turn prefix reuse (AgentX):
`SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1` ("FOOWW"). It was measured on Muse Spark Open 816B-A42B
(MXFP4, DFlash draft) on one MI355X node, **colocated (no prefill/decode split)**.

Transferability: **[arch:hybrid-SWA] [layout:colocated]**. The mechanism lives in the SGLang unified radix cache
(`checkpoint_into_tree` / SWA component), so it applies to any SGLang deployment of a model with SWA layers whose
prefix hits need the SWA KV of the last window before the match point. On a PD deployment the same mechanism sits on
the prefill leg (where the radix tree and prefix hits live); re-test there. It does **not** apply to models without
SWA (GLM-5.2 has none).

What was found (own experiments, evidence class `experiment`):

- 1106 image, TP4/EP4 C40 (InferenceX #4881 recipe + `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0`), official 3600 s / 10
  warmups per lane: FOOWW on vs off in three same-node pairs = **+5.4 / +5.8 / +6.3 %**; five FOOWW runs on four
  nodes have mean 50,634 tok/s/GPU (+5.8 % over the published 47,866). It became the phase-3 base.
- Mechanism (prefill / match-stats instrumentation): FOOWW cuts prefilled (new) tokens by ~18 % and full 16k chunks
  by ~34 %, cached tokens per prefilled sequence rise 127k -> 141k, the prefill queue halves (1.2 -> 0.5). Per-kernel
  speed does not change; the saving is fewer tokens recomputed.
- With FOOWW, prefilled tokens/h ~= the unmatched tail of each turn at the first match (19.2M/h vs 19.31M/h): prefill
  is near its floor for this replay; at most ~7 % of prefill tokens (<= ~2 % e2e, upper bound) remain recoverable.
- Phase 2 (1020 image, TP8, C96, 2 warmups/lane): +14.6 % (33,683.3 vs 29,383.9, same node), first config above the
  PR4377 peak.

Takeaway for a new model:
1. If the model has SWA layers and the workload reuses long prefixes, check the effective value of this env in the
   server log first. The Muse launcher hook defaults it to False; upstream Muse AgentX recipes set it to 1.
2. Measure prefilled new tokens/h and full-chunk count per hour from the TP0 scheduler log (`items/code/prefill_stats.py`)
   with and without it. Use per-hour totals, not per-line `#cached-token`.
3. If you instrument prefix matches, count per request (first match / admitting match), not per match call.

## Tree position

- Parent handoff: `case-muse-agentx-colocated` (knowledge map section 2.15).
- Child handoffs: none (leaf).
- Sub-items covered inline: phase-3 same-node pairs, prefill-stats mechanism, kf2 match-stats pair (call vs request
  counting), prefill floor estimate, phase-2 TP8 history (600 s screen + 3600 s pair), SWA host-pool resizes
  (rejected alternative).
- Cross-links (tree edges):
  - `analogue-of -> prefill-kv-capacity`: on GLM-5.2 PD the prefix cache is bounded by the device KV pool; on a
    hybrid-SWA model it is also bounded by the number of retained SWA windows. FOOWW raises that number for free.
  - `related -> hicache`: the host tier stores SWA windows too; host SWA resizes were the less efficient way to the
    same effect (phase 2: host SWA 125 GB +8.9 % on a 600 s screen; host full 165 / SWA 40 GB -11 % at 3600 s).
  - `related -> shape-pd-vs-aggregated`: these numbers are colocated; on PD only the prefill leg sees this lever.

## Propose reason

Layout tags: `layout:aggregated`, `mix`.

Shrinking the SWA pool reduced usable prefix matches even when full KV survived. The experiments tested whether freeing stale slots, keeping more host windows or dropping intermediate checkpoints would reduce recompute.

## How to run

`items/command` (placeholders, not a turnkey launcher). Faithful to what ran:

1. Launch the base server (1106 image, TP4/EP4 on GPUs 0-3, page 128, HiCache 310 GB write_through, SWA ratio 0.2,
   shortest-prefill-first, chunk 16384, pdi 24, stream-interval 20, mem 0.86 with
   `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1`, `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0`, simulated DFlash acceptance
   AL 4.05). Arm B adds only `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1`.
2. Run the AgentX replay client (agentx-harness 1.0.12, `semianalysis_cc_traces_weka_062126`, C40, 3600 s, 10
   warmups per lane, seed 42). Same node, one variable; the phase-3 pairs ran sequentially (off then on, 1-6 h apart),
   not interleaved.
3. Mechanism: `prefill_stats.py` on the TP0 server log of both arms (window = first decode + 10 min .. last decode).
   Optional: mount the behaviour-neutral match-stats overlay (`kf2-swamid-r0` `unified_radix_cache.py` + `swa.py`,
   sha-pinned) with `SGLANG_YIHOU_KF2_MATCH_STATS=50` and summarize `[kf2-match]` lines with `match_stats.py`.

## Result

Metric: InferenceX AgentX `total_tput` per GPU (4 GPUs counted at TP4, 8 at TP8), official mode. Arms differ only by
the FOOWW env [F: config diffs]. All runs use simulated acceptance (AL 4.05) [F: `server_launch.py`, `"simulation": true`].

### Phase 3 (1106 image, TP4/EP4, C40, 3600 s, 10 warmups/lane) — same-node pairs

| node | FOOWW off (tag) | FOOWW on (tag) | delta [A] | TTFT p95 s off -> on |
|---|---|---|---|---|
| node A | 47,995.1 (`infx1106-tp4-c40-o139nr`) | 50,581.5 (`infx1106-tp4-fooww-c40-o139nrf`) | +5.39 % | 3.36 -> 2.85 |
| node B | 47,777.3 (`infx1106-tp4-c40-b06a1`) | 50,560.0 (`infx1106-tp4-fooww-c40-b06f1`) | +5.82 % | 3.19 -> 2.75 |
| node C | 47,478.8 (`infx1106-tp4-ms-nofoow-c40-v026m0`) | 50,485.2 (`infx1106-tp4-ms-foow-c40-v026m1`) | +6.33 % | 3.55 -> 2.98 |

Run order [F working log]: node A off 11-10 21:57Z, on 11-11 04:01Z; node B off 11-11 04:07Z, on 05:24Z; node C
off then on on 11-12. Node C arms carry the match-stats overlay (env-gated counters, no behaviour change by design). FOOWW-on runs on other
nodes (new base, no "off" partner): 50,792.4 / 50,779.2 (node D, `...-nb-c40-v117a1/a2`), 50,454.8 (node E,
`...-nb-c40-v003a3`). Mean of the five non-overlay FOOWW runs 50,634 (+5.8 % vs the published 47,866) [A]; node-to-node
spread 50,455-50,792 (0.7 %) [F REPRODUCE §5]. Status: **kept** (replicated on 3 nodes).

### Mechanism, prefill side (TP0 logs, `prefill_stats.py`, window = first decode + 10 min .. last decode) [F]

| run | new tok/h | cached tok/h | hit | >= 16k batches/h | cached per new-seq | queue mean | running median |
|---|---|---|---|---|---|---|---|
| node A off | 23.73 M | 703.4 M | 0.967 | 1071 | 127.5k | 1.23 | 15 |
| node A on | 19.42 M | 715.7 M | 0.974 | 707 | 141.3k | 0.54 | 14 |
| node B off | 23.83 M | 701.0 M | 0.967 | 1072 | 127.0k | 1.29 | 15 |
| node B on | 19.32 M | 715.6 M | 0.974 | 705 | 141.3k | 0.51 | 14 |

[A]: new tokens -18.2 % / -18.9 %, full chunks -34.0 % / -34.2 %, cached per new-seq +10.8 %. Log-fit wall-time
split (kf2 §1, different run): prefill share 33 % (InferenceX log, no FOOWW) vs 22 % (ours, FOOWW).

### Mechanism, match side (node C pair, kf2-swamid-r0 + `SGLANG_YIHOU_KF2_MATCH_STATS=50`, `match_stats.py`) [F]

Interim windows: m0 (off) 05:57-06:47Z, m1 (on) 07:30-07:52Z.

| bucket | run | n | req tok | matched / req | truncated (split, node_end) | lost tok |
|---|---|---|---|---|---|---|
| all (every match call) | off | 9100 | 1652.8M | 0.723 | 11.4 % (29, 1005) | 367.2M |
| all | on | 3500 | 508.3M | 0.964 | 4.7 % (62, 102) | 1.5M |
| first (first match of a request) | off | 3683 | 600.1M | 0.971 | 1.3 % (29, 18) | 2.4M |
| first | on | 1714 | 249.2M | 0.968 | 4.4 % (62, 13) | 0.7M |

- **The counters count match calls, not requests or tokens recomputed.** A waiting request is re-matched every
  scheduling round, so `all` n is ~2.5x `first`, and a truncated waiting request is counted again each round. The
  large `all` loss in the off arm over-counts; it is not tokens recomputed [F code read: `schedule_policy.py:352`,
  `scheduler.py:4205`].
- At the first match truncation is small in both arms. The compute is spent at the admitting (last) re-match, which
  no bucket isolates; the prefill tables above give its size (-18 % new tokens).
- Consistent with, not proven: without FOOWW the SWA windows of queued requests' prefixes are evicted while they wait
  (node_end dominates `all` in the off arm, 1005 vs 18 at first match; final `swa_dev_free` 133k off vs 212k on).
- Prefill floor (m1 final window 07:30-08:21Z): first-match unmatched 16.1M in 0.84 h = 19.2M/h ~= 19.31M/h prefilled;
  first-match truncation 1.16M = 7.2 % of unmatched -> <= ~7 % of prefill tokens recoverable, <= ~2 % e2e [A, upper bound].

### Phase 2 (1020 image, TP8 + hicoal, C96, 3600 s, 2 warmups/lane, `HSA_ENABLE_SDMA=0`)

| run (same node, interleaved M F F M) | per_gpu | note |
|---|---|---|
| M1 control | 29,383.9 | |
| F1b + FOOWW | 33,683.3 | +14.6 % vs M1 [F] |
| F2 + FOOWW | 33,672.9 | |
| M2 control | 29,053.7 | arm means 33,678.1 vs 29,218.8 = +15.3 % [A] |

600 s screen before it (different node): F1 29,529 vs M1 24,949 (+18.4 %), TTFT p95 7.7 s vs 64.5 s, TP0 prefill new
tokens -38 %, SWA truncation of prefix hits ~0 (19 matches / 0.21M tok vs 121 / 18.6M), AL 4.048 vs 4.047 [F, research
notes]. The phase-2 gain is larger than phase 3; the cause of the difference is not established (image, shape TP8 vs
TP4, C96 vs C40 and SDMA differ).

## Mechanism (evidenced)

Code read of the 1020 image, kf2 (second-hand for this note, code-cited in the source):
- A prefix hit on a hybrid-SWA model is reusable only if the SWA KV of the 2048 tokens before the boundary is on device
  or host (46 of 62 Muse layers are sliding, window 2048).
- With the env False (Muse hook `arg_groups/muse_spark_hook.py:19-25` default), `checkpoint_into_tree`
  (`unified_radix_cache.py:1170-1182`) does not free out-of-window slots before insert and `maybe_evict_swa` frees
  nothing during extend, so each 16k chunk publishes SWA for the whole chunk (16,384 vs 2,048 SWA tokens held per
  chunk, 8x). The SWA pool fills, windows are evicted, prefix matches truncate.
- With it on, the tree keeps one window per chunk end; many more windows fit, and truncation drops.
- The 1106 `unified_radix_cache.py` is unchanged from 1020 per the image diff analysis (kf2 §11.3, DIFF_ANALYSIS §3).
- Upstream: the False default came with PR #44666 (no rationale found); upstream Muse AgentX recipes set "1"; the
  feature is sgl-project/sglang PR #27402. Upstream #36131 (closed) reported a 4-10 % single-stream decode cost with
  the flag on at a 32K shared prefix (other models, TP1 C1), mechanism not isolated [second-hand via kf2 notes].

## Environment

- Hardware: one node, 8x AMD MI355X; phase 3 uses GPUs 0-3 (TP4/EP4), phase 2 all 8 (TP8). No RDMA, no PD.
- Image: phase 3 `${IMAGE}` = `lmsysorg/sglang-rocm:muse-spark-open-mi355-1106@sha256:d231181df079a5b271a0459d024492c84a36caf8cb26ee019abad29e17eea4d2`;
  phase 2 `lmsysorg/sglang-rocm@sha256:7343002d0dc2c1e525c0563f0c5c0377b471f966b3d604343b93a6366c2f7935` (1020).
- Model: `${MODEL_DIR}` Muse Spark Open 816B-A42B MXFP4 (HF main `c7bc74fd...`), `${DRAFT_DIR}` DFlash draft
  (`46c90f41...`), FP8 KV cache, 8 draft tokens, simulated acceptance AL 4.05.
- Benchmark: InferenceX AgentX replay (agentx-harness 1.0.12), official 3600 s.
Details: `items/env/environment.md`.

## Watch out

1. Single-variable pairs only: arms differ by this env alone; other runs on the same image differ by up to 0.7 %
   node-to-node, and TP8 runs on the 1106 image were bimodal (~13 % low outliers that lost device prefix hits).
2. The `[kf2-match]` counters count calls, not requests; "50 % lost" style readings over-count (this was mis-stated
   once in the working log and corrected).
3. `#cached-token` on a prefill log line is the radix hit of that chunk; later chunks of one long prompt probably
   show their own earlier chunks as 0 cached [inference, not verified]. Use per-hour totals, not per-line hit rates.
4. A FOOWW TP4 run that crashed (`o139r1b`, 48,790.4, short window) was a TP4 scratch-allocation crash also seen
   without FOOWW; it is not a FOOWW effect. Use `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0` at TP4 on this image.
5. Do not predict this lever from the SWA-pool usage on prefill log lines. In the TP4 off arm it was <= 9 % (mean
   0.036); a "FOOWW neutral here, no SWA pressure" prediction made from it was refuted by the pairs (+5.4 %).
6. Simulated acceptance (AL 4.05) in every run; no correctness gate was run for FOOWW in these phases (perf phase).
7. The phase-2 vs phase-3 gain sizes (+14.6 % vs +5.8 %) are not comparable: image, shape, concurrency and warmups differ.
More in `items/watchout`.

## Open directions

- Admit-bucket match stats (record truncation only at the admitting match) to prove the "evicted while queued" reading.
- Publish an SWA window at divergence points (`trunc_split`): <= ~2 % e2e upper bound.
- Re-test on the prefill leg of a PD deployment of a hybrid-SWA model.

## Feed back

Keep FOOWW in the tested 1020 and 1106 regimes. The C56 follow-up reopened the concurrency branch. Count real admissions and prefilled tokens because a queued request can enter many match calls. Use the C56 screen as directional evidence.

## Sources

- Phase-3 pack-up `muse_agentx_opt_20261027.packup_20261112`: README (headline), notes.md (Mechanisms: FOOWW),
  REPRODUCE.md §3-5, environment.md, results/summary_json.md, configs/ (pair configs), patches/kf2-swamid-r0/README.md,
  research/fooww_m{0,1}_*_matchstats.txt, scripts/kf2_tools/{prefill_stats,match_stats}.py.
- kf2 phase-3 analysis (`kf2/tasks/phase3/ANALYSIS.md` §1, §11.3, §13).
- Phase-2 pack-up `muse_agentx_opt_20261027.packup_20261110`: README headline, notes.md, results/summary.md,
  research/kf2/SWA-PREFIX.md §2.2, §5-6, research/model_arch/ANALYSIS.md §5-6.
- `research/phase3_plan.md`, `research/infx_4881/WHY_47K.md` (InferenceX recipe: no FOOWW at C40).
Artefact paths and sha256: `items/result/artefacts.md`.
