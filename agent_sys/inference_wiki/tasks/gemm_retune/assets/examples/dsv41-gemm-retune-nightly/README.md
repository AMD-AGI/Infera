# DSv4.1-Flash PD decode GEMM retune on SGLang 1.0 nightly (aiter Triton MXFP8 W32X32 tiles, MI355X): no step gain, REJECTED

**Tags** `scope:di` `goal:max-tput` `kind:handoff` `stage:d` `bottleneck:kernel` `method:gemm-tuning` `model:deepseek-v4-1-flash` `engine:sglang` `hardware:mi355x` `evidence:historical`

**Source** Infera Knowledge handoff `dsv41-gemm-retune-nightly` (release proposal, pending source review). This public extract preserves selected artifacts of the recorded run.

The extract retains the input census, tuned table payloads and digests, repeat A/B measurements, and shipped-to-best kernel comparisons. The captured tool3 result rejected adoption. The external tuned-image build, raw trace corpus and historical runner are separate dependencies. Rerun the public task against the exact shipped lookup path in your image.

Status: **rejected**. This handoff records a negative result. It is still usable: it says where the tuning surface is
for this model and image, which shapes were tried, and why tile tuning is not the lever here.

## Purpose

What was tuned: aiter's Triton tile configs (JSON family `GEMM-AFP8WFP8_A32_W32X32`) for the dense MXFP8 GEMMs of the
DeepSeek-V4.1-Flash PD **decode** step. Engine: SGLang 1.0 nightly, D engine TP4 DPA4 EP4, DSPARK block 5. The tiles were
tuned at the exact decode Ms of the two medium-concurrency bins (B/rank 1-20 and 21-40; verify M = 6*bs, draft M = 5*bs).
This was step 3 of the mission "Tune GEMM configs; compare before/after" (DSv4.1 decode kernel optimisation, 2026-12-02).

Why: the prep analysis (`items/result/inputs/GEMM_TUNE_LIST.v2.md` sec. 1, code read) found that on this image the dense
MXFP8 GEMMs take their tile from the W32X32 JSON family. The tile is looked up by bucketed `M_LEQ_*`. The group32 CSV row
is inert. The affected GEMMs are wqkv_a, wq_b, wo_b, shared expert gate_up/down, Engram wkv, indexer wq_b and the draft
projections. The draft wq_a (N=1280, K=5120) has no file and runs `DEFAULT.json` at every M. Dense FP8 GEMM is about 13%
of the decode step (part 1 HOT_OPS).

Spec and bars, quoted from the source:
- Mission (user), `spec/mission.md` line 45: "Target 2x per op inside the shape range". Lines 14-15:
  "TARGET (user 2026-12-03): decode step -30%+ ...".
- Local decision rule used in the run (`results/local/vs_before.md` header, per part 2 README): "a tile win counts if
  >= 1.1x vs the shipped tile; otherwise the op goes to KernelForge (KF)".
- KB hand-off bar (memory, 11-27): a per-op gain < 1.5x is not sent to an e2e A/B.

Takeaway: the retune gave **no decode step gain**. The shipped tiles are already within 0.94-1.09x of the reduced-space
best for the main verify GEMMs. The only clear tile win is the draft wq_a at 1.46-2.34x, and it is under 0.1% of the
step. The tool3 step changed by -0.05% to -0.47% at B8-B32 (2 passes per arm; see the noise note under Result: at B16
and B32 the tuned arm was faster in both passes, by less than 0.5%). At B40 the step was +1.03% slower in both passes. The package was rejected. The decision recorded in mission.md at 2026-12-02 18:35Z: dense
FP8 GEMMs go to KernelForge, and the shipped tiles are kept.

Transferability: same image and aiter commit 581579ab, same model and D layout, gfx950. The verdict is conditional on the
reduced search space (BLOCK_M <= 64, BLOCK_N <= 64; see Watch out).

**Full kit:** infera commit `626535bab` (`626535bab27ca4731e172acaeef88d2de9610e21`, internal dev branch), path
`${OWNER_DIR}/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261204`. This handoff is from `parts/2_gemm_tune`.
That commit is a slim subset: files > 1 MiB, `.tgz` files and large result files are not in git. The full packup
(101 MB) has two copies: the local worktree
`${HOME_REPO}/${OWNER_DIR}/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261204/`
and cluster A NFS `${NFS_ROOT}/dsv41_decode_kf/packup_backup_20261204/dsv41_decode_kf_20261202.packup_20261204/`
(per `GIT_SLIM.md`).

## How to run

`items/command` is the ordered script, copied from part 2 `REPRODUCE.md`. It runs the script copies in
`items/code/scripts/` and requires the variables of the Environment section (no site default is baked in; it refuses to
start if one is unset, and checks that `${NODE_SCRATCH}` contains `${OWNER_TAG}`). The copies differ from the kit only in
that node/NFS paths, the image tag and the owner tag in container names are replaced by those variables, and each copy
starts with a guard line that aborts on an unset variable. It is still not turnkey: the NFS staging of `prep/`,
`space_dsv41.py.patch`, `t3_env.sh` and `run_grid_t3.sh` (kit `REPRODUCE.md` sec. 0) and the tool3 kit build are manual
prerequisites. The patches with their notes are in `items/code/patches/`, the part docs in `items/code/kit_docs/`.

| step | what | command | value read |
|---|---|---|---|
| harvest / analysis | Code read of the lookup chain; shape list with simulated lookup (CPU) | `scripts/prep/gemm_lookup_sim.py`, `gen_tune_inputs.py` | 605 rows in `gemm_shapes.csv`. Per the retune's nightly D log (`GEMM_TUNE_LIST.v2.md` finding 3, re-counted in `REVIEW_gemm.md`), the only `not found tuned config` lines are 204 lines, all N:1280 K:5120, at 51 distinct M, each a multiple of 5 (first-hand); reading them as the 51 draft graph sizes (M = 5*bs) x 4 ranks is an inference: the lines carry no rank tag, and the draft attribution rests on the M = 5*bs pattern plus the code read of finding 3 (same reasoning and caveat as the r6 AKLR-arm logs in the Follow-up section, which are different logs); 0 bf16 misses; 0 BMM misses. The Triton JSON lookup prints no log line. |
| setup | Writable copies of the family dir and `kernels.py`; W32X32 registration; exact decode M bounds | `g0_setup.sh`, `g0b.sh` | containers `${OWNER_TAG}-dsv41-gemmtune` (GPUs 0-3) |
| before-table | Shipped tile time per (N,K,M), `verify_configs.py`, 4 lanes | `g1_before.sh` | `before.lane{0..3}.txt` (8 shapes x 21 Ms) |
| reduced space | `space_dsv41.py.patch` mounted `:ro`; second container (GPUs 4-7); probe wo_b M144 | `g2_ctr2.sh` | the patch check: wo_b M144 24.58 us (sweep) vs 24.77 us (verify) |
| tune | two sweep drivers, then a re-plan with priority Ms (verify 240..48, draft 200..40) | `g3_sweep1.sh`, `g3_sweep2.sh`, `g3_relaunch.sh` | `sweep2_*.log`, 57 `final_rounds/*.final.jsonl` |
| check + mount + verify | freeze `tri_w32x32_final` + sha256; mount `:ro` in `${OWNER_TAG}-dsv41-inproc-tuned` | `g4_ab.sh` (head) | in-container sha256 of `N=5120-K=8192.json` == `tri_w32x32_final.sha256` (54b8e171...) |
| A/B | tool3, B in {8,16,32,40}, L=131072, PROF=0, order A B then B A; profiled B8/B32 | `g4_ab.sh`, `g5_after_ab.sh` | `ab_step_ms_p50.csv` (below) |

Missing generators (gap, quoted from REPRODUCE.md sec. 7): the reduction scripts for `ab_table.md`, `sweep_table.md` and
`vs_before.md` were not saved. The `kernel_table.py` invocation was not logged.

## Result

Census (code read + D log, `GEMM_TUNE_LIST.v2.md`):

| table / path | misses in the D log | note |
|---|---|---|
| group32 CSV (dense MXFP8) | 204 lines, all N:1280 K:5120 (first-hand); "draft wq_a" and "x 4 ranks" are inferences (harvest row above) | the CSV is inert; the tile comes from the W32X32 JSON (finding 1) |
| Triton JSON W32X32 | no log line exists | bucketed `M_LEQ_*`; only M in {48, 80, 96, 144, 160, 192, 240} are exact bounds |
| bf16 tgemm | 0 | all A16 shapes hit padded rows |
| mxscale BMM (wo_a) | 0 | exact rows only at M 48, 96, 144, 192, 240 |
| draft fused-MoE | `no tuned FlyDSL config ... heuristic FlyDSL fallback` at padded tokens 32..8192 | adjacent, not tuned here |

Tuned family composition (`items/result/tuned/tri_w32x32_final/`, 20 JSONs; tuned vs shipped from the before-table,
`tuned_vs_shipped_tile.csv`, 57 shape-Ms):

| N x K | GEMM | Ms swept | shipped us | tuned us | best/shipped |
|---|---|---|---|---|---|
| 1280x5120 | draft wq_a (no shipped file, DEFAULT) | 40-200 (9) | 14.36-15.99 | 6.14-10.41 | **1.46-2.34x** |
| 1792x5120 | wqkv_a | 48-240 (9) | 7.06-11.79 | 6.91-11.74 | 0.99-1.02x |
| 32768x1280 | wq_b | 48-240 (9) | 10.41-21.82 | 10.47-21.96 | 0.94-1.07x |
| 4608x5120 | shared gate_up | 6-240 (11) | 7.76-22.30 | 7.27-21.00 | 1.00-1.09x |
| 5120x2304 | shared down | 48-240 (9) | 6.74-11.81 | 6.74-11.83 | 1.00-1.03x (1.15x at M96) |
| 5120x8192 | wo_b | 6-240 (10) | 10.51-33.49 | 9.90-31.88 | 0.99-1.08x (1.11x at M144/156) |

Role name of 1280x5120: "draft wq_a" is the retune kit's label; a later note (`gemm_to_aklr.md`, "Answer" item 5 and
evidence E2; summarised in this README's Follow-up section) calls the same (N,K) the DSpark draft stacked wkv GEMM. That
mapping is not first-hand: E2 reads the stacked-wkv call site but does not tie it to n1280_k5120, and the #511 PR body
says which layer each uncovered (N,K) is was "not determined". Not reconciled; the (N,K) is the reliable identifier.

A/B, tool3 in-process decode step p50 (ms), L=131072, OSL 256, one node (node A, GPUs 0-3), 2 passes per arm
(`ab_step_ms_p50.csv`):

| B/rank | A (shipped) pass1 / pass2 | B (tuned) pass1 / pass2 | A mean | B mean | delta | status |
|---|---|---|---|---|---|---|
| 8 | 21.07 / 21.25 | 21.14 / 21.16 | 21.16 | 21.15 | -0.05% | neutral |
| 16 | 25.64 / 25.70 | 25.60 / 25.56 | 25.67 | 25.58 | -0.35% | < 0.5%, B faster in both passes |
| 32 | 33.30 / 33.27 | 32.99 / 33.26 | 33.28 | 33.13 | -0.47% | < 0.5%, B faster in both passes |
| 40 | 37.14 / 37.34 | 37.64 / 37.60 | 37.24 | 37.62 | **+1.03%** | slower in both passes |

Noise (2 passes per arm, pass-to-pass spread = |pass1 - pass2| / mean, recomputed from `ab_step_ms_p50.csv`):

| B/rank | A spread | B spread | pass ranges overlap? | delta |
|---|---|---|---|---|
| 8 | 0.85% | 0.09% | yes | -0.05% |
| 16 | 0.23% | 0.16% | no (B faster in both passes) | -0.35% |
| 32 | 0.09% | 0.82% | no (B faster in both passes, by 0.01 ms at the closest pair) | -0.47% |
| 40 | 0.54% | 0.11% | no (B slower in both passes) | +1.03% |

The source (RESULT.orig.md) called B8-B32 "inside the noise" using the A spread range across all B (0.1-0.9%), not the
spread at each B. Per point that holds only at B8. At B16 the delta exceeds both arms' own spread; at B32 it exceeds the
A spread and is inside only the B arm's spread (0.82%). With 2 passes per arm no significance test was run, so B16/B32
are recorded as small (< 0.5%) gains of unestablished significance. The verdict (rejected) does not change: every bar
below is missed by far, and B40 is slower in both passes. In-model, the
dense FP8 family went 4.43 -> 4.36 ms/step at B32 (profiled A/B, per RESULT.orig.md; not re-derived here). Profile pickup
check: the draft GEMM changed from the default BLOCK_16x32x256 to the tuned BLOCK_64x32x256 in the after arm.

Against the bars:
- 2x per op: **fail**. The main verify GEMMs reached 0.94-1.15x. The draft wq_a reached 2.34x only at M40 (1.46x at M200),
  and it is under 0.1% of the step.
- Decode step -30%: **fail**. The best change was -0.47% (B32); B40 was +1.03%.
- 1.1x local rule: met only at wo_b M144/156, shared down M96 and the draft wq_a.
- 1.5x KB hand-off bar: only the draft wq_a passes; it was not sent to a serving e2e.
- gemm_retune task bar 4 (serving e2e A/B with qps / TPOT): **not met**. Only the tool3 offline A/B ran. Status is
  `rejected`, as the task readme allows when the analysis settles it.

## Follow-up after the retune: GEMM progress over time and the AKLR route (2026-12-02 -> 12-05)

Added 2026-12-06. Not part of the retune evidence above; it records what happened to the same dense MXFP8 GEMMs after the
retune was rejected. Sources (full kit, infera commit `cd9439778`, internal dev branch, path
`${OWNER_DIR}/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261205`; "04" = the 12-04 kit at `626535bab`;
"06" = the 12-06 kit `...packup_20261206` at `44084a898`):
Forge numbers from 04 `parts/3_forge_r1/results/remeasure_final/FINAL.log`, 04 `parts/4_forge_r2/results/final_remeasure_r2.csv`,
`parts/14_forge_r3_final/README.md` and `parts/14_forge_r3_final/results/per_op_final_r3.md`; the 12-04 leave-one-out from
04 `parts/5_overlay5_ab/results/r5_summary.md`; the 12-05 round-3 A/B from 06 `parts/16_r3_tool3_openai/README.md`;
AKLR numbers from `parts/13_aklr_closing/README.md` sec. 2b/2c/2d/4, `parts/13_aklr_closing/patches/gemm/porting/PR_BODY.gh.md`,
`parts/13_aklr_closing/reviews/REVIEW_r3.md` and `research_q20261205/gemm_to_aklr.md` (its "Verifier corrections" section
overrides its body).

### GEMM progress, dated

Per-op speedup = Forge sealed re-measure vs the production kernel of the same image (aiter 581579ab), cumulative, bin S
(B/rank 1-20) / bin M (21-40), min case in brackets, and Forge's noise figure for the same re-measure (r1, r3: the "noise" field on the Forge compare
line, FINAL.log / per_op_final_r3.md; r2: the `noise_floor` column of final_remeasure_r2.csv). AKLR
validate = `aklr validate audit,bench` of the GEMM PR on the 0.5.23 image (8 GPUs), candidate vs the contract baseline
plain aiter `gemm_a8w8_blockscale(isBpreshuffled=False)`.

**Rows run on different nodes, images, AKLR main bases and workload sets; consecutive rows are not like-for-like unless
the node column matches.** Node labels: A = the node of this retune; F = Forge campaign node(s) (round 3 on a node
distinct from N1-N4; rounds 1-2 not restated here); N1, N2 = two different nodes used for AKLR; N3 = the 12-04 tool3
node; N4 = a node of another cluster (12-05). Whether A or the round 1-2 Forge node equals any N is not recorded here.
No cross-node noise was measured.

| date (UTC) | step | node / image | kernel / head / AKLR base | measure | value |
|---|---|---|---|---|---|
| 12-02 | Triton W32X32 tile retune (this handoff) | A / nightly | tuned JSON family | tool3 decode step, B8/16/32/40 | -0.05 / -0.35 / -0.47 / +1.03% -> rejected |
| 12-03 | Forge round 1 | F / nightly | 264bf67 | per-op S / M; Forge noise field | 1.052x (0.936) / 1.090x (0.994); noise 1.3368 |
| 12-03 | Forge round 2 | F / nightly | 950c607 | per-op S / M; Forge noise field | 1.145x (1.001) / 1.166x (0.997); noise 1.338 |
| 12-04 | tool3 leave-one-out, 6-op r2-heads overlay, B32 L128k | N3 / nightly | 950c607 | step ms saved by GEMM = LOO - X (LOO 1 run, X 2 runs; non-additive) | 0.561 ms (32.036 - 31.475; 1.68% of A 33.373) |
| 12-04 | Forge round 3 | F / nightly | 02f7f9d | per-op S / M; Forge noise field | 1.169x (1.003) / 1.182x (0.996), +2.1% / +1.4% vs r2; noise 1.3847 |
| 12-04 15:22Z | AKLR validate, old PR heads | N1 / 0.5.23 | merge c5d8d2ae on main 43c6b8b4; pre-round-3 kernels; 73 workloads | passed / workloads, min / median / max | 66/73, 1.00 / 1.20 / 1.73 |
| 12-05 03:53Z | AKLR validate, same old PR heads (rid 4) | N2 / 0.5.23 | c5d8d2ae (report says main 43c6b8b4); 73 workloads | passed / workloads, min / median / max | 68/73, 0.99 / 1.21 / 1.73 |
| 12-05 04:55Z | AKLR validate, new PR heads incl. #511 600448ee5 (rid 6) | N2 / 0.5.23 | merge 648f7597 on main 13fecdce; r3 kernels; 118 workloads (+47 draft rows, 5 x batch) | passed / workloads, min / median / max | 112/118, 0.91 / 1.22 / 1.75 |
| 12-05 04:55Z | same run (rid 6), per schema geomean | N2 / 0.5.23 | as above | wqkv_a / wq_b / gate_up / down / wo_b | 1.130 / 1.193 / 1.134 / 1.340 / 1.161 |
| 12-04 -> 12-05 | AKLR serving on D, c320 2P1D, "on" arm | r3: N1; r5, r6: N2 / 0.5.23 | r3: old heads, main 43c6b8b4; r5: old heads (merge c5d8d2ae, no #515); r6: new heads, main 13fecdce (with #515) | GEMM points served (distinct points x 4 DP ranks) | r3 264, r5 272 (n1792_k5120 only), **r6 0** (0 fallback) |
| 12-05 | tool3 A/B, round-3 heads, X = 6 overlays (moe, indexer, smla, mhc, gemm 02f7f9d, top-k) vs A = native | N4 / nightly | 02f7f9d inside X | decode step delta B8 / B32 / B40 (runs per arm 1 / 2 / 1) | -8.48% / -7.01% / -7.20% (all 6 ops; no GEMM share) |

Reading the AKLR validate rows: the like-for-like reference for the 12-05 kernel change is rid 4 vs rid 6 (same node N2).
That pair still changes AKLR main (43c6b8b4 -> 13fecdce) and the workload set (73 -> 118), so its min / median moves are
not a pure kernel effect. The 12-04 row is a different node (N1) with the same heads as rid 4 (66/73 vs 68/73).

Reading the serving row: r3 -> r5 is cross-node (N1 -> N2). r5 -> r6 is same-node but changes the PR heads (old -> new,
incl. 600448ee5) and AKLR main (to 13fecdce, which contains #515) together, so the pair alone does not isolate #515. The
#515 attribution below rests on the code read, not on this pair.

Forge noise figure: every GEMM per-op speedup above (1.05-1.18x) is below Forge's noise figure for the same re-measure
(1.3368 r1 and 1.3847 r3, the "noise" field on the compare line; 1.338 r2, the `noise_floor` CSV column).
How Forge computes that figure was not checked for this handoff, so whether these GEMM
gains exceed the measurement's own noise is not established; read them as unresolved, not as settled gains.

No GEMM-specific decode-step number exists after the 12-04 leave-one-out: the 12-05 round-3 run (N4) has a LOO only for
the indexer and top-k (06 part 16 sec. 2b). The 0.561 ms row (round-2 heads, single LOO run, node N3) is therefore the
latest GEMM step-level figure, not a round-3 one.

Bars: no GEMM head reached 1.5x (KB hand-off bar) or 2x (mission). The e2e share of Forge GEMM inside the full-overlay
c320 runs (overlay of 5 ops on the 0.5.23 image) was not separated; per op it is unknown.

### Why AKLR serves 0 GEMM calls from r6 on: the #515 preshuffle default

- AKLR main #515 (b2bea5af2, merged 2026-12-05) sets `os.environ.setdefault("SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE", "1")`
  at DeepSeek-V4.1-Flash model init when `AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE` is on (default on). A value already set
  by the server (e.g. 0) is kept.
- SGLang 0.5.23 (297e54fd), `fp8_hip.py` `process_dense_weights`, aiter branch: if the knob is on and `n%16==0` and
  `k%32==0` (and aiter's flydsl batched GEMM imports), the dense fp8 weight is replaced by `shuffle_weight(w, (16,16))`
  at load (plain copy gone; scales stay row-major) and every call passes `weight_preshuffled=True`. All five GEMM (N,K)
  with an AKLR schema satisfy the condition, so all are shuffled.
- The GEMM PR route (#511 head 600448ee5) returns `OUT_OF_CONTRACT` on `weight_preshuffled`, before dispatch (code read).
  Observed: r5 (node N2, old PR heads, AKLR main without #515) served 272 points; r6 (node N2, new PR heads, AKLR main
  13fecdce with #515) served 0, with 0 fallback. r5 -> r6 changed the PR heads and AKLR main together, so this pair does
  not isolate #515; the attribution rests on the code read above. No run with the new heads and preshuffle off exists.
  Overlay arms without AKLR keep the knob at its SGLang default (off) and do run Forge GEMM.
- **The comparison baseline changes.** With preshuffle on, the path to beat is aiter's preshuffled MXFP8 GEMM
  (`gemm_a8w8_blockscale(..., isBpreshuffled=True)` -> FlyDSL `bmm` / `mxfp8` kernels), looked up in the image aiter's
  (285579b6) `model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv`: 68 tuned M rows (1..32768) per
  (N,K) for each of the five (N,K). The validate geomeans above are against the plain, unshuffled baseline and say
  nothing about the preshuffled one. Ours vs aiter preshuffled: **not measured** (supported by search, not proven).
- The only untuned preshuffled shape in the D logs is N 1280 K 5120 (the same (N,K) the retune found untuned): 204
  "mxscale bpreshuffle ... untuned" lines in each r6 AKLR arm (off / on / main, node N2), all N1280 K5120 (first-hand),
  and 0 in every other counted run, including the r3 / r5 AKLR arms (no #515) and the native / overlay arms
  (part 13 sec. 4, `results/preshuffle_evidence.txt`). Role name disputed: this handoff's retune calls N1280 K5120 the
  draft wq_a; `gemm_to_aklr.md` ("Answer" item 5, E2) calls it the DSpark draft stacked wkv GEMM, a mapping that is not
  first-hand (the #511 PR body: layer "not determined"). Not reconciled. That these 204 lines are draft rows (and 51 M x 4 ranks) is an inference (no rank
  tag in the lines; multiple-of-5 M pattern), per that note's verifier corrections.
- The e2e effect of preshuffle alone is unknown: every r6 AKLR arm (off/on/main) runs it, the r3 / r5 AKLR arms (AKLR
  main without #515) and the native and overlay arms do not, and no r6 AKLR arm with
  `AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE=0` was run.

### Options to get Forge GEMM served by AKLR (none implemented or measured)

| option | change | gate / main risk |
|---|---|---|
| (a) kernel reads the preshuffled weight | B-load offset remap for the (16,16) shuffle (byte offset of (n,k) = `(n//16)*16*K + (k//32)*512 + ((k%32)//16)*256 + (n%16)*16 + (k%16)`), a `b_shuffled` layout variant (`Preshuffle(tile=(16,16))`, AKLR precedent #492), variant-aware baseline with `isBpreshuffled=True`, route stops declining | perf of the new access pattern unknown (code read only, not compiled); all 118 rows re-validated |
| (b1) global opt-out | launcher sets `AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE=0` (or `SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE=0`) | zero code; every uncovered (N,K) loses aiter preshuffle; needs a c320 A/B (>= 2 runs per arm) |
| (b2) per-(N,K) opt-out | AKLR route on SGLang `aiter_preshuffle_supported(n, k)` returning False for the five schema (N,K) | rows outside schema coverage fall back to plain aiter; may conflict with #515's intent |
| (c) beat aiter preshuffled | bench ours vs `gemm_a8w8_blockscale(xq, shuffle_weight(w,(16,16)), ..., isBpreshuffled=True)` at the 118 schema rows + served rows, same protocol as AKLR bench (graph, weight out of cache) | **missing measurement; run it first** (~1 GPU-hour): it decides between (a), (b) and dropping GEMM from AKLR |
| (d) scope #515 upstream | AKLR main: preshuffle only (N,K) without an enabled AKLR GEMM schema, or let the GEMM route own the decision | needs maintainer agreement and the (c) data |

Separate from the layout: 6 of the D engine's 11 dense (N,K) have no AKLR schema (incl. N1280 K5120; role name disputed,
see above), and the round-3 split-K configs were not ported (split 1 only). Three sources give three row ranges, not
reconciled here: (1) part 14 README sec. 4 (a round-3 document; same range as the round-2 "Tradeoffs" section of the
#511 PR body, see below): Forge's split-K configs at wo_b 6-30 and 72-120 / 240, gate_up
72-108; (2) the #511 PR body's round-3 section ("Since `bdd656697`", which supersedes the older sections below it where
they differ): still out are wo_b 6-60 (ring, K split 3-4, the round-3 ragged K windows), wo_b 72-120 / 240 and gate_up
72-120; (3) the port review (REVIEW_r3.md, gemm section): schema rows left out for having no split-1 config, wo_b
6-120/240 and gate_up 72-120. The PR body's "Tradeoffs" section repeats range (1) but describes the round-2 head
`bdd656697`.

## Environment

- Time: 2026-12-02 ~17:25Z-18:35Z UTC (script mtimes 17:28-17:34Z; A/B log 17:52-18:20Z; RESULT.md 18:32Z).
- Variables used in this handoff (defined once here; the original values are internal and not reproduced):
  - `${OWNER_TAG}`: your own name tag. Prefix of every container (`${OWNER_TAG}-dsv41-*`), `/tmp/${OWNER_TAG}_*` files,
    and the scratch-dir guard. tool3 output files were renamed from `*_<user>.json/txt` to `*_owner.json/txt` here.
  - `${NODE_SCRATCH}`: your own dir on the tuning node's local disk (docker runtime dirs must not be on NFS there).
  - `${NFS_ROOT}`: your own dir on the cluster shared NFS (staging and the kit backup copy). `${NFS_ROOT_B}`: the same on
    a second cluster (cluster B, only for the 12-02 AKLR e2e listed in `items/env/environment.md`).
  - `${LOCAL_SCRATCH}`: your own local scratch dir on the host that runs `sync_kit_nt.sh`.
  - `${HOME_REPO}`: an infera checkout (the original worktree held the full 101 MB packup); `${OWNER_DIR}`: the owner
    workspace dir inside it that holds `dsv41_decode_kf_20261202/` (find it with
    `git show --stat 626535bab | grep packup_20261204`).
  - `${SHARED_MODELS}`: the cluster's shared model store. `${IMAGE}`: the SGLang 1.0 nightly ROCm 10 MI35x image of
    2026-12-01, pinned by the digest below. `${CLIENT_IMAGE}`: the image used as a shell for the e2e client venv (other
    parts only; digest not recorded).
  - Nodes are labelled node A-E, clusters cluster A/B, job and pool-request ids `<job>` / `<request>`. Kit dirs whose
    name held a node label are renamed the same way (`nfs_node_A_final` = the kit's `results/nfs_node_<node A>_final`).
- Hardware: node A (cluster A), one held job, 8x AMD Instinct MI355X (gfx950). The CU count is not
  in the source. Tuner GPUs: `${OWNER_TAG}-dsv41-gemmtune` on GPUs 0-3 and `${OWNER_TAG}-dsv41-gemmtune2` on GPUs 4-7. tool3 A/B on
  GPUs 0-3.
- Image `${IMAGE}` (see above), digest
  `sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d`.
- Software: sglang 5d521f0d2a, aiter 581579ab (581579ab51ca26ddd4a08a6aa6aa983a78aaf276), torch 2.11.0+rocm10.0.0,
  triton 3.8.0, ROCm 10.0.0 (TheRock wheels in the image).
- Benchmark and operating point: tool3 in-process spec step (ported in part 1). D layout TP4 DPA4 EP4, DSPARK block 5,
  L=131072, OSL 256, B/rank 8/16/32/40.
- Model `${MODEL_DIR}`: node-local `${NODE_SCRATCH}/dsv41_ref_repro/models/DeepSeek-V4.1-Flash` (node released
  and cleaned 2026-12-02 19:15Z). Shared source: `${SHARED_MODELS}/deepseek-ai/DeepSeek-V4.1-Flash`
  (~476 GB). Engram overlay mounted by tool3: `${NFS_ROOT}/dsv41_vllm_pd_20261119/overlays/e2_engram_gtt_main/engram.py`.
- Repo: infera, internal dev branch; the full kit is at commit 626535bab. At pack time (HEAD 02a3ff5f8) the workspace was
  untracked; 626535bab now holds the slim subset.
- Full environment, copied verbatim: `items/env/environment.md`. Access needed (names only): `items/env/secrets.md`.
  Part 2 needs only cluster A access and docker; no secret values are in any script.
- Gaps: host driver, firmware, CPU and RAM of node A were not captured.

## Watch out

Full list, copied verbatim from the part notes: `items/watchout`.
- **Tuning the group32 CSV is inert.** The usual gemm_retune KB path (a CSV retune) changes nothing for these GEMMs. The
  tuning surface is the Triton JSON family W32X32.
- The aiter 581579ab sweep tool has no W32X32 entry. The registration patch was validated only by the wo_b M144
  installed-time match. `packed` (K_PACK) variants of shipped buckets are not in the sweep space.
- The verdict is **conditional on the reduced search space**: BLOCK_M {16,32,64}, BLOCK_N {32,64}, BLOCK_K {256,512}.
  Some shipped buckets use larger blocks (e.g. 32768x1280 BLOCK 256x128). The patch comment says ~400 candidates/M and
  RESULT.md says ~480; not reconciled. The full space (~10^5 tiles/M) was not run.
- The sweep's "installed" baseline at a newly inserted bound is not the shipped tile. Example: 29.7 us vs 10.5 us at wo_b
  M=6. The verdicts use the before-table, not the sweep's own speedup column.
- Incomplete per-M rounds: wo_b M=12 has no final round, and the re-plan cut the first-pass M lists. Bin-S Ms are mostly
  unswept.
- The B40 regression is unexplained. Only B8/B32 were profiled. One untested candidate: cold-copy sweep timing may favour
  tiles that lose in-model.
- The A/B is tool3 offline, not serving. The step is from simulated DSPARK decode, not a real-acceptance e2e.
- The node-local sweep raw records (`tri_runs/`) were lost when node A was cleaned. Only the final rounds and logs survive.
- Gap: the reduction scripts that produced `ab_table.md`, `sweep_table.md` and `vs_before.md` were not saved, and the
  `kernel_table.py` invocation was not logged. The tables cannot be regenerated by a saved command; the numbers in the
  Result section were re-checked against `ab_step_ms_p50.csv` and `tuned_vs_shipped_tile.csv`, not re-derived from raw logs.
- Not turnkey: see How to run (manual NFS staging and kit build; every variable in Environment must be set).
- Noise: "inside the noise" holds per point only at B8 (see the noise table under Result).
- The draft wq_a tuned file was not shipped anywhere.
- On any image with AKLR main #515 (AKLR >= b2bea5af2) dense fp8 weights are preshuffled by default; tile or kernel
  measurements against the plain aiter path then compare against a path that no longer runs (Follow-up section).

## Open directions

Recorded in the source, not tried:
- Run a per-kernel profile A/B at B40 to explain the +1.03%.
- Sweep the bin-S verify Ms 6-42, 60-84, 108, 120. Sweep the indexer wq_b 4096x1280, Engram wkv 25600x6144, draft
  512x5120, commit-KV 1536x5120 and main_proj 5120x15360.
- Run the wo_a mxscale BMM and bf16 tgemm tuners, and the full search space.
- hipBLASLt rows (lm_head 2x 129280x5120 per step, compressor, Markov) have no aiter table on gfx950. They are a separate,
  uninvestigated lever.
- The verdict could flip with a larger search space (BLOCK >= 128) or at the unswept bin-S Ms. The cheap check first is the
  before-table per shape vs a few large-block candidates.
- The next lever, as taken: dense FP8 GEMM went to KernelForge. GEMM KF reached 1.145 / 1.166x (round 2 HEAD 950c607,
  bin S / bin M) and 1.169 / 1.182x (round 3 HEAD 02f7f9d); dated table and the AKLR route in the Follow-up section.
- First next step for AKLR: option (c), ours vs aiter preshuffled per row (see Follow-up).

## Related

- Full kit: infera 626535bab `${OWNER_DIR}/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261204` (parts 1, 3-6).
- Task package: `gemm_retune` (examples `gemm-retune-decode`, `gemm-retune-prefill-bucketed`; GLM-5.2, a different
  tuning surface).
- Sibling handoffs from the same kit: `dsv41-decode-bench-tool-nightly`, `dsv41-calibprof-c320-decode`.

## Large files and what was left out

No file of part 2 exceeds 4 MB (part `LARGE_FILES.md`). This handoff copies the git-slim subset of part 2 (2.4 MB).
Left out, available in the full packup: the 16 torch-profiler traces `results/local/ab/t3abP*/profile/*.trace.json.gz`
(336-350 KB each), the full sweep logs, the `final_rounds/*.final.jsonl` files, the node A/B logs, the patched
`kernels.py`/`space_dsv41.py` as run, and the chained g5-g9 scripts under `results/nfs_node_A_final/`.
External: the aiter source checkout `${HOME_REPO}/${OWNER_DIR}/dsv41_decode_kf_20261202/prep/aiter_src`
(263 MB, ROCm/aiter 581579ab51ca26ddd4a08a6aa6aa983a78aaf276, re-cloneable via `scripts/prep/fetch_aiter.sh`).
In this handoff, the tuned family dir lives in `items/result/tuned/` and not under `part2_results/local/`.
