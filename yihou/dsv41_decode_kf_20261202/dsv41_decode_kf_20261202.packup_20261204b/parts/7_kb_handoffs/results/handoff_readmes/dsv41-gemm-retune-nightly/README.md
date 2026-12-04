# DSv4.1-Flash PD decode GEMM retune on SGLang 1.0 nightly (aiter Triton MXFP8 W32X32 tiles, MI355X): no step gain, REJECTED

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
| harvest / analysis | Code read of the lookup chain; shape list with simulated lookup (CPU) | `scripts/prep/gemm_lookup_sim.py`, `gen_tune_inputs.py` | 605 rows in `gemm_shapes.csv`. Per the D log, the only `not found tuned config` lines are N:1280 K:5120 at M = 5*bs for all 51 draft graph sizes (204 lines = 51 x 4 ranks); 0 bf16 misses; 0 BMM misses. The Triton JSON lookup prints no log line. |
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
| group32 CSV (dense MXFP8) | 204 lines, all N:1280 K:5120 (draft wq_a) | the CSV is inert; the tile comes from the W32X32 JSON (finding 1) |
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
- The next lever, as taken: dense FP8 GEMM went to KernelForge. GEMM KF reached 1.145 / 1.166x (round 2 HEAD 950c607, bin S / bin M, kit README)
  in other parts of the same kit.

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
