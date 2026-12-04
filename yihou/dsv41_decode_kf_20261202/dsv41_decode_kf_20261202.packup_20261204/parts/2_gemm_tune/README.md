# Part 2: GEMM retune (step 3) - DSv4.1-Flash D-engine decode, MI355X, 2026-12-02

## What
Retune of aiter's Triton tile configs (JSON family `GEMM-AFP8WFP8_A32_W32X32`) for the dense MXFP8 GEMMs of the
DeepSeek-V4.1-Flash PD **decode** step (SGLang 1.0 nightly, D TP4 DPA4 EP4, DSPARK block 5), at the exact decode Ms
of the two medium-concurrency bins (B/rank 1-20, 21-40; verify M = 6*bs, draft M = 5*bs). Step 3 of the mission
("Tune GEMM configs; compare before/after"; `../../spec/mission.md` "Order of work"; original EXTERNAL `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/mission.md`).

## Why
Prep analysis (`inputs/GEMM_TUNE_LIST.v2.md` sec. 1, code-read) showed the MXFP8 dense GEMMs (wqkv_a, wq_b, wo_b, shared
expert gate_up/down, Engram wkv, indexer wq_b, draft projections) run aiter Triton `gemm_afp8wfp8` with tiles from the
W32X32 JSON family (bucketed `M_LEQ_*` lookup), not from the group32 CSV. The draft wq_a (N=1280, K=5120) has no file
and runs `DEFAULT.json` at every M. Dense FP8 GEMM = ~13% of the step (measure/HOT_OPS.md, part 1).

## When / where
- 2026-12-02 ~17:25Z-18:35Z (scripts mtime 17:28-17:34Z; A/B log 17:52-18:20Z; RESULT.md 18:32Z).
- Node crusoe `crsuse2-m2m-v3-200`, Spur job 377723 (burst-p2), 8x MI355X (gfx950). Two tuning containers
  (`yihou-dsv41-gemmtune` GPUs 0-3, `yihou-dsv41-gemmtune2` GPUs 4-7), tool3 A/B on GPUs 0-3.
- Image `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201`, digest
  `sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d` (also printed in `results/nfs_node_v3200_final/node_logs/ab.log`
  line 1), SGLang 5d521f0d2a, aiter 581579ab.
- Repo: infera branch `dev/yihou/dsv41`, HEAD at pack time `02a3ff5f880bb4be0e228e682e2f9b6a4557637a`. The workspace
  `yihou/dsv41_decode_kf_20261202/` is **untracked** in git at that HEAD (no commit holds these files).

## Bar
- Mission bar (user): >= 2x on top decode ops; step -30%+ (adjusted 12-03). Local decision rule used in the run:
  a tile win counts if >= 1.1x vs the shipped tile; otherwise the op goes to KernelForge (KF) (`results/local/vs_before.md` header).
- KB handoff bar (memory, 11-27): per-op gain < 1.5x is not sent to e2e A/B.

## Result (against the bar) [measured]
- **No step-time win.** tool3 A/B, L=131072, OSL 256, interleaved A/B then B/A, step p50 (ms):
  B8 21.16 -> 21.15 (-0.05%), B16 25.67 -> 25.58 (-0.35%), B32 33.28 -> 33.13 (-0.47%), **B40 37.24 -> 37.62 (+1.03%, slower
  in both passes)**. Rejected as a package. Fails the 2x / -30% bar by a wide margin.
- Shipped tiles are within 0.94-1.09x of the reduced-space best for the 5 main verify GEMMs at most swept Ms; exceptions
  >= 1.1x: wo_b 5120x8192 M144/156 1.11x, shared down 5120x2304 M96 1.15x (`results/tuned_vs_shipped_tile.csv`).
- Only clear tile win: draft wq_a 1280x5120 (DEFAULT tile everywhere) 1.46-2.34x (14.4-16.0 us -> 6.1-10.4 us); 3 calls per
  step => ~20-30 us/step (<0.1%) per RESULT.md; its step effect was not measurable.
- In-model dense FP8 family 4.43 -> 4.36 ms/step at B32 (profiled A/B, per RESULT.md; kernel_table.py output not re-derived here).
- Decision recorded in mission.md 18:35Z: dense FP8 GEMMs go to KF (part on forge); keep shipped tiles.

## Open / gaps
- B40 regression not explained (only B8/B32 were profiled). Not resolved.
- Not swept: bin-S verify Ms 6-42, 60-84, 108, 120 (except wo_b/gate_up M6/M12 partial), indexer wq_b 4096x1280, Engram
  25600x6144, draft 512x5120, commit-KV 1536x5120, main_proj 5120x15360; wo_a mxscale BMM and bf16 tgemm tuners not run;
  full search space not run.
- Host CPU / RAM / driver version of v3-200 not captured in this part's evidence.

## Layout
- `REPRODUCE.md` ordered steps. `scripts/` verbatim copies (gemm_tune/, prep/, tool3/). `patches/` + `patches/NOTES.md`.
- `inputs/` the tune list (v1, v2, review), `gemm_shapes.csv` (605 rows), `tune_inputs/`.
- `results/`: `ab_step_ms_p50.csv`, `tuned_vs_shipped_tile.csv`, `RESULT.orig.md` (original write-up),
  `local/` (copy of measure/gemm_tune/results: A/B runs + profiles, before-table, sweep summaries, tuned family dir + sha256),
  `nfs_node_v3200_final/` (from crusoe NFS: sweep logs, per-M final rounds, patched kernels.py, space_dsv41.py, shipped
  family copy `tri_w32x32_orig/`, before-table inputs, node A/B logs, chained g5-g9 scripts).
- `notes.md` gotchas; `LARGE_FILES.md`; `ASSETS.md`.
