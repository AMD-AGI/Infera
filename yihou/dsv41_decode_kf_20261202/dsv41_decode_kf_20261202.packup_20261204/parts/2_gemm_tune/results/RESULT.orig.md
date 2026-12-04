# Step 3 GEMM retune: dense MXFP8 Triton GEMMs (GEMM-AFP8WFP8_A32_W32X32), DSv4.1 D decode, 2026-12-02

Node crsuse2-m2m-v3-200 (job 377723), image lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201 (aiter 581579ab).
Procedure: prep/GEMM_TUNE_LIST.v2.md sec. 6. Writable copies only: family dir copy with exact decode M bounds
(prep/scripts/add_exact_m_bounds.py), W32X32 sweep registration patch (prep/patches) appended to a copy of tuning/kernels.py,
reduced SEARCH_SPACE (space_dsv41.py.patch, ~480 tiles/M) mounted read-only over tuning/space.py.

## Headline [M]
- **No step-time win.** tool3 A/B at L 128k, interleaved A/B/B/A:

| B/rank | A (shipped) ms | B (tuned) ms | delta |
|---|---|---|---|
| 8 | 21.16 | 21.15 | -0.05% |
| 16 | 25.67 | 25.58 | -0.35% |
| 32 | 33.28 | 33.13 | -0.47% |
| 40 | 37.24 | 37.62 | **+1.03%**, slower in both passes |

  Status: neutral at B 8-32 (A pass-to-pass spread here is 0.1-0.9%); rejected as a package because of B40. In-model, the dense
  FP8 family went 4.43 -> 4.36 ms/step at B32 (profiled A/B, kernel_table.py).
  The B40 regression is not explained. A per-kernel profile A/B at B40 would answer it; only B8/B32 were profiled.
  One candidate, untested: cold-copy timing in the sweep may favour tiles that lose in-model.
- **The shipped tiles are already near-optimal for the 5 main GEMMs at decode M** (reduced space, cold copies). Best vs shipped:
  wqkv_a 1792x5120 0.99-1.02x; wq_b 32768x1280 0.94-1.07x; gate_up 4608x5120 1.00-1.09x; down 5120x2304 1.00-1.03x (1.15x at
  M96); wo_b 5120x8192 1.00-1.08x (1.11x at M144/156). **By the 1.1x rule these go to KF, not tuning.**
- **Draft wq_a 1280x5120 (default config at every M) is the only clear tile win: 1.46-2.34x** (14.4-16.0 us -> 6.1-10.4 us).
  It is 3 calls per step, so ~20-30 us per step (<0.1%). Profile pickup check: the draft GEMM changes from the default
  BLOCK_16x32x256 to the tuned BLOCK_64x32x256 in the after arm.

## Evidence
- before-table (installed tile, verify_configs.py, 24 cold copies), 8 shapes x 21 Ms: results/before.lane*.txt.
- sweep winners vs installed (sweep final round, same GPU): results/sweep_logs/*.summary.txt, results/sweep_table.md.
- tuned vs shipped (before-table): results/vs_before.md (57 shape-Ms, verdict column).
- A/B steps + profiles: results/ab/ (t3abA*/t3abB* timing, t3abPA*/t3abPB* profiled B8/B32), table results/ab_table.md.
- tuned family dir as mounted: results/tri_w32x32_final/ + tri_w32x32_final.sha256 (in-container sha of N=5120-K=8192 matched).
- Patch check: the sweep's re-timed installed baseline equals the shipped tile time (wo_b M144: 24.58 vs verify 24.77 us),
  so the W32X32 registration reproduces shipped timings.

## Scope not done (time)
- Ms swept: verify 48, 96, 132-192 step 12, 240 (+ 6/12/18 for wo_b, gate_up from an aborted first pass); draft 40, 80, 110-160, 200.
  The other bin-S buckets (6-42, 60-84, 108, 120) were not swept.
- Other shapes not swept: indexer wq_b 4096x1280, engram wkv 25600x6144, draft 512x5120 / 1536x5120 / 5120x15360. wo_a bmm
  mxscale and bf16 router/weights_proj tuners were not run.
- Full (unreduced) search space not run (~10^5 tiles/M per the tool README).

## Recommendation
Keep the shipped tiles for the 5 main GEMMs. Possibly ship only the draft wq_a file, but its step effect is not measurable.
Dense FP8 (13% of the step) goes to KF as a fused or better kernel; tile tuning alone does not reach the 2x per op target.
