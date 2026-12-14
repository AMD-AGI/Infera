OPERATOR REQUEST (user, 2026-10-21): ROOFLINE FIRST. Before any further kernel edit, produce a complete,
first-hand roofline analysis of the current best solution (commit 5536f6c9, iter 8) for the scored cases
T60_bs10 and T72_bs12, per kernel (prologue sort, act-quant, gemm1, gemm2) and for the whole op, and write it
to forge_experiments/roofline_operator_report.md (tables + the exact commands/counters used). Report, each with
the measured value, the theoretical limit on MI355X (gfx950), and the % of limit:
 1. Memory: bytes read/written split by level — HBM/DRAM vs MALL (Infinity Cache) vs L2 — from raw counters
    (TCC_EA0_* with the 128 B fabric line, MALL/DRAM counters); achieved HBM bandwidth vs the 8 TB/s spec and
    vs the empirical roof; whether gemm1's 6.74-6.78 TB/s (above the 6.258 TB/s empirical roof) is partly MALL.
 2. Compute: MFMA F6F4 / F8 op counts -> achieved TFLOPS vs gfx950 peak for that MFMA type; VALU/SALU
    utilisation; arithmetic intensity (FLOP/byte) placing each kernel on the roofline (memory- vs compute-bound).
 3. Workgroups: grid size, workgroups per expert / per CU / per XCD (8 XCDs x 32 CUs), tail effects
    (rounds = ceil(WGs / CUs)), and the token-per-expert histogram (how many of 257 experts get 0, 1-4, 5-16 rows).
 4. Occupancy: waves per SIMD achieved vs limit, and which resource limits it (VGPR/AGPR, SGPR, LDS, block
    size); note the earlier caveat that this rocprof-compute build does not XCD-normalise SoL occupancy rows.
 5. Gap to theoretical limit per kernel and for the op: time at the binding limit vs measured, and what the
    remaining gap is attributable to (launch gaps, tails, bandwidth efficiency, sort/quant serialization).
Then rank the optimization directions by expected gain against those limits and continue optimizing the top one.
Keep production a4w4 numerics (SNR gate 30 dB). Label anything not measured as an assumption.
