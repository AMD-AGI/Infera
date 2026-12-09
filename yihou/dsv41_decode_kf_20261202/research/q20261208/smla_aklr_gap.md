# Why AKLR does not serve our smla (dsv4_sparse_decode@1.0, PR #512 061ebd0e3) — forge2, 2026-12-08, CPU only

Context: part 20 (packup_20261208, v3-027): forcing the smla Points that AKLR marks not_qualified + inaccurate closes
1.66 of the 2.23 ms bin 21-40 gap (on aln13 30.11 ms -> afs13 28.45 ms; overlay alk14 27.88 ms). Bin 1-20 did not move
(20.97 / 20.97 ms).
Work dir (copies, emulation scripts, logs): `/var/tmp/yihou/smla_gap_20261208/` (`AKLR_512` = detached worktree at
061ebd0e3; `src/` = kernel sources from the rid-6 schemas; `emu/` = CPU emulation).

## Summary
1. **Rows 180/192/240 fail accuracy because of the round-3 MX_QK kernel path, not the tolerance.** These are exactly the rows
   that take the scaled-e4m3 Q.K path. The measured output SQNR is about 5 dB, against a 25 dB floor. A CPU emulation of the
   path's *intended* arithmetic, on AKLR's own input distributions, gives 36 dB. So the kernel does not compute what its
   design says. Which part is wrong is not identified; several faults reproduce about 5 dB.
   The same kernel source (Forge round-3 5385992, byte-identical apart from imports and repr) runs at these rows in the full
   Forge overlay. In part 20 the forced AKLR arm afs13 also ran it there. The rid-6 validate failure means that arm's bin 21-40
   gain was measured with the failing kernel at 180/192/240. **Correctness of those rows in e2e is unverified**: D runs
   SGLANG_SIMULATE_ACC_LEN=3.51, so the accept rate cannot show wrong attention.
2. **Rows 6-60 do not explain the e2e gain.** On aln6's D, rows 6-60 occur only at running <= 10 (verify rows = 6 x
   running), which is inside bin 1-20, and forcing did not change bin 1-20 (20.97 -> 20.97 ms). In bin 21-40 the only smla
   rows that forcing changed are 180/192/240; 132-168 were already served. So the 1.66 ms is attributable to forcing the
   MX_QK rows. The not_qualified verdict at 6-60 (validate 0.86-1.05x) is consistent with e2e. Protocol differences between
   validate and e2e exist (below), but no measurement shows they hide a gain at 6-60.
3. **A coverage gap not in the question:** half of the D smla call points (the extra_page_size 256 pool variant) have no
   schema and fall back at every row (no_workload). It is a candidate for part of the 0.57 ms residual (not measured).

## (1) rows 180/192/240: numeric_mismatch

First-hand:
- Validate rid 6 (`packup_20261205/parts/13_aklr_closing/results/nfs_results/results/crsuse2-m2m-v3-158/validate/
  all.pr.20261205-045223/validation-report/report.md` l.319-327): trial 0 output SQNR at the inv_rope schema is 5.09 / 5.07 /
  5.12 dB (rows 180 / 192 / 240); at the plain schema it is 4.61 / 4.62 / 4.60 dB. The floor is 25 dB. There are 0
  non-finite values. Rows 6-168 pass in both schemas.
- Tolerance: contract `dsv4_sparse_decode@1.0` output `SqnrBound(min_sqnr_db=25.0)` (`AKLR_512/aklr/plugins/sglang/layers/
  sparse_mla/contract.py` l.251). The reference is the fp32 decoded-key softmax with the sink in the denominator.
- Inputs as drawn: q bf16 N(0,1). K = 448 e4m3 codes N(0,1) times a ue8m0 scale per 64 codes, exponent byte in 124..127
  (scale 1/8..1), plus 64 bf16 rope N(0,1) (`Deepseekv4Fp8KvCacheDistribution`). sm_scale = 512^-0.5. Score std is about 0.65,
  so the softmax is not near one-hot.
- The kernel path at exactly these rows: schema `kernel.py` `_MX_QK_ROWS = frozenset((180, 192, 240))`, `mx_qk = heads == 64
  and rows in _MX_QK_ROWS`. Q.K over NoPE dims 0-383 runs on `mfma_scaled` e4m3 x e4m3. Q is quantized per head with a
  power-of-two scale (`_mx_q`); K is the cache's raw bytes plus per-32 ue8m0 (`_dsv4_gather` MX branch). Dims 384-511 use
  the bf16 dot. Commit f0b8c6136 says "Not run on a GPU". The last CI measurement commits on the branch (68b399f28,
  bad898304) predate it.
- The AKLR port equals the Forge round-3 source the overlay runs: `diff` of overlay6_0523_idx2 `.../gfx950/attention/
  sparse_mla.py` (COMMIT 5385992) vs the schema's `sparse_mla.py` shows only inlined imports and the kernel repr
  (`emu/overlay_vs_aklr_sparse_mla.diff`, 56 lines). The overlay's `sparse_mla_decode.py` has the same `_MX_QK_ROWS` and
  serves `smla_gen_n180/192/240` (kfov hit keys, aklr_vs_forge_gap.md E3).

CPU emulation (first-hand, `emu/mx_qk_emulate.py`, `emu/mx_qk_faults.py`; 16 tokens x 64 heads x 640 keys, AKLR's
distributions, seeds 0 and 1):

| score path | output SQNR vs fp32 reference |
|---|---|
| intended MX_QK (Q per-head pow2 e4m3, exact K codes x scale; bf16 out) | **36.2 / 36.3 dB** |
| K scale ignored (2^0) | 5.7 |
| fp8 part dropped (only dims 384-511 contribute) | 5.2 |
| K rows of another key | 3.3 |
| K per-32 scale taken from byte j instead of j // 2 | 8.1 |
| K dims 256-383 dropped | 9.7 |
| K scale applied twice | 18.2 |
| Q scale off by 2x | -0.8 |

Reading: the design's precision loss stays about 11 dB above the floor, so this is **not a tolerance/reference
mismatch**. The measured 4.6-5.1 dB is a kernel error on these inputs. The ~5 dB match of "K scale ignored" and "fp8 part
dropped" is not evidence for either: other faults land at 3-10 dB. Not established:
- whether the error depends on the input (e.g. only when scales != 1, as with the drawn bytes 124-127);
- whether it also occurs on real cache contents in e2e;
- whether it is a layout or scale-operand mapping error, a staging race (MX_QK gathers the next tile after the stage,
  prefetch 1), or something else.

GPU measurements that would pin it down (one node-hour or less, tool or validate on one GPU):
- M1: rerun validate (or a tool2 call) at row 180 with `_MX_QK_ROWS` emptied in the schema kernel (same kernel,
  occupancy-rule path). Pass means the fault is inside MX_QK.
- M2: row 180 with every K exponent byte = 127 (scale 1). SQNR at or above 25 dB points to the K-scale path (`sc[3]` / `ks_layout` /
  `mfma_scaled` scale operand); about 5 dB rules it out.
- M3: row 180 with Q dims 0-383 set to 0, comparing kernel vs reference scores (or outputs). This isolates the fp8 MFMA
  contribution. With Q fp8 dims = 0 both should agree; then restore one 128-dim chunk at a time (c = 0, 1, then q8b) to find the
  broken chunk.
- M4 (e2e correctness): overlay or afs-style D with real accept (no SGLANG_SIMULATE_ACC_LEN) at c320, or a tool3 decode
  with the KV of a real trace. Compare tokens or the attention output at rows 180/192/240 against the non-MX path. This
  tells whether the overlay's bin 21-40 numbers rest on wrong attention.

Fix options:
- F1 (fast, safe): take 180/192/240 off MX_QK (empty `_MX_QK_ROWS`; those rows use the occupancy rule or a
  `_SPLIT_PLAN`/`_ROW_CROSS` entry like 132-168). Accuracy should then match the passing rows (same code path); speed at
  180-240 is unknown (M1 gives both). Apply the same change to the overlay until MX_QK is fixed.
- F2: fix MX_QK after M2/M3 localize it. Keep it only if it passes 25 dB at 180/192/240 and beats F1. If the fault depends on
  the input, add an input like the real cache's (scale bytes, index locality) to the check.

## (2) rows 6-60: not_qualified (< 1.05x)

First-hand:
- Validate rid 6 speedups vs `Dsv4SparseDecodeBaseline` (aiter `sparse_decode_fwd`):
  - inv_rope (the variant D calls): 6 0.863, 12 0.929, 18 0.994, 24 0.972, 30 0.930, 36 1.018, 42 1.027, 48 1.056 (passed),
    60 1.019.
  - plain: 6 1.006, 12 1.049, 30 1.049 not_faster; 18/24/36/42/48/60 passed 1.09-1.16.
  - Qualification is hard_entry = default min speedup (`_plan/_threshold.py`). Report l.220-249.
- aln6 D call points (`packup_20261205/parts/13_aklr_closing/results/run_dirs/s16-aln6-...-c320/bench/server.log`, `[aklr
  op]` lines, one rank pid 30771, one line per distinct point): rows 6, 12, ..., 1008, all multiples of 6. Each row appears
  twice: extra_page_size 128 and 256. Results at 128: served 48, 72-168; not_qualified 6-42, 60; inaccurate 180/192/240;
  no_workload >= 264. At 256: no_workload at every row. Per rank: 10 served, 8 not_qualified, 3 inaccurate, 59 no_workload.
  The log gives no call frequency per point.
- part 20 RESULT.md: afs13 (forced) vs aln13 (on), D step bin 1-20: 20.97 vs 20.97 ms; bin 21-40: 28.45 vs 30.11 ms.
  Verify rows = 6 x running, so rows 6-60 occur at running 1-10 (bin 1-20). The rows of bin 21-40 are 126-240: 132-168 were
  served in both arms, and 180/192/240 are the only forced ones there.

So the e2e data shows no gain from forcing rows 6-60 (bin 1-20 unchanged to 0.01 ms). The validate verdict and e2e agree.
Whether the AKLR kernel is faster at 6-60 in e2e conditions is not measured on its own.

Validate bench vs D call (first-hand differences; their effect on the 6-60 ratios is not measured):

| | validate (rid 6) | D (aln6) |
|---|---|---|
| clock | `bench_cudagraph`: CUDA graph, L2 flushed before every call, median | in-model CUDA graph replay, no explicit flush (layer count / cache state not measured here) |
| SWA indices | uniform random over 1165 x 256 slots, -1 possible, independent per row | the token's sliding window (by model design; locality not measured here) |
| compressed indices | uniform random over 349,693 x 128 slots, independent per row | top-512 of the token's context; per kernel.py's docstring the verify rows of one request share most keys (the plan's `xcd` remap at rows 42+ is built on that; not measured here) |
| pool sizes | n_pages 1165, n_extra_pages 349,693, n_positions 65,536 | 1165, ~350,476, 1,048,576 (any_size axes) |
| page sizes | 256 / 128 | 256 / 128 and 256 / 256 (two variants) |
| baseline | aiter sparse_decode_fwd on the same draws | (the fallback) |

Random independent indices remove the cross-row key sharing the plan exploits at 42-60 (xcd remap). The validate ratio may
then understate the kernel at those rows. This is a hypothesis; no measurement separates it.

GPU measurements:
- M5: tool2/tool3 per-op timing of the AKLR kernel vs aiter at rows 6-60 on a real-trace KV and index set (the KF workset),
  graph mode. This gives the e2e-condition ratio. If >= 1.05, file the case for a validate input with index locality (an
  AKLR contract/distribution change, upstream discussion) rather than forcing.
- M6 (only if M5 says so): e2e arm with only rows 6-60 forced, bin 1-20 (expect no change, as afs13 already shows).

## (3) extra_page_size 256 variant: no schema (coverage)

First-hand: every D point with extra_page_size 256 falls back as no_workload (aln6 log above). PR head 061ebd0e3 "schemas at
the decode engine's compressed page size 128" moved the schemas from 64 to 128 but added none at 256. The overlay's kfov keys
are not split by page size. Whether the overlay's kernel runs on the 256 pool too, and how much time that pool takes per
step, is not measured here.
- M7: count D calls per variant at c320 (aklr op lines give first sightings only; use the kfov-style hit counters or a
  per-call counter for one minute). Then validate a 256 schema with the same kernel (if `kernel.py` accepts page 256) and run
  an e2e arm with both variants served. This is a candidate for the 0.57 ms residual of part 20.

## Files
- `/var/tmp/yihou/smla_gap_20261208/emu/mx_qk_emulate.py`, `mx_qk_faults.py`, `emu_out.txt`, `faults_out.txt`.
- `/var/tmp/yihou/smla_gap_20261208/emu/overlay_vs_aklr_sparse_mla.diff`.
- `/var/tmp/yihou/smla_gap_20261208/src/` (schema kernel sources), `AKLR_512/` (061ebd0e3 worktree, detached).
