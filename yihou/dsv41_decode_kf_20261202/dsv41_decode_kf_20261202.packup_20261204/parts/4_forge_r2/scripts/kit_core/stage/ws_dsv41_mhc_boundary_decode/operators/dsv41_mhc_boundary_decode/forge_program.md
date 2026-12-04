# Infera workset campaign: dsv41_mhc_boundary_decode

Optimize `mhc_decode.py` with the `triton` backend inside the isolated engine
workspace. The operator's Definition, Workloads and invocation specification
remain authoritative. Do not change the protected driver, correctness/performance
harness, cases, baseline or acceptance gates. Run every declared case. Forge's
graph-search score is not an independent workset or serving-speedup claim.

## Required external knowledge consultation

Before editing in each round, you MUST explicitly read the resolved external
AKLR KB entry and relevant maintained pages with your file-reading tools. Locate
the actual KB root from the external skill-directory paths supplied in your
prompt (`--skill-dir`, also `AKLR_KB_ROOT` when available). Read that root's
`SKILL.md`, the supplied language entry, and follow their routes for this
operator, regime and GPU to the relevant pages. Inlined entry text and path
delivery alone do not prove that you consulted those pages.

Record the actual page/section references and the decision they informed in the
round's notes: `KB: matched <page> <section>`, the question, what changed in your
plan, and the source/test evidence used to check it. If lookup finds no relevant
answer, record `KB: no-match <precise question>` and which entry/routes you
actually inspected. Do not invent consultation or infer it from a timing gain.
Keep the KB external: reference its pages without copying their contents into
the kernel, workset, notes or handoff. If the selected KB cannot be read, report
that missing dependency before making kernel edits.

## Operator brief (dsv41 decode, written by the workset owner)

Goal: >= 2x per batch bin (bin S = M 6..120 rows, bin M = M 132..240) on every declared case (all 21 graph buckets)
for the DSv4.1-Flash mHC sublayer boundary chain at decode on MI355X (gfx950, 256 CUs = 8 XCD x 32): 79 full
boundaries per decode step (the 80th, first-layer, stats-only boundary is not part of this workset).

Today: two Triton launches per boundary. (1) _hc_boundary_partial_kernel (HAS_POST + HAS_COMBINE): grid
(cdiv(M,16|32), 80 hidden slices of 64); each program applies the pending hc_post (residual_out[k] = post[k]*x +
sum_j comb[j,k]*residual[j], stored bf16 and read back as bf16), collapses y = sum_k pre_prev[k]*residual_out[k], and
writes [80, M, 24] mixing partials (dot with hc_fn slices, fp32 ieee) + [80, M] sums of squares. (2)
_rmsnorm_sinkhorn_kernel: M norm rows + M coefficient rows: reduces the 80 partials in a fixed tree, applies
rsqrt(mean sq), sigmoid pre/post, softmax + 20-iteration sinkhorn on the 4x4 comb, and RMSNorm(y) with per-32 MXFP8
quantization (ue8m0 = smallest pow2 >= amax/448, fp8 e4m3 codes) plus the bf16 norm.
In-model per call (tool2 graph replay, cold weights): hc_boundary 10-16 us + rmsnorm_sinkhorn 7-9 us for M 6..240.
Bytes per call: residual M x 40 KB read + residual_out M x 40 KB write (bf16), x M x 10 KB, y M x 10 KB write,
hc_fn 1.97 MB fp32 (cold weight, rotated by the driver), norm outputs M x 15 KB.
Ideas: one launch (boundary + reduce + sinkhorn + norm), split the 20480-long dot over CUs with a fixed-order
cross-CTA reduction (last-arriving CTA finishes the row; bounded waits only), keep partials in LDS/L2 instead of
HBM round trips, read hc_fn once per CTA for many rows, fill all 256 CUs at small M.

Contract: edit `mhc_decode.py` (entry) and the two sglang files in this checkout. Keep
`entry(x, residual, post, comb, pre_prev, hc_fn, hc_scale, hc_base, norm_weight)` and its 8 outputs
(residual_out bf16, y bf16, pre/post/comb fp32, x_fp8 e4m3 + ue8m0 scale bytes, norm bf16). Deterministic (fixed
reduction order), graph-capture safe, no host sync, no state kept across calls. Correctness: SNR of EVERY output vs
the fp32 reference >= the workset gate (the case value is the minimum over outputs). The protected driver times one
CUDA graph of N calls on N rotated weight copies; do not fight the ruler.

Start with the KB (kernel-optimization-book): its SKILL.md routes, patterns/ (small-M launch floor, memory-bound,
low CU utilization), gemm/wait_free_fold.md (fold without a counter), attention/split_kv.md §2 (bounded wait),
triton/SKILL.md; cases/INDEX.md and pitfalls/INDEX.md for the op's traps.
