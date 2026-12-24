# Infera workset campaign: dsv41_mxfp8_gemm_decode

Optimize `gemm_decode.py` with the `triton` backend inside the isolated engine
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

Goal: >= 2x per batch bin (bin S = verify rows M 6..120, bin M = M 132..240) on EVERY declared case (5 shapes x all
21 graph buckets = 105 cases), for the five
dense MXFP8 GEMMs of the DSv4.1-Flash decode verify step on MI355X (gfx950, 256 CUs = 8 XCD x 32):
wqkv_a N1792 K5120, wq_b N32768 K1280, wo_b N5120 K8192, gate_up N4608 K5120, down N5120 K2304.
Each is 40 calls per decode step; together ~13% of the step. Weights are fp8 e4m3 [N, K] with ue8m0 32x32 block
scales; activations fp8 e4m3 [M, K] with ue8m0 1x32 scales; bf16 output.

Measurement facts (do not fight the ruler): the driver times one CUDA graph of N calls on N different weight copies
(cold weights, as in the model where 40 layers' weights run between two calls). At these M the GEMMs are
weight-bandwidth bound: bytes = N*K*(1 + 1/1024). Roofline at ~5 TB/s effective HBM: wo_b ~8.5 us, wq_b ~8.5 us,
gate_up ~4.8 us, down ~2.4 us, wqkv_a ~1.9 us. In-model per-call today (tool2, cold rotation): wo_b 12-32 us,
wq_b 10-22 us, gate_up 9-25 us, down 6-15 us, wqkv_a 6-13 us (M 6..240) -> the headroom is in reaching HBM bandwidth
(all CUs busy, enough bytes in flight, split-K / stream-K over K for small M*N tile counts, XCD-aware ordering),
not in MFMA throughput. Tile tuning of the shipped kernel is exhausted (best tile within 1.00-1.09x), so a structural
change is needed (e.g. split-K with deterministic fixed-order reduction, larger in-flight loads, wider N tiles,
direct-to-LDS loads, persistent grid sized to 256 CUs).

Contract: edit `gemm_decode.py` (entry point, dispatch by (M, N, K) belongs here) and the two aiter files in this
checkout. Keep `entry(xq, xs, w, ws) -> bf16 [M, N]`, the same operand layouts (no weight preshuffle: the weight
layout is fixed by the model loader), deterministic output (no atomics in arrival order), no host sync, no state kept
across calls, graph-capture safe. Correctness gate = SNR vs fp32 reference >= the workset gate on every case.

Start with the KB (kernel-optimization-book): gemm/small_m.md (decode M <= 256), gemm/grid_pricing.md (split-K and
CU fill), gemm/datapath.md, patterns/memory_bound.md, patterns/low_cu_utilization.md, gemm/correctness.md §8
(fixed-order split-K), cases/INDEX.md for a delivered small-M MXFP8 GEMM.
