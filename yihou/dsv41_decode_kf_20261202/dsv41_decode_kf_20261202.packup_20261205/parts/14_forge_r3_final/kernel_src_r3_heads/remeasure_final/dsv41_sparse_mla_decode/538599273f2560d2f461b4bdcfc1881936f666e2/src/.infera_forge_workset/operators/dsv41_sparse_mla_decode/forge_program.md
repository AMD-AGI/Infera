# Infera workset campaign: dsv41_sparse_mla_decode

Optimize `sparse_mla_decode.py` with the `triton` backend inside the isolated engine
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

Goal: >= 2x per batch bin (bin S = T 6..120 query rows, bin M = T 132..240) on every declared case (all 21 graph
buckets), for DSv4.1-Flash sparse MLA decode on MI355X (gfx950, 256 CUs). 38 compressed-layer calls per decode step
(~8% of the step with the 2 SWA-only layers, which this workset does not model).

Shape: per query row 64 heads x 512 dims (bf16 q), 128 sliding-window keys + 512 compressed top-k keys, KV records of
584 B (448 fp8 NoPE + 128 B bf16 RoPE in a 256-token block, then 8 ue8m0 scale bytes per token in the block trailer),
attention sink per head, bf16 out [T, 1, 64, 512]. Rows come in groups of 6 (one request's verify tokens): the 6 rows
of a request share most of their keys (SWA window shifted by one per row; the per-row top-512 sets overlap - the
workset keeps 3/4 of a per-request base set per row, an assumption, not a measurement); the shipped kernel re-reads
them per row. Indices are per row: a kernel must not assume identical sets across rows. KV is cold (rotated pools in the driver), q is warm.

Facts from the in-model profile (tool2, cold): 11.6 us at T6, 24 us at T48, 35 us at T72-120, 60-70 us at T132-240;
BLOCK_M (heads per MFMA tile) switches 16 -> 32 between T96 and T144 and the time jumps ~1.7x; split-KV + a separate
reduce launch at small T; CU under-subscription at small T (T x head-blocks programs << 256 CUs).
Ideas: share K/V tiles across the 6 rows of a request (GQA-like packing: 6 rows x 64 heads in one tile, keys loaded
once), choose split-KV / BLOCK_M per T to fill 256 CUs, fold the reduce into the main kernel (fixed-order, bounded
waits), dequant fp8 once per key tile.

Contract: edit `sparse_mla_decode.py` (entry; dispatch by T belongs here) and the three kernel files in this checkout
(aiter pa_decode_sparse.py host, gluon gfx950 sparse_mla.py, sglang sparse_decode_reduce_hip.py). Keep the entry
signature and inputs, bf16 output, deterministic, graph-capture safe, no host sync, no cached state derived from
inputs across calls (indices change every step). You may assume indices >= 0 and topk_length = 128 /
extra_topk_length = 512 for every row ONLY if the kernel still honours -1 entries (skip) - keep -1 handling.

Start with the KB: attention/INDEX.md -> attention/split_kv.md, attention/grid_dispatch.md, attention/lds.md,
attention/measurement.md; patterns/low_cu_utilization.md; cases/INDEX.md (sparse MLA / decode attention cases).
