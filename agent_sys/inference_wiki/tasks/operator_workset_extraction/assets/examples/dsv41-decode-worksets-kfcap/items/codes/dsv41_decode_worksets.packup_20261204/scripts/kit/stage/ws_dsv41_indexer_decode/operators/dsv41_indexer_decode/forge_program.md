# Infera workset campaign: dsv41_indexer_decode

Optimize `indexer_decode.py` with the `flydsl` backend inside the isolated engine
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

Goal: >= 2x per bin on every declared case for the DSA indexer decode chains of DSv4.1-Flash on MI355X (gfx950,
256 CUs): FP4 paged MQA logits (32 heads x 128 fp4 q + ue8m0 scales, fp4 index-K pool, per-head weights) over the
compressed context, then the top-512 selection written as paged page/raw indices. 8 indexer layers per step: ratio-2
layers (2, 8, 14: L/2 keys), the candidate-source layer 20 (L keys; above 16,384 compressed positions it also selects
2048 candidate blocks of 8), and the reindex layers 24-36 (top-k only inside the published candidates once L >
16,384; page8 pools fuse logits + top-k in one call). This is the only context-length-dependent op of the decode
step; the cases are real engine states captured at B (rows = 6 x B) and L in {32k, 128k, 300k} (bins L1 <= 128k,
L2 128k-300k; above 300k the original kernel stays). The 16,384 switch is covered by the captured kinds.

Contract: edit `indexer_decode.py` (entry; may fuse logits + top-k: the logits tensor is not an output) and, in this
checkout, sglang kernels/ops/attention/dsv4/fp4_indexer_hip.py, candidate_blocks_hip.py and aiter FlyDSL
mqa_logits/pa_mqa_logits_fp4(_rowgroup).py. Keep `entry(chain)` and its outputs in order (each consumer's mutated
index buffers, then its returned tensors), deterministic, graph-capture safe, no host sync, no state across calls.
Correctness: the worst row's top-k SET recall vs the engine's own result >= 0.99 (gate 20 dB = -10 log10(1 - recall));
order inside a row is free unless the consumer sorts. Index-K pools are rotated cold copies in the driver.

Start with the KB (kernel-optimization-book): attention/ (split_kv, grid_dispatch, lds), flydsl/SKILL.md,
patterns/memory_bound.md, patterns/low_cu_utilization.md; cases/INDEX.md for indexer / top-k cases, pitfalls/INDEX.md.
