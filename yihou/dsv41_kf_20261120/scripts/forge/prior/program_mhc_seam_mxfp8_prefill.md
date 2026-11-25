# Infera workset campaign: mhc_seam_mxfp8_prefill

Optimize `aiter/ops/mega_mhc.py` with the `triton` backend inside the isolated engine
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


## Goal of this campaign: >= 2x on the Mega-MHC kernel itself (user, 2026-11-25)

The measured target is the HIP Mega-MHC seam kernel (`mega_mhc` and its embedded HIP source), on every case, and
especially the live shapes (decode T180-384; prefill T16384, the live 16k-token step).

Rules for this campaign:
- `run()`, `_pack*`, `_SIDE`, `_weights`, `_packed`, `_load_tail_kernels` and the two Triton packing kernels are
  measurement harness: do NOT change, fuse, move or remove them. vLLM has no packing; a speedup obtained by touching
  them is discarded in review (the previous round's decode "1.3x" was exactly that: fusing the packing tail into the
  HIP kernel, ~1.0-1.1x on the kernel itself).
- Everything inside `mega_mhc(...)` and the HIP source it compiles is yours: tiling, split-K, wave/CU mapping,
  Sinkhorn iteration scheme, fusion of internal stages, memory layout of internal scratch, launch configuration.
  The function signature, return values and numerics gates stay as they are.
- Previous round's final for this op: `/shared_nfs/yihou/dsv41_kf_20261120/forge/prior/round3_mxfp8_prefill_3ba92f5.py`, kernel-only 1.02x at T16384 (1.21x T1280, 1.61x T4121). Its kernel-side changes are a
  starting point, its packing-side changes are not.
