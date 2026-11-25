# Infera workset campaign: mhc_seam_bf16_decode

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


## Prior rounds: start from them (read before planning round 1)

Earlier campaigns on this same seam already found real kernel gains. Read these files first, port the best ideas into
`aiter/ops/mega_mhc.py`, and build on them instead of rediscovering them. They are reference copies outside the
workspace: read them, do not import them.

- `/shared_nfs/yihou/dsv41_kf_20261120/forge/prior/round2_bf16_decode_3da442a.py` — previous round's final candidate (correctness passed under this workset's own scripts). Independently
  measured, kernel-only: D_T180/258/318/384: zero-copy baseline 0.0152/0.0168/0.0183/0.0176 ms; this file 0.0125/0.0131/0.0136/0.0137 ms (~1.2-1.3x). It was written against an older harness whose `run()` packed outputs with a torch.cat
  copy; that copy is gone from the current baseline, so keep the current `run()` packing and take only the kernel-side
  ideas (launch configuration, fusion, HIP-source changes, Triton replacements).
- `/shared_nfs/yihou/dsv41_kf_20261120/forge/prior/round3a_bf16_decode_a529888.py` — an earlier attempt of this round: 1.13x (Forge score: fuses the packing tail into the HIP Mega-MHC source).

Their recorded Forge scores are not comparable with this run (different baseline); only this run's gate decides.
