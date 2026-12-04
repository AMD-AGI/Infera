# Notes: AKLR submission (what / why / how / context)

- **Target mismatch.** Our baseline serves SGLang 1.0 nightly (aiter 581579ab); AKLR CI and every DSv4 route are pinned
  to SGLang 0.5.23 (research/PLAN.md sec.0). So all 5 PRs declare `versions=("0.5.23",)` and none serves the 1.0
  target; issue #509 asks maintainers about 1.0 routes. Validation and e2e therefore run on the 0.5.23 AKLR image
  `lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca...` with the c320 2P1D config otherwise unchanged (user 10:34Z).
- **Two different bars.** AKLR: >= 1.05x per kernel file in `aklr validate` + >= 2% e2e per route (off vs on). User's
  KF hand-off bar: >= 1.5x per op. Forge per-op numbers that miss 1.5x: smla rows 6-120, moe, parts of gemm and indexer
  (REVIEW.md cross-cutting table).
- **Forge speedup != AKLR speedup.** Forge measured against the production incumbent with its own harness; the PR
  numbers come from `aklr validate` against each package's `baseline.py` on aiter 285579b6. Indexer in particular is a
  recomposition (REVIEW.md "indexer"); PR bodies were edited to say so.
- **Kernel ABI rules bit twice.** ops_tutorial rules 4/7 (no state across calls; scratch allocated in `run`) forced the
  smla counter change and the gemm split-K removal. Kernels may import only libraries in AKLR's `Library` literal
  (aiter, mori) - the indexer's sglang import violated it; `export check` did not catch it (checks imports ∩ LIBRARIES).
- **CPU review missed a GPU-only defect.** smla's baseline signature (`kv_cache_layout`) passed every CPU check and
  failed on the first GPU bench (platform_fault). GPU validate before leaving draft is not optional.
- **Merge base drift.** PRs are based on upstream `61fb0fce4`; the combined node merge is on the mirror's `main`
  `43c6b8b4` (newer). REVIEW.md predicted a rebase conflict in `tests/plugins/sglang/cases.py` (mhc hunk line 1357 vs
  gemm 1365); the 15:12Z merge logs (`results/merge_wt_20261204-151211.merge_*.log`) completed for all 5.
- **Node incidents on this track (context, details in the AKLR e2e part / mission.md):** v3-218 docker broken
  (13:03Z); v3-136 `fastokens` missing in the 0.5.23 image (forced difference #6, `pip install fastokens==0.3.7` via
  PD_PRE), A/B arm died on an env-prefix bug that made P/D run the 11-11 image (15:04-15:11Z); v3-221 stale tag nax1
  idle 15:23-15:41Z.
- **Packup slip:** while checking PR bodies this packup wrote 5 temp files `/tmp/yihou_body_51{0..4}.md` (copies of
  the public PR bodies, no secrets) outside the part folder. Left in place (no-delete rule); remove at will.
