# Pointer: kernel sources of the fused-indexer KF campaign
| artifact | shipped as | identity |
|---|---|---|
| pristine kernel (production gfx950 fused indexer extracted into one file, 4 HIP sources as strings; KF campaign base commit 9cfa39a8) | rebuilt byte for byte by [`task/build_fused_indexer_pristine.py`](task/build_fused_indexer_pristine.py): its glue (lines 1-37 and 2070-2168) verbatim around the four `python/sglang/kernels/jit/csrc/dsa_gfx950/*.cuh` files of public SGLang v0.5.22 (sgl-project/sglang `baa9befa381511cd4d56f83980951e5a45fffc6d`, Apache-2.0), which lines 38-2069 hold verbatim (Git blob ids checked) | sha256 2641730c..., 85,472 B, 2,168 lines |
| iter 4 source (campaign commit 1748c11c, integrated: kernel A/B in the serving image and every e2e round; the overlay's `kf_fused_indexer.py`) | pristine + `fused_indexer.kf-iter4-1748c11c.forge.patch` (task example copy; GNU `patch -p1`) | sha256 dc298ecf..., 111,677 B, 2,713 lines |
| driver (historical oracle), graph harness, program.md | `task/driver.py` and `task/program.md` (desensitized), `task/graph_harness.py` (copied) | originals: sha256 1680a017..., 9e6071d0..., 2f71fe2c... |
| overlay with the module-path alias | excerpt: `overlay_fused_indexer_excerpt.py`; the 10-27 fix: `module_path_alias.diff` | original sha256 80d99df7... |
| not shipped | iter 8 source (7e345e35; adds `logits_cfg`: 3-row sibling groups for 12 < rows < 36, multiples of 6; sha256 7237cd62...); iter 10 source (8dcc5a11, campaign best, not integrated: barrier-free wave-ballot top-k rank, still `SIBLING_ROWS = 6`; sha256 6a33ebc9...) and its pristine -> iter 10 forge patch (1,010 lines, 48 KB, sha256 4f51ecd3...); per-iteration KF records of iterations 1-4, 8 and 10 (`publication.json`, `benchmark.json`, `validation.txt`: "Full suite: PASS SNR=100.0dB / Verdict: ALL PASSED", `forge.patch`); campaign config, result and experience records (segment records carry start/end times and LLM cost); the kernel record and the run records (e2e `activation`: `not_confirmed` for llr22, `confirmed` for llr42) | campaign 9518d5d2 |

Provenance: the pristine kernel's glue, the iteration sources and the KF records are derived from Infera 7b1c28bf8, an
unmerged kernel-catalog commit; its later redacted revision renames the overlay package to `infera_kernels` and the
switches to `INFERA_KERNEL_*`, the names the copies here use.

Upstream form: sgl-project/sglang PR #47276 (gfx950 fused indexer logits + top-k, opened 2026-10-29). It is NOT
the KF kernel verbatim: it keeps main's `logits_hist_m`, adds KF's per-row kernel as `logits_hist_s` (used for <= 24
rows only) and the grouped kernel as `logits_hist_grp`, and passes rows-per-request from the host
(`rows // forward_batch.batch_size` on TARGET_VERIFY). Overlaps open PR #45307 (KV-page sharing across MTP rows for
<= 18 rows at >= 96k).
