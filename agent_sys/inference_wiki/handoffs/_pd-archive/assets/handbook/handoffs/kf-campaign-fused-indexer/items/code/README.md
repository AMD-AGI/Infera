# Code items: KF campaign for the gfx950 fused decode indexer

| file | what | why it is here | how to use |
|---|---|---|---|
| `task/program.md` | the guidance KF read (objective, the 4 HIP nodes, shapes, baseline, exactness gate, modification rules) | template for a selection-op task with an exact oracle | copy, replace the call path / shapes / baseline for your op |
| `task/campaign.env` | `KERNEL_FILE`, `FELLOW=hip-fellow`, `SNR=60.0`, `TARGET_FUNCTIONS` (the public function, `modules`, `Workspace`, the four `SRC_*` HIP source strings) | shows how a JIT-built multi-kernel HIP op is exposed to KF: the CUDA sources are Python string constants in one file | `source` it in the launcher (see `items/command`) |
| `task/driver.py` | protected oracle + bench + profile driver (KF contract: `case_snr:` / `SNR:` / `case_ms:` / `median_ms:`) | exact-set + K-write-bytes oracle against the image's own production kernels; graph timing over 4 index pools | `python driver.py`, `python driver.py --bench-mode`, `--profile-run`; needs the serving image (sglang + aiter) and `fused_indexer_kernel.py` next to it |
| `task/graph_harness.py` | KF's example CUDA/HIP graph timing harness (capture + dirty/verify guard), byte-identical to the one in the sparse-MLA task | the driver imports it | keep next to `driver.py` |
| `fused_indexer.kf-iter4-1748c11c.forge.patch` | KF patch pristine -> iteration 4 (commit 1748c11c), the INTEGRATED version (all e2e numbers belong to it) | the kernel content: rank-ordered per-row logits with prefetch pipeline, sibling-group logits kernel `logits_hist_grp<16,12,6>`, gated histogram flush, `prank_fit_g` for top-k | `patch -p1 < ...` onto the pristine `fused_indexer_kernel.py` (blank context lines are stored without the leading space, so use GNU `patch`; verified: the result has sha256 dc298ecf..., the catalog's iter-4 source) |
| `POINTER.md` | where the pristine kernel, iteration 10 (campaign best, 8dcc5a11, not integrated) and the KF records live | iteration 10 is the recommended next candidate but was never run end to end | fetch from the kernel catalog |
| `overlay_fused_indexer_excerpt.py` | the overlay part that swaps `Gfx950FusedIndexer.run` at import time, with gate, guard, live CHECK, decision log, both module paths | the integration route that ran in every e2e round here | put on `PYTHONPATH` with its `sitecustomize.py`, set `INFERA_KERNEL_FUSED_INDEXER=1` (redacted switch name) |
| `module_path_alias.diff` | the 10-27 fix: second import target for the older sglang module layout + double-patch guard | without it the switch was a silent no-op (llr22) | apply to an overlay that targets only one layout |

All copies are desensitized (switch/package names, paths); kernel and driver logic are unchanged.
