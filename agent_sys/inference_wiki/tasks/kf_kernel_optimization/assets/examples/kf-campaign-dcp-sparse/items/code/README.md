# items/code - what each file is

| file | what | why / how to use |
|---|---|---|
| `dcp_sparse.kf-iter5-6af13db6.integrated.patch` | KF iterations 1+4+5 cumulative vs the pristine `dcp_sparse_kernel.py` (copy of sglang 93034eba91 `kernels/ops/attention/dsa/triton_sparse_mla_decode.py` + the DCP entry) | the version that ran e2e (kdc1, kdg1). Adds the wide-head DCP path (`_use_dcp_wide_decode`, `_launch_dcp_wide`, `_dcp_overflow_splits`) and the `SPLIT_S / N_FULL / N_ROWS / Q_ONE_LOAD / ROW_SCALE_SELECT` constexprs of `_sparse_mla_fused_kernel`. Verified: applying it to the pristine reproduces commit 6af13db6 exactly. |
| `dcp_sparse.kf-iter5-to-iter8-cabd158e.delta.patch` | iteration 8 on top of iteration 5 | the campaign best (1.691238 vs 1.639143 KF score), never integrated: `MIN_ITERS` trip-count floor (folds pipeline guards) + `LSE_AFTER_OUT`. Verified: maps 6af13db6 -> cabd158e exactly. |
| `overlay_dcp_sparse_excerpt.py` | the DCP sparse hook of the decode overlay (desensitized: `INFERA_KERNEL_*`, log prefix `[infera-kernels]` as in the integrated overlay) | how the candidate replaced `triton_sparse_mla_decode_splitk` on the DCP call shape only, with fallback-on-exception and a one-time CHECK. Full overlay mechanism: handoff kf-overlay-integration. |
| `task/program.md` | KF program for this campaign | objective, call path (dsa_backend.py:3632 in 93034eba91), shapes and P-weights, baseline table, correctness (SNR 30 + LSE 0.05), modification rules |
| `task/driver.py` | KF driver (protected oracle) | correctness / `--bench-mode` / `--profile-run` contract; synthetic seeded inputs; fp32 reference with LSE; CUDA-graph timing over 8 KV shards. Needs KernelForge's example `graph_harness.py` (same file as in handoff kf-campaign-sparse-mla) |
| `task/campaign.env` | `KERNEL_FILE FELLOW SNR TARGET_FUNCTIONS` | sourced by the launcher (`items/command` step 2) |

Not copied (size or no new information): the pristine and candidate kernel files (55-67 KB each; the pristine is the sglang
93034eba91 file with its imports made standalone + the `dcp_sparse_mla_decode` entry; candidate = pristine + patches), KF's `graph_harness.py` (identical to the sparse-MLA task's,
md5 a86ce366e3e712715533be4452c4a8c8), per-iteration `benchmark.json` (numbers are in `items/result/iterations.csv`).
