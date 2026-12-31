# Pointer: tool 2 (per-operator micro-bench) code
Owner: a teammate's team repo; we did not author or run it (second-hand, code-read).

| item | value |
|---|---|
| repo | GitHub `AMD-AGI/AKLR` (public). Its commit `9a296161` holds the `aklr/benchmarks/models/` tree of `33689332` byte for byte; the other commits in both tables come from an internal predecessor repository |
| newest read | commit `33689332` (2026-10-30, "#120 ship AKLR inside amd-aiter"), path `aklr/benchmarks/models/` |
| main at clone time | `82dd439d` (2026-09-09), path `benchmarks/models/glm52/` under the package directory later renamed `aklr/` (single-model `common.py` era) |
| public check (2026-12-29) | `gh api repos/AMD-AGI/AKLR/contents/aklr/benchmarks/models?ref=9a296161` lists `glm52`, `kimi_k3`, `deepseekv4`, `muse_spark`; AKLR `main` no longer has this path (404) |
| deleted on the remote | the teammate feature branches that first carried the tool (decode bench, real weights, EP, harness); stale `origin/*` refs remain in an older clone |
## Version history (commit, date, change)
| commit | date | change |
|---|---|---|
| b238e6fc | 2026-08-26 | GLM-5.2 per-operator decode micro-bench (README, common.py 694 lines, profile_decode.py) |
| f4fdda82 / 20f78576 (#8) | 2026-08-27 | per-operator prefill micro-bench |
| b0e9ed80 | 2026-08-27 | `--profile-op`: eager torch-profiler per op -> kernels + dispatched ops (later dropped from the main line by 83e2e770) |
| 86795b01 / bf607a2d (#9) | 2026-08-29 | real weights by default |
| 28d1b2be (#16) | 2026-09-03 | cold-weight rotation |
| 87fe7864 / 679a8d8f | 2026-09-06 | nine GLM-5.2 reports dated 2026-09-03 added, then dropped |
| 2fa9e2f8 | 2026-09-09 | EP (`--ep-size`, mori a2a) |
| a3887a35 (#31) / 9ad06e64 (#34) | 2026-09-15/16 | MTP; SGLang initializer compat |
| 65b2f2925 / f8e51bedd / d40a303a7 | 2026-10-17..19 | proxy SGLang routed entry points for export; DeepSeek-V4-Pro decode sweep + top-kernel ranking; V4-Flash top-5 definitions |
| 79c421825 | 2026-10-21 | `--export-only` (one eager forward per CONC) |
| 0cef4f2e3 (#117) | 2026-10-28 | rename to AKLR |
## Files in this directory
| file | what | provenance |
|---|---|---|
| `sglang_bench.key.py` | graph timing (`bench`, `_capture`), eager timing, seeded balanced routing, lockstep checks, `prepare_decode` | verbatim excerpt of `aklr/benchmarks/models/sglang_bench.py` @33689332 (Apache-2.0, AMD copyright header kept) |
| `model_bench_glm52.key.py` | op capture (`record_inputs`, `make_call`), cold-weight ring (`rotated_calls`), layer kinds (`Layers`), `TREE`/`RESIDUALS`/`LEAVES`, roll-up (`add_residuals`, `leaf_totals`) | verbatim excerpt of `aklr/benchmarks/models/glm52/model_bench.py` @33689332 |
| `kernel_breakdown.key.py` | Kineto per-row calibration and top-5 target ranking (`TimedRow`, `Ranking`) | verbatim excerpt of `aklr/benchmarks/models/kernel_breakdown.py` @33689332 |
| `new_model_bench_skeleton.py` | the per-model parts to write for a new model | **ours, not run**; derived from the glm52 and deepseekv4 ports |

The excerpts are for reading the mechanism; to run the tool, check out AMD-AGI/AKLR at `9a296161` (the excerpts
import siblings that are not copied). Files over 1 MB and data dumps were not copied.

License provenance: the historical AKLR repository LICENSE and file headers at
`02f6bc00` identify Apache-2.0 for `sglang_bench.py` and
`glm52/model_bench.py` (which carries SGLang attribution), and MIT for
`kernel_breakdown.py`. The archive records the excerpt source revision
`33689332`; that exact revision was unavailable for reinspection. The
license and attribution are preserved from the historical source headers.
