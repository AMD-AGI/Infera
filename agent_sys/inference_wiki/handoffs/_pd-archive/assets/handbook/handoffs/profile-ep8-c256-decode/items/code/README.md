# Code items

| file | what | why | how |
|---|---|---|---|
| `graph_visibility_probe.py` | model-free probe: 3-kernel body (bf16 gemm, elementwise chain, reduction) captured into a `torch.cuda.CUDAGraph`, replayed 20x under `torch.profiler` | settles "does per-kernel attribution survive graph replay on this ROCm/torch?" in seconds, before a multi-minute model start | `python3 graph_visibility_probe.py --mode eager` then `--mode graph`; repeat 5x per setting on an idle GPU; compare `num_distinct_gpu_entries` and per-kernel counts (copied unchanged from the pack-up apart from the file name) |
| `top_ops_row_classification.py` | extract of the profiling module's ranking logic | excludes `record_function` annotation rows that double-count kernels | call `rank_rows(prof)` after `prof.stop()` and report `top_by_self_device_time_device_kernels_only` |

The full profiling module (window start/stop latch, per-runner DeviceTimer attach, SGLang-style trace filename,
meta json) lives in the in-process bench repo (published as `sglang_decode_internal_bench_and_profiling`), commit
`23f472d2` "Add opt-in profiling to the internal GLM-5.2 decode bench": `bench/profiling_*.py` (473 lines, new) plus 6
guarded hunks (45 lines) in `bench/profile_decode.py`. See `handoff:tool-inprocess-step-bench`.
