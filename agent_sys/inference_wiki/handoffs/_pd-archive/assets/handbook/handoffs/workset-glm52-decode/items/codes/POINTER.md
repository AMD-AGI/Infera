# POINTER — where the GLM-5.2 decode workset and its code live

## Original location (team repo)

- Repository: AMD-AGI/Infera, branch `dev/pd_opt/glm_5.2_agentx`, commit `9701acfa`
  ("GLM-5.2 decode-leg operator workset (flashinfer-bench) + handoff").
- Path: `<owner-dir>/glm52.decode-side-prefill-shapes.<owner>_20261008/phase2-workset/` (a per-owner workspace
  directory in that repo), containing:
  - `HANDOFF.md` — the phase-2 handoff (deployment pin, batch/context model, bs=4 table, TODO-1..5).
  - `scripts/gen_workset.<owner>.py` — the generator (copied here as `gen_workset.py`).
  - `scripts/analyze_sweep.<owner>.py` — the analyzer (copied here as `analyze_sweep.py`).
  - `scripts/serial-sweep.<owner>.sh` — serial point runner (not copied; superseded by the batch runner in the pack-up).
  - `dataset/` — 13 definitions, 13 workload files, 28 blobs, `glm52_workload_meta.json` (the 76 MB MoE scale blob
    is not committed; regenerate with the generator, md5 `3619ef0f928df3d5a8ca72bd2f470b29`).
  - `decode-bench.all-phase2.<owner>.diff` — the bench-fork diff (phase-2 additions to the in-process decode bench).
- Phase-1 helper `kernel_shapes.<owner>.py` lives in the sibling `scripts/` directory of the same workspace
  (copied here as `kernel_shapes.py`).
- Pack-up `glm52.decode-workset.packup_20261019` (measured points, analysis, references, batch runner, REPORT /
  REPRODUCE / notes) was kept on the shared filesystem of the cluster, not in git. Its `scripts/build_report`,
  `scripts/run_references`, `batch/batch-job`, `batch/verify_point` are not copied here; REPRODUCE commands are
  summarized in `../command`.

## The bench that produced the profiles

The in-process (scheduler-free) GLM-5.2 decode bench, repo `infera.dev.<owner>.sglang.bench.fast.script`,
directory `sglang_decode_internal_bench_and_profiling` @ `bce29162`, forked for phase 2 (see handoff:tool-inprocess-step-bench).
Phase-2 fork changes: (a) no-arg `initialize_*_config()`; (b) `get_model().is_startup_weight_load_overlap`;
(c) `can_run_decode_cuda_graph` set in `topology.prepare_dp_metadata` (without it graphs are captured but never
replayed); (d) opt-in shape capture `bench/shape_capture_*.py`; (e) DeviceTimer per-call `samples`;
(f) `--eager-window START NUM` (second profiler window, eager).
Shipped elsewhere: (a)-(d) via `handoff:profile-decode-side-prefill-shapes` items/code. Never shipped: (e) and (f);
`analyze_sweep.py` needs both (`profile/eager/*.trace.json.gz`, `v["samples"]`), so use a separate eager run and the
DeviceTimer aggregate, or re-implement them (smoke one point first).
Its output files carry a per-owner suffix (`config<suffix>.json`, `steps_rank_0<suffix>.jsonl`,
`profile/device_timer_rank_0<suffix>.json`); `analyze_sweep.py` takes it from `BENCH_FILE_SUFFIX`.

## Files in this directory

| file | origin | changed? |
|---|---|---|
| `gen_workset.py` | phase-2 generator | docstring + one NOTE comment on the wrong MoE quant rule; logic identical (diffed) |
| `analyze_sweep.py` | phase-2 analyzer | import path of kernel_shapes and file suffix via env; logic identical |
| `kernel_shapes.py` | phase-1 helper | docstring only |
| `live_batch_hist.py` | NEW for this handoff | not run on GLM-5.2 (tested on a synthetic log only) |
| `moe_mxfp4_oracle_fix.py` | rule A from the exported workset, rule B from the KF moe_mxfp4 task driver | extracted functions |
| `fib_rocm_validate.sh` | REPRODUCE §3 of the pack-up | paths -> arguments |
| `example_definition_sparse_mla.json` | exported dataset | unchanged |
| `example_workloads_sparse_mla.head.jsonl` | exported dataset | first 2 lines |
| `glm52_workload_meta.excerpt.json` | exported dataset | truncated to two workloads |

## Downstream consumers

KernelForge task directories for sparse_mla, indexer, moe_mxfp4 copied their `data/` blobs from this dataset
(md5-checked) and their scored cases (T60_bs10, T72_bs12) and unscored cases (T48_bs8, T84_bs14) from its batch
model; the kernel catalog's `environments/kf-workset.json` records it as the input environment
(handoff:kf-campaign-sparse-mla, handoff:kf-campaign-indexer, handoff:kf-campaign-moe-mxfp4).
