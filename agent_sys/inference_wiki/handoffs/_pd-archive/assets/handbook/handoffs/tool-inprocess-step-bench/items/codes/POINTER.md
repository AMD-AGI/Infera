# Pointer: in-process whole-step decode bench (tool 3)

## Origin

- Repository: an internal SGLang bench-script repository (personal development branch), tool
  directory `sglang_decode_internal_bench_and_profiling/`.
- Commits: `4d982fa0` (code first in git, 2026-09-10), `23f472d2` (profiling), `fd063cab`
  (consolidation of three divergent copies into one tool dir, 2026-09-15), `bce29162` (heterogeneous
  ISL, 2026-09-15; last tool commit, the version copied here).
- Pinned engine: SGLang fork `402df1e1e453e1e85ec0f5ac4052d36598cc691a`, AITER
  `2c71811b32c8ce2e1266aedaec199df7d90f597d`, torch 2.9.1+rocm7.2.0, triton 3.7.0, FlyDSL 0.3.2,
  ROCm 7.2, MI355X (gfx950).
- Port: forked at `bce29162` on 2026-10-08 and ported to SGLang `a9fb1c3238` (v0.5.19-based tree);
  API hunks in `patches/port_sglang_a9fb1c3238.patch`.

## What is copied here (`sglang_decode_internal_bench/`)

Logic unchanged; only names and host-specific values rewritten for desensitization.

| copy | original | role |
|---|---|---|
| `bench/profile_decode.py` | same | entry point: CLI, `server_cli`, `create_workers`, `initialize_kv`, `allocate_batch`, `bootstrap`, `run_rank`, `main` |
| `bench/batch_state.py` | same | `DecodeAccounting`, `count_graph_executions`, `required_token_capacity`, `validate_kv_layout`, `validate_worker_progress` |
| `bench/topology.py` | same | `DecodeTopology`, `prepare_dp_metadata`, `rank_progress_signature`, `validate_rank_progress`, `aggregate_rank_summaries` |
| `bench/isl_spec.py` | same | `--input-len-spec` parser/generator (uniform / bimodal / normal / list) |
| `bench/profiling_ext.py` | `bench/profiling_<suffix>.py` | `ProfileSession`: torch.profiler window, DeviceTimer per runner, capture inventory, top-ops tables |
| `bench/compare_server.py` | same | fixed-wave comparison mode with optional fake-server-style zero KV + one-hot draft state |
| `bench/check_compare_paths.py` | same | graph / eager numerical path check (2 steps) |
| `scripts/create_container.sh` | same | pinned container + four host fixes |
| `scripts/run_decode.sh`, `scripts/run_profile.sh` | same | one point / one profiled point with provenance |
| `scripts/verify_point.py`, `scripts/collect_sweep.py` | same | gates |
| `scripts/graph_visibility_probe.py` | same | model-free hipGraph profiler visibility probe |
| `scripts/equivalence_smoke.sh` | same | `--profile`-absent byte-compatibility smoke |
| `scripts/sweeps/run_tp8_ep{8,1}_dpa.sh` | same | published sweeps |
| `tests/test_{batch_state,comparison,isl_spec,topology}.py` | `tests/test_*_<suffix>.py` | CPU unit tests (60 passed + 40 subtests) |

Not copied: the 10-08 port's `bench/shape_capture.py` (251 lines; opt-in capture of module args,
attention backend, Triton launches and DSA indexer helpers at one measured step), DeviceTimer per-call
`samples`, and `--eager-window START NUM` (a second, eager profiler window). See the port patch header.

## Rewrites applied in the copy

| original | copy |
|---|---|
| personal suffix on output files (`result_<suffix>.json`, `rank_N_<suffix>.json`, ...) | `_kb` (`result_kb.json`, ...) |
| container name with a personal prefix, regex `^<prefix>-` | `kb-glm52-decode`, regex `^kb-` |
| default image digest | `IMAGE=${IMAGE:?...}` (required) |
| default model path | `MODEL=${MODEL:-${MODEL_DIR:?...}}` |
| host scratch dirs for the AITER CSV copy and synthesized passwd/group | `${HOST_SCRATCH:?...}/glm52-aiter-configs`, `${HOST_SCRATCH}/glm52-nss` |
| in-container HOME / JIT / HF dirs with a personal prefix | `/tmp/kb-...` |
| cluster job-exec / node-guard comments | generic wording |
| `collect_sweep.py` import of the pre-rename module `verify_point_<suffix>` (ImportError as committed) | `from verify_point import check` |

## Hygiene note

`sglang_decode_internal_bench/bench/__pycache__/` holds four EMPTY `.pyc` files created when the unit
tests were re-run on this copy (a test spawns a child interpreter without `-B`). They carry no content;
delete that directory before publishing.
