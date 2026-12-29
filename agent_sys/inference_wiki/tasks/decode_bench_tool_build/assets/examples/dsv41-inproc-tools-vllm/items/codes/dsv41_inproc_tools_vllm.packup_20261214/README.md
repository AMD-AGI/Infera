# dsv41_inproc_tools_vllm.packup_20261214

The original `kit/` was copied on 2026-12-14 from Infera commit
`02a3ff5f880bb4be0e228e682e2f9b6a4557637a`, path `maintainer/inproc_bench_20261125/`, restricted to what the vLLM tools
need: `README.md`, `VALIDATION.md`, `PLAN_parity.md`, `.gitignore`, `common/`, `tests/`, `sglang_inproc/bench/`
(imported by `tests/test_kits.py` only), `vllm_inproc/`. Excluded: `__pycache__/`, `.ruff_cache/`,
`vllm_inproc/tool3_spec_step/results_20261126_*` (overlay A/B runs of a later KF topic, 13 MB), `research/`
(read-only upstream source copies), `sglang_inproc/{tool2_perop,tool3_spec_step,presets,scripts}` (the SGLang tools:
pre-port version; the SGLang 1.0 nightly port is in Wiki Handoff `dsv41-decode-bench-tool-nightly`).

| where | what | read first |
|---|---|---|
| `kit/vllm_inproc/tool3_spec_step/` | tool3: DSpark whole-step bench + profiling, server reference, gates, CPU tests | `README.md`, then `PARITY_tool3_vllm.md` (84 rows: GLM-5.2 feature -> vLLM port, engine facts V1-V7, GPU validation, equivalence vs `vllm serve`) |
| `kit/vllm_inproc/tool3_spec_step/results_20261125/` | the 2026-11-25 GPU points (result / config / resolved-engine JSONs, server comparison JSON, shape-A profile summaries and two 0.39 MB chrome traces) | `shapeA_top_kernels.md` |
| `kit/vllm_inproc/tool2_perop/` | tool2: per-op micro-bench, `--full-step`, `--trace`, shape export | `README.md`, `PARITY_tool2_vllm.md` (54 rows, GPU evidence) |
| `kit/vllm_inproc/{bench,presets,scripts}/` | engine-step bench, forward bench, offline LLM, their presets and launchers | `kit/vllm_inproc/README.md` |
| `kit/common/` | container helpers (`lib.sh`), redaction, provenance, stats, generic gate | `lib.sh` header |
| `kit/VALIDATION.md` | kit-level GPU validation and the bugs table | |

The kit guards were adapted for publication: containers must be named `wiki-artifact-inproc-*` and carry the docker label
`owner=wiki-artifact`, and `WORK_DIR` and `CACHE_DIR` must lie under a `wiki-artifact` directory (`common/lib.sh`
`kit_maintainer_path`). Historical `maintainer` identifiers remain in file and function names (for example `profiling_maintainer.py`,
`result_maintainer.json` and `kit_maintainer_path`) and in comments, for tracing to the source commit.

Public projection: owner-specific paths, container names and launcher defaults were adapted. The per-point measurements retain the recorded values.
