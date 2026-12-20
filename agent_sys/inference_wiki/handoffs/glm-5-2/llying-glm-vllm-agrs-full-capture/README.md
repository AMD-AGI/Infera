# GLM-5.2 vLLM agrs full capture

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:communication` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:all-gather` `main-kernel:reduce-scatter` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 vLLM v0.34 MI355X DP4 MTP3 synthetic 64k/4k aggregate decode windows; U13 pre-main patch. Nov18 tests on opposite GPU halves.

Original run identities: `A2-r6-agrs5`, `A2-r8-final`, `A2-r8-stock`.

## Results

r6 active AITER custom AG/RS measured 51.49 ms vs historical 52.9 ms step (-2.7%), comm6.10 vs7.8–10.2 ms/step. r8 v3 Gluon + AITER AG/RS vs stock 49.77 vs53.12 ms (C104, −6.3%), 41.29 vs43.62 (C64), 34.45 vs36.38 (C32); combined result, not single-change gain.

Comparison: r6 proves actual active path with observed earlier controls; r8 simultaneous recommended combined config versus stock, three load points. No attribution to batch-gather optimization (earlier r7 packing itself gave no gain).

Validation: r6 196/200 (agrs5), 197/200 v3 comparison; r8 196/200 vs195/200, needle and filler32/32 for recommended. `agrs5-aiter-log.txt` confirms AITER, trace-cat confirms collective kernels.

### Retained output and validation examples

- [001-summary.txt](content/items/artifacts/001-summary.txt)
- [002-agrs5-aiter-log.txt](content/items/artifacts/002-agrs5-aiter-log.txt)
- [003-gate-agrs5.out](content/items/artifacts/003-gate-agrs5.out)
- [004-gate-g3.out](content/items/artifacts/004-gate-g3.out)
- [005-check-agrs5.txt](content/items/artifacts/005-check-agrs5.txt)
- [006-agrs5-dp0.txt](content/items/artifacts/006-agrs5-dp0.txt)
- [007-summary.txt](content/items/artifacts/007-summary.txt)
- [008-check-final.txt](content/items/artifacts/008-check-final.txt)
- [009-check-stock.txt](content/items/artifacts/009-check-stock.txt)
- [010-gate-final.out](content/items/artifacts/010-gate-final.out)
- [011-gate-stock.out](content/items/artifacts/011-gate-stock.out)
- [012-window-final-bench-c32.json](content/items/artifacts/012-window-final-bench-c32.json)
- [013-window-final-bench-c64.json](content/items/artifacts/013-window-final-bench-c64.json)
- [014-window-stock-bench-c32.json](content/items/artifacts/014-window-stock-bench-c32.json)
- [015-window-stock-bench-c64.json](content/items/artifacts/015-window-stock-bench-c64.json)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [016-cuda_communicator.py.diff](content/items/artifacts/016-cuda_communicator.py.diff)
- [017-final_ab.sh](content/items/artifacts/017-final_ab.sh)
- [018-decode_window.py](content/items/artifacts/018-decode_window.py)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `e n=200 errors=0 correct=196/200 (0.980) bad_start=0 gar; {"file": "${WIKI_PATH_001}", "n_req": 104, "window_s": 55.4, "window_start_s": 210.6, "excluded_s` | [001-summary.txt](content/items/artifacts/001-summary.txt) (line 1) |
| `WIKI_PATH_002` | `e n=200 errors=0 correct=197/200 (0.985) bad_start=0 gar; {"file": "${WIKI_PATH_002}", "n_req": 104, "window_s": 57.5, "window_start_s": 211.7, "excluded_s` | [001-summary.txt](content/items/artifacts/001-summary.txt) (line 2) |
| `WIKI_PATH_003` | `e n=200 errors=0 correct=196/200 (0.980) bad_start=0 gar; {"file": "${WIKI_PATH_003}", "n_req": 104, "window_s": 56.3, "window_start_s": 211.3, "excluded_s` | [007-summary.txt](content/items/artifacts/007-summary.txt) (line 1) |
| `WIKI_PATH_004` | `e n=200 errors=0 correct=195/200 (0.975) bad_start=0 gar; {"file": "${WIKI_PATH_004}", "n_req": 104, "window_s": 56.8, "window_start_s": 213.5, "excluded_s` | [007-summary.txt](content/items/artifacts/007-summary.txt) (line 2) |
| `WIKI_PATH_005` | `final c32: {"file": "${WIKI_PATH_005}", "n_req": 32, "window_s": 54.6, "window_start_s": 57.3, "excluded_s": [23.9, 42.9], "n_itl": 32994, "step_p50_ms": 3` | [007-summary.txt](content/items/artifacts/007-summary.txt) (line 3) |
| `WIKI_PATH_006` | `stock c32: {"file": "${WIKI_PATH_006}", "n_req": 32, "window_s": 53.4, "window_start_s": 52.1, "excluded_s": [18.7, 38.7], "n_itl": 29670, "step_p50_ms": 3` | [007-summary.txt](content/items/artifacts/007-summary.txt) (line 4) |
| `WIKI_PATH_007` | `final c64: {"file": "${WIKI_PATH_007}", "n_req": 64, "window_s": 54.9, "window_start_s": 88.6, "excluded_s": [25.9, 44.9], "n_itl": 55744, "step_p50_ms": 4` | [007-summary.txt](content/items/artifacts/007-summary.txt) (line 5) |
| `WIKI_PATH_008` | `stock c64: {"file": "${WIKI_PATH_008}", "n_req": 64, "window_s": 59.3, "window_start_s": 98.5, "excluded_s": [27.2, 45.2], "n_itl": 60690, "step_p50_ms": 4` | [007-summary.txt](content/items/artifacts/007-summary.txt) (line 6) |
| `WIKI_PATH_009` | `R=${R:-${WIKI_PATH_009}}` | [017-final_ab.sh](content/items/artifacts/017-final_ab.sh) (line 6) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- Raw trace/candidate source images outside packup; actual comparison, launch scripts, patch and gate/step outputs present.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-summary.txt](content/items/artifacts/001-summary.txt)
- [002-agrs5-aiter-log.txt](content/items/artifacts/002-agrs5-aiter-log.txt)
- [003-gate-agrs5.out](content/items/artifacts/003-gate-agrs5.out)
- [004-gate-g3.out](content/items/artifacts/004-gate-g3.out)
- [005-check-agrs5.txt](content/items/artifacts/005-check-agrs5.txt)
- [006-agrs5-dp0.txt](content/items/artifacts/006-agrs5-dp0.txt)
- [007-summary.txt](content/items/artifacts/007-summary.txt)
- [008-check-final.txt](content/items/artifacts/008-check-final.txt)
- [009-check-stock.txt](content/items/artifacts/009-check-stock.txt)
- [010-gate-final.out](content/items/artifacts/010-gate-final.out)
- [011-gate-stock.out](content/items/artifacts/011-gate-stock.out)
- [012-window-final-bench-c32.json](content/items/artifacts/012-window-final-bench-c32.json)
- [013-window-final-bench-c64.json](content/items/artifacts/013-window-final-bench-c64.json)
- [014-window-stock-bench-c32.json](content/items/artifacts/014-window-stock-bench-c32.json)
- [015-window-stock-bench-c64.json](content/items/artifacts/015-window-stock-bench-c64.json)
- [016-cuda_communicator.py.diff](content/items/artifacts/016-cuda_communicator.py.diff)
- [017-final_ab.sh](content/items/artifacts/017-final_ab.sh)
- [018-decode_window.py](content/items/artifacts/018-decode_window.py)
