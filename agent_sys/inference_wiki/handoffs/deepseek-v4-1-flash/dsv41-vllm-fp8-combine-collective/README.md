# DeepSeek-V4.1 vLLM native FP8 combine collective qualification

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:inprocess` `model:deepseek-v4-1-flash` `attention:csa2` `attention:swa` `moe:routed` `engine:vllm` `hardware:mi355x` `scope:aggregated` `layout:aggregated` `goal:reduce-tpot` `stage:d` `stage:p` `bottleneck:communication` `method:precision` `main-kernel:reduce-scatter`

**Primary evidence** [Selected source projection](content/README.md)

**Producing task** [Related Wiki Task](../../../tasks/serving-experiment/README.md)

## Purpose

Measure corrected FP8 combine against BF16 summation through the actual communicator, including graph correctness.

## Run and environment

2026-12-15 source #72385, vLLM ROCm nightly 44d15cc43, exact corrected commit 938ddf9691f0f6405e519dbc7a83d3cd0b11f0dd, MI355X, 2 ranks on one node for timing, 2/4 ranks for distributed checks, hidden 5120 BF16 uniform rows, CUDA events over 50 iterations, graph replays ten captured calls.

[Recorded environment](content/items/env/environment.md).

### Additional run details

`a04-c6-c768`, `c30 gate`, `upstream #72385 commit938ddf9691, unit and events`.

## Results

Corrected #72385 commit 938ddf9691 measured graph BF16→FP8 combine in μs: 119.1→78.5 (512 rows/rank), 336.2→189.5 (1536), 843.4→452.6 (4096), 3379.6→1756.9 (16384). Repeat runs agreed within 2.4%. Eight GPU tests passed on the exact implementation: real CudaCommunicator 2-/4-GPU checks against FP32 sums and BF16 reduce-scatter within the contract bound, graph replay/new inputs bit-identical to eager, disabled and batch-invariant behavior unchanged. Eager small 64-row performance regresses; use a validated cutoff.

[Selected measured data](content/items/result/summary.json).

### Additional checks

The same #72385 graph comparison measured 34.2 to 22.1 μs at 64 rows per rank. Eager execution at that shape instead rose from 34.1 to 64.1 μs. The earlier c30 model gate belongs to a prototype, separate from the corrected commit.

## Reproduction

Use [vLLM #72385](https://github.com/vllm-project/vllm/pull/72385) exact corrected code and `tests/distributed/test_moe_fp8_combine.py`. Enable `VLLM_MOE_AG_RS_FP8_COMBINE=1` with an applicable token threshold (`VLLM_MOE_AG_RS_FP8_COMBINE_MIN_TOKENS`). Compare true communicator outputs to exact FP32 and BF16 reduction bounds, graph replay with new input and matched timing across token counts.

### Additional replay inputs

Run the two-rank communicator at hidden size 5,120 and compare graph replay against BF16 reduce-scatter for each row count. Repeat the graph with new inputs and compare the sums against the numerical bounds.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `sys.path.insert(0, os.environ["WIKI_PATH_001"])` | [002-fp8_combine_g_test.py](content/items/artifacts/002-fp8_combine_g_test.py) (line 28) |
| `WIKI_PATH_002` | `W=${WIKI_PATH_002}` | [003-fp8_combine_g_test.sh](content/items/artifacts/003-fp8_combine_g_test.sh) (line 5) |
| `WIKI_PATH_003` | `W=${WIKI_PATH_003}; source $W/scripts/env.sh` | [008-pr_bench_72385.sh](content/items/artifacts/008-pr_bench_72385.sh) (line 10) |

## Limitations

The native AITER custom AG/RS branch retains precedence where eligible, and those specific FULL graph dispatches were not covered by the source test. This is a collective-only positive result. The exact updated PR has no isolated PD P/D switch benefit.

### Additional scope limits

The FP8 path regresses at 64 eager rows. The c30 gate covers an earlier prototype, separate from the corrected #72385 graph test.

Latest standalone raw event table lives in retained source PR body; original console stream may be absent. No isolated positive DSv4.1 D E2E throughput established.

## Evidence

- [Source manifest and artifact hashes](SOURCE.json)
- [Retained source artifact: source-pr72385.md](content/items/result/source-pr72385.md)

### Additional measurements and inputs

- [Recorded result and validation scope](content/result.json)
- [001-fp8_combine_g.py](content/items/artifacts/001-fp8_combine_g.py)
- [002-fp8_combine_g_test.py](content/items/artifacts/002-fp8_combine_g_test.py)
- [003-fp8_combine_g_test.sh](content/items/artifacts/003-fp8_combine_g_test.sh)
- [004-cr-001-c30-gate-summary.txt](content/items/artifacts/004-cr-001-c30-gate-summary.txt)
- [005-unit-0741-pr72385-unit-pr.log.txt](content/items/artifacts/005-unit-0741-pr72385-unit-pr.log.txt): a failed unit-test attempt, not a test result. pytest stopped while loading vLLM's `tests/conftest.py`, which imports `tblib`, a module missing from that environment, so no test ran. The eight passing tests are recorded in the PR body excerpt 006 (source lines 41-46).
- [006-72385-after-1215.md.excerpt.txt](content/items/artifacts/006-72385-after-1215.md.excerpt.txt)
- [007-bench_72385_combine.py](content/items/artifacts/007-bench_72385_combine.py)
- [008-pr_bench_72385.sh](content/items/artifacts/008-pr_bench_72385.sh)
