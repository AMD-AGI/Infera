# GLM-5.2 effective concurrency alignment

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:capacity` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `model:glm-5-2` `moe:routed` `precision:mxfp4` `role:diagnostic` `scope:di` `stage:all`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/agentx_experiment_review/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

September 22 GLM-5.2 SGLang P8D8 MI355X, original alignment packup includes baseline configuration, benchmark command/export and accounting audit. Source yihou reference summarized with observed differences, not a causal optimization claim.

Original run identities: `agentx-c80-aligned`, `earlier agentx-c80-hicache reference`.

## Results

Aligning benchmark contract changed nominal C80 actual effective concurrency from 43.55 to61.63 and decode from23.59 to34.68; reference C80 effective total63.99/decode37.72. Successful aligned 3600-second profiling had 9,724 completed, zero formal errors, 13 boundary cancellations. Different durations/actual in-flight load invalidate treating earlier nominal C80 scores as a controlled cluster comparison.

Comparison: Compare nominal C, warmup, duration, trace, phase, active GPU denominator, actual effective total/P/D concurrency and workload mix; separate aligned full-window run from shorter earlier test.

Validation: Surviving raw official AgentX JSON, AIPerf profile export, benchmark command, manifests, comparison and accounting audit provide a repeatable score/input-contract check. No cross-cluster gain is attributed.

### Retained output and validation examples

- [005-agentx_conc80.json](content/items/artifacts/005-agentx_conc80.json)
- [006-profile_export_aiperf.json](content/items/artifacts/006-profile_export_aiperf.json)
- [007-benchmark_command.txt](content/items/artifacts/007-benchmark_command.txt)
- [008-workload_distribution_summary.txt](content/items/artifacts/008-workload_distribution_summary.txt)
- [011-RESULT.zh-CN.md](content/items/artifacts/011-RESULT.zh-CN.md)
- [012-RESULT.zh-CN.md](content/items/artifacts/012-RESULT.zh-CN.md)
- [013-RESULT.zh-CN.md](content/items/artifacts/013-RESULT.zh-CN.md)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [003-aligned-config-differences.json](content/items/artifacts/003-aligned-config-differences.json)
- [007-benchmark_command.txt](content/items/artifacts/007-benchmark_command.txt)
- [009-config.phase-c-aligned.sh](content/items/artifacts/009-config.phase-c-aligned.sh)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `"yihou_config": "${WIKI_PATH_001}",` | [003-aligned-config-differences.json](content/items/artifacts/003-aligned-config-differences.json) (line 17) |
| `WIKI_PATH_002` | `"aus_aligned_config": "${WIKI_PATH_002}"` | [003-aligned-config-differences.json](content/items/artifacts/003-aligned-config-differences.json) (line 18) |
| `WIKI_PATH_003` | `imeout=10 -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=${WIKI_PATH_003}"` | [003-aligned-config-differences.json](content/items/artifacts/003-aligned-config-differences.json) (line 38) |
| `WIKI_PATH_004` | `"runtime_root": "${WIKI_PATH_004}",` | [004-aligned-raw-artifacts-manifest.json](content/items/artifacts/004-aligned-raw-artifacts-manifest.json) (line 2) |
| `WIKI_PATH_005` | `s --endpoint-type chat --streaming --model glm5.2-mxfp4 --tokenizer ${WIKI_PATH_005} --concurrency 80 --benchmark-duration 3600 --stats-interval 30 --rando` | [007-benchmark_command.txt](content/items/artifacts/007-benchmark_command.txt) (line 1) |
| `WIKI_PATH_006` | `${WIKI_PATH_006} profile --scenario inferencex-agentx-mvp --url http://192.0.2.1:28000 --endpoint /v1/chat/completions --endpoint-type chat --streaming --m` | [007-benchmark_command.txt](content/items/artifacts/007-benchmark_command.txt) (line 1) |
| `WIKI_PATH_007` | `:29001/metrics http://192.0.2.2:29002/metrics --output-artifact-dir ${WIKI_PATH_007} --public-dataset semianalysis_cc_traces_weka_062126` | [007-benchmark_command.txt](content/items/artifacts/007-benchmark_command.txt) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-aligned-accounting-audit.json](content/items/artifacts/001-aligned-accounting-audit.json)
- [002-aligned-comparison.json](content/items/artifacts/002-aligned-comparison.json)
- [003-aligned-config-differences.json](content/items/artifacts/003-aligned-config-differences.json)
- [004-aligned-raw-artifacts-manifest.json](content/items/artifacts/004-aligned-raw-artifacts-manifest.json)
- [005-agentx_conc80.json](content/items/artifacts/005-agentx_conc80.json)
- [006-profile_export_aiperf.json](content/items/artifacts/006-profile_export_aiperf.json)
- [007-benchmark_command.txt](content/items/artifacts/007-benchmark_command.txt)
- [008-workload_distribution_summary.txt](content/items/artifacts/008-workload_distribution_summary.txt)
- [009-config.phase-c-aligned.sh](content/items/artifacts/009-config.phase-c-aligned.sh)
- [011-RESULT.zh-CN.md](content/items/artifacts/011-RESULT.zh-CN.md)
- [012-RESULT.zh-CN.md](content/items/artifacts/012-RESULT.zh-CN.md)
- [013-RESULT.zh-CN.md](content/items/artifacts/013-RESULT.zh-CN.md)
- [014-aligned-comparison.md](content/items/artifacts/014-aligned-comparison.md)
