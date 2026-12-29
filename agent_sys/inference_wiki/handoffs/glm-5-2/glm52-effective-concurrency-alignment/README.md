# GLM-5.2 SGLang effective concurrency audit of nominal C80 runs

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:capacity` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:analysis` `model:glm-5-2` `moe:routed` `scope:di` `stage:all`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/agentx_experiment_review/README.md).

## Purpose

Determine whether runs labeled C80 actually offered equivalent load.

## Run and environment

September 22 GLM-5.2 SGLang P8D8 MI355X, original alignment packup includes baseline configuration, benchmark command/export and accounting audit. Source maintainer reference summarized with observed differences, not a causal optimization claim. The AgentX timing used simulated acceptance 3.61.

Original run identities: `agentx-c80-aligned`, `earlier agentx-c80-hicache reference`.

## Results

Aligning benchmark contract changed nominal C80 actual effective concurrency from 43.55 to 61.63 and decode from 23.59 to 34.68; reference C80 effective total 63.99/decode 37.72. Successful aligned 3600-second profiling had 9,724 completed, zero formal errors, 13 boundary cancellations. Different durations/actual in-flight load invalidate treating earlier nominal C80 scores as a controlled cluster comparison.

Comparison: Compare nominal C, warmup, duration, trace, phase, active GPU denominator, actual effective total/P/D concurrency and workload mix; separate aligned full-window run from shorter earlier test.

Validation: Surviving raw official AgentX JSON, AIPerf profile export, benchmark command, manifests, comparison and accounting audit provide a repeatable score/input-contract check. No cross-cluster gain is attributed.

### Retained output and validation examples

- [005-agentx_conc80.json](content/items/artifacts/005-agentx_conc80.json)
- [006-profile_export_aiperf.json](content/items/artifacts/006-profile_export_aiperf.json)
- [007-benchmark_command.txt](content/items/artifacts/007-benchmark_command.txt)
- [008-workload_distribution_summary.txt](content/items/artifacts/008-workload_distribution_summary.txt)
- [011-RESULT.md](content/items/artifacts/011-RESULT.md)
- [012-RESULT.md](content/items/artifacts/012-RESULT.md)
- [013-RESULT.md](content/items/artifacts/013-RESULT.md)

## Reproduction

Recover the aligned command and phase boundaries. Recompute effective total and decode concurrency from completed work. Count the 13 boundary cancellations separately.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [003-aligned-config-differences.json](content/items/artifacts/003-aligned-config-differences.json)
- [007-benchmark_command.txt](content/items/artifacts/007-benchmark_command.txt)
- [009-config.phase-c-aligned.sh](content/items/artifacts/009-config.phase-c-aligned.sh)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `"maintainer_config": "${WIKI_PATH_001}",` | [003-aligned-config-differences.json](content/items/artifacts/003-aligned-config-differences.json) (line 17) |
| `WIKI_PATH_002` | `"cluster_b_aligned_config": "${WIKI_PATH_002}"` | [003-aligned-config-differences.json](content/items/artifacts/003-aligned-config-differences.json) (line 18) |
| `WIKI_PATH_004` | `"runtime_root": "${WIKI_PATH_004}",` | [004-aligned-raw-artifacts-manifest.json](content/items/artifacts/004-aligned-raw-artifacts-manifest.json) (line 2) |
| `WIKI_PATH_005` | `"model": "${WIKI_PATH_005}",` | [005-agentx_conc80.json](content/items/artifacts/005-agentx_conc80.json) (line 6) |
| `WIKI_PATH_006` | `${WIKI_PATH_006} profile --scenario inferencex-agentx-mvp --url http://192.0.2.1:2800` | [007-benchmark_command.txt](content/items/artifacts/007-benchmark_command.txt) (line 1) |
| `WIKI_PATH_007` | `:29001/metrics http://192.0.2.2:29002/metrics --output-artifact-dir ${WIKI_PATH_007} --public-dataset semianalysis_cc_traces_weka_062126` | [007-benchmark_command.txt](content/items/artifacts/007-benchmark_command.txt) (line 1) |

## Limitations

Different durations and achieved concurrency invalidate a nominal C80-to-C80 cluster ranking.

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
- [011-RESULT.md](content/items/artifacts/011-RESULT.md)
- [012-RESULT.md](content/items/artifacts/012-RESULT.md)
- [013-RESULT.md](content/items/artifacts/013-RESULT.md)
- [014-aligned-comparison.md](content/items/artifacts/014-aligned-comparison.md)
