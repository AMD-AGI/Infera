# GLM-5.2 SGLang native top-k V2 on the corrected aggregated stack

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:kernel` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:aggregated` `main-kernel:top-k` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:aggregated` `stage:all`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Verify the native top-k V2 path on the corrected aggregate baseline.

## Run and environment

October 19 GLM-5.2 SGLang v0.5.22 corrected aggregated TP4/DPA context, MI355X, C48 3600 seconds with historical simulated acceptance. CAR disabled for the known corrected baseline. Independent native correctness checks documented before performance. The AgentX timing used simulated acceptance 3.61. This was the stock top-k V2 implementation, without a KernelForge overlay.

Original run identities: `example-c48-dcar-node-025`, `example-c48-dcar-topkv2-node-025`.

## Results

On same-node C48 in the corrected aggregated stack, enabling native SGLANG_OPT_USE_TOPK_V2=true changed score from 31,931 to 34,662 tok/s/GPU (+8.6%), 3,418→3,699 successes and 2→1 errors, p90 interactivity 19.3→22.7 (+17.6%), TTFT p90 12.35→10.62 s. Source documents native GSM8K 0.980, zero garbled and long needle 64/64 for V2.

Comparison: Same-node paired base versus V2 flag. The source states that the candidate set SGLANG_OPT_USE_TOPK_V2=true in worker.sh of a local copy of the example kit and that engine inspection confirmed false for the base and true for V2; no retained file records the flag. Identical config across different nodes differed ~3.5%, bounded as noise; one same-node V2 pair has much larger measured improvement.

Validation: Retained candidate/control AgentX official JSONs, benchmark commands, engine configuration and the source report attesting independent native GSM8K/needle verification. The two retained engine configs are byte-identical and the commands differ only in their output directory, so no retained input distinguishes the arms; the V2 flag is recorded only by the source report's engine inspection. Raw gate output from the earlier standalone V2 gate is not included in this bundle; scope and provenance explicit.

### Retained output and validation examples

- [001-agentx_conc48.json](content/items/artifacts/001-agentx_conc48.json)
- [002-agentx_conc48.json](content/items/artifacts/002-agentx_conc48.json)
- [003-benchmark_command.txt](content/items/artifacts/003-benchmark_command.txt)
- [004-benchmark_command.txt](content/items/artifacts/004-benchmark_command.txt)
- [005-engine-config.env](content/items/artifacts/005-engine-config.env)
- [006-engine-config.env](content/items/artifacts/006-engine-config.env)
- [007-profile_export_aiperf.json](content/items/artifacts/007-profile_export_aiperf.json)
- [008-profile_export_aiperf.json](content/items/artifacts/008-profile_export_aiperf.json)
- [010-gsm8k_probe.py](content/items/artifacts/010-gsm8k_probe.py)
- [011-longctx_probe.py](content/items/artifacts/011-longctx_probe.py)

## Reproduction

Keep CAR disabled and the C48 aggregate configuration fixed. Set SGLANG_OPT_USE_TOPK_V2=true for the candidate only (the source edited worker.sh in a local copy of the example kit, which is not retained), confirm the effective value by inspecting the running engine's environment, and run the independent native probes. Compare the same-node full windows.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [003-benchmark_command.txt](content/items/artifacts/003-benchmark_command.txt)
- [004-benchmark_command.txt](content/items/artifacts/004-benchmark_command.txt)
- [005-engine-config.env](content/items/artifacts/005-engine-config.env)
- [006-engine-config.env](content/items/artifacts/006-engine-config.env)
- [009-example_perf_chain.sh](content/items/artifacts/009-example_perf_chain.sh)
- [010-gsm8k_probe.py](content/items/artifacts/010-gsm8k_probe.py)
- [011-longctx_probe.py](content/items/artifacts/011-longctx_probe.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `MODEL=${WIKI_PATH_001}` | [005-engine-config.env](content/items/artifacts/005-engine-config.env) (line 2) |
| `WIKI_PATH_002` | `${WIKI_PATH_002} profile --scenario inferencex-agentx-mvp --url http://192.0.2.1:2820` | [003-benchmark_command.txt](content/items/artifacts/003-benchmark_command.txt) (line 1) |
| `WIKI_PATH_003` | `:28200/metrics http://192.0.2.1:27101/metrics --output-artifact-dir ${WIKI_PATH_003} --public-dataset semianalysis_cc_traces_weka_062126` | [003-benchmark_command.txt](content/items/artifacts/003-benchmark_command.txt) (line 1) |
| `WIKI_PATH_004` | `:28200/metrics http://192.0.2.1:27101/metrics --output-artifact-dir ${WIKI_PATH_004} --public-dataset semianalysis_cc_traces_weka_062126` | [004-benchmark_command.txt](content/items/artifacts/004-benchmark_command.txt) (line 1) |

## Limitations

The timing uses simulated acceptance. The separate native correctness checks apply to this corrected stack.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-agentx_conc48.json](content/items/artifacts/001-agentx_conc48.json)
- [002-agentx_conc48.json](content/items/artifacts/002-agentx_conc48.json)
- [003-benchmark_command.txt](content/items/artifacts/003-benchmark_command.txt)
- [004-benchmark_command.txt](content/items/artifacts/004-benchmark_command.txt)
- [005-engine-config.env](content/items/artifacts/005-engine-config.env)
- [006-engine-config.env](content/items/artifacts/006-engine-config.env)
- [007-profile_export_aiperf.json](content/items/artifacts/007-profile_export_aiperf.json)
- [008-profile_export_aiperf.json](content/items/artifacts/008-profile_export_aiperf.json)
- [009-example_perf_chain.sh](content/items/artifacts/009-example_perf_chain.sh)
- [010-gsm8k_probe.py](content/items/artifacts/010-gsm8k_probe.py)
- [011-longctx_probe.py](content/items/artifacts/011-longctx_probe.py)
