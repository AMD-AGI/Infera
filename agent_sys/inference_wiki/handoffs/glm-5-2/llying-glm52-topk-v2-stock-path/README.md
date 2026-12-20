# GLM-5.2 topk v2 stock path

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:kernel` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `layout:aggregated` `main-kernel:top-k` `main_propose:e2e` `model:glm-5-2` `moe:routed` `precision:mxfp4` `scope:aggregated` `stage:all`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

October 19 GLM-5.2 SGLang v0.5.22 corrected aggregated TP4/DPA context, MI355X, C48 3600 seconds with historical simulated acceptance. CAR disabled for the known corrected baseline. Independent native correctness checks documented before performance.

Original run identities: `example-c48-dcar-140`, `example-c48-dcar-topkv2-140`.

## Results

On same-node C48 in the corrected aggregated stack, enabling native SGLANG_OPT_USE_TOPK_V2=true changed score from 31,931 to 34,662 tok/s/GPU (+8.6%), 3,418→3,699 successes, p90 interactivity 19.3→22.7 (+17.6%), TTFT p90 12.35→10.62 s. Source documents native GSM8K 0.980, zero garbled and long needle 64/64 for V2.

Comparison: Same-node paired base versus V2 flag, confirmed effective environment reported. Identical config across different nodes differed ~3.5%, bounded as noise; one same-node V2 pair has much larger measured improvement.

Validation: Retained candidate/control AgentX official JSONs, benchmark commands and engine configuration, runtime snapshots, and source report attesting independent native GSM8K/needle verification. Raw gate output from the earlier standalone V2 gate is not included in this bundle; scope and provenance explicit.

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

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [003-benchmark_command.txt](content/items/artifacts/003-benchmark_command.txt)
- [004-benchmark_command.txt](content/items/artifacts/004-benchmark_command.txt)
- [005-engine-config.env](content/items/artifacts/005-engine-config.env)
- [006-engine-config.env](content/items/artifacts/006-engine-config.env)
- [009-example_perf_chain.sh](content/items/artifacts/009-example_perf_chain.sh)
- [010-gsm8k_probe.py](content/items/artifacts/010-gsm8k_probe.py)
- [011-longctx_probe.py](content/items/artifacts/011-longctx_probe.py)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `s --endpoint-type chat --streaming --model glm5.2-mxfp4 --tokenizer ${WIKI_PATH_001} --concurrency 48 --benchmark-duration 3600 --stats-interval 30 --rando` | [003-benchmark_command.txt](content/items/artifacts/003-benchmark_command.txt) (line 1) |
| `WIKI_PATH_002` | `${WIKI_PATH_002} profile --scenario inferencex-agentx-mvp --url http://192.0.2.1:28200 --endpoint /v1/chat/completions --endpoint-type chat --streaming --m` | [003-benchmark_command.txt](content/items/artifacts/003-benchmark_command.txt) (line 1) |
| `WIKI_PATH_003` | `:28200/metrics http://192.0.2.1:27101/metrics --output-artifact-dir ${WIKI_PATH_003} --public-dataset semianalysis_cc_traces_weka_062126` | [003-benchmark_command.txt](content/items/artifacts/003-benchmark_command.txt) (line 1) |
| `WIKI_PATH_004` | `:28200/metrics http://192.0.2.1:27101/metrics --output-artifact-dir ${WIKI_PATH_004} --public-dataset semianalysis_cc_traces_weka_062126` | [004-benchmark_command.txt](content/items/artifacts/004-benchmark_command.txt) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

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
