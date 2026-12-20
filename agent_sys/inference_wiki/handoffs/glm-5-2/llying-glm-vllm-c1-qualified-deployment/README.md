# GLM-5.2 vLLM c1 qualified deployment

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `method:pp` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

MI355X vLLM ROCm final November27 InferenceX-compatible recipe test, PP4 prefill and DP4 decode, actual 3600 s AgentX, real separate gate, published nightly patch list source.

Original run identities: `C1-full-11271954`, `a49-replay`, `C1-GEM-multiple-nodes`.

## Results

Successful qualified deployment C1 nightly de7cf7f8 + exact PR diffs, GLM5.2 P4D4 C152: 70,672 tok/s/GPU, full GSM8K0.9682, AL3.254/golden3.33 pass (17/18,105 historical invalid responses reported); cross-node a49 replay69,682, two further C1 complete scores70,209 and70,647 (parity). Existing source final recipe (UP56) demonstrates reproducible stack; no isolated new optimization score.

Comparison: Actual full C1 run and a49 replay at same config family but different client version/node; comparisons indicate reproducibility, not one patch attribution. Actual C1 recipe/gate can be golden serving Handoff for qualified model configuration.

Validation: Original benchmark command, aggregate AgentX JSON, effective engine config and full InferenceX GSM8K/AL output retained. The source notes historical error count; keep real quality scope and recognize final recipes have multiple patches.

### Retained output and validation examples

- [001-README.zh-CN.md](content/items/artifacts/001-README.zh-CN.md)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-benchmark_command.txt](content/items/artifacts/003-benchmark_command.txt)
- [004-agentx_conc152_conc152.json](content/items/artifacts/004-agentx_conc152_conc152.json)
- [005-engine-config.txt](content/items/artifacts/005-engine-config.txt)
- [006-al_gate_al_gate.json](content/items/artifacts/006-al_gate_al_gate.json)
- [007-results_2026-11-27T20-32-06.308192.json](content/items/artifacts/007-results_2026-11-27T20-32-06.308192.json)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [003-benchmark_command.txt](content/items/artifacts/003-benchmark_command.txt)
- [005-engine-config.txt](content/items/artifacts/005-engine-config.txt)
- [008-C1.env](content/items/artifacts/008-C1.env)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `ofile --url http://192.0.2.1:28300 --model glm5.2-mxfp4 --tokenizer ${WIKI_PATH_001} --concurrency 152 --benchmark-duration 3600 --tokenizer-trust-remote-c` | [003-benchmark_command.txt](content/items/artifacts/003-benchmark_command.txt) (line 1) |
| `WIKI_PATH_002` | `:27201/metrics http://192.0.2.1:27301/metrics --output-artifact-dir ${WIKI_PATH_002} --public-dataset semianalysis_cc_traces_weka_062126` | [003-benchmark_command.txt](content/items/artifacts/003-benchmark_command.txt) (line 1) |
| `WIKI_PATH_003` | ` LD_PRELOAD=/opt/infera-gem/libhip_gem_alloc.so MC_CUSTOM_TOPO_JSON=${WIKI_PATH_003} VLLM_PP_LAYER_PARTITION=20,20,20,18 VLLM_KV_OFFLOAD_MAX_BATCH_DESCRIPT` | [005-engine-config.txt](content/items/artifacts/005-engine-config.txt) (line 2) |
| `WIKI_PATH_004` | ` LD_PRELOAD=/opt/infera-gem/libhip_gem_alloc.so MC_CUSTOM_TOPO_JSON=${WIKI_PATH_004} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1 VLLM` | [005-engine-config.txt](content/items/artifacts/005-engine-config.txt) (line 4) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-README.zh-CN.md](content/items/artifacts/001-README.zh-CN.md)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-benchmark_command.txt](content/items/artifacts/003-benchmark_command.txt)
- [004-agentx_conc152_conc152.json](content/items/artifacts/004-agentx_conc152_conc152.json)
- [005-engine-config.txt](content/items/artifacts/005-engine-config.txt)
- [006-al_gate_al_gate.json](content/items/artifacts/006-al_gate_al_gate.json)
- [007-results_2026-11-27T20-32-06.308192.json](content/items/artifacts/007-results_2026-11-27T20-32-06.308192.json)
- [008-C1.env](content/items/artifacts/008-C1.env)
- [009-Dockerfile.nightly](content/items/artifacts/009-Dockerfile.nightly)
- [010-series-C1.txt](content/items/artifacts/010-series-C1.txt)
- [011-REVIEW.zh-CN.md](content/items/artifacts/011-REVIEW.zh-CN.md)
