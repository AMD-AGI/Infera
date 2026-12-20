# GLM-5.2 vLLM driver619 gem registration

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `bottleneck:kv-transfer` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `model:glm-5-2` `moe:routed` `scope:di` `stage:kv` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/rdma-mooncake/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

MI355X GLM-5.2 vLLM C1 P4D4, different driver generations; 150 GiB controlled allocation/registration probe and successful C152/3600s actual serving. 2026-11-27–28.

Original run identities: `probe-driver619-a`, `probe-driver619-b`, `C1-full-a`, `C1-full-b`, `C1-peer-driver616`.

## Results

150 GiB registration on amdgpu6.19.14: hipMalloc+DMA-BUF or peer memory each report after_reg0 GiB although real_free137.7 GiB; GEM DMA-BUF after_reg137.0 GiB (real_free0.55–0.56). Same complete C1 operating point GEM scores70,672 and70,209; peer on driver6.16 score70,647 (max difference0.7%). Capacity/compatibility gain, no attributable score gain.

Comparison: One-GPU before/after registration on driver6.19, three transports and host-lib settings. C1 complete measured node comparison verifies practical compatible operating points, not isolated allocator throughput effect.

Validation: All actual probe rows show `mrs 150` and exit0; C1 GSM8K0.9682/0.9719 and AL3.254/golden3.33 pass; actual score/eval configs and raw probe summaries retained.

### Retained output and validation examples

- [001-pin-summary.txt](content/items/artifacts/001-pin-summary.txt)
- [002-pin-summary.txt](content/items/artifacts/002-pin-summary.txt)
- [003-pin-summary.txt](content/items/artifacts/003-pin-summary.txt)
- [005-score.txt](content/items/artifacts/005-score.txt)
- [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt)
- [007-agentx_conc152_conc152.json](content/items/artifacts/007-agentx_conc152_conc152.json)
- [008-engine-config.txt](content/items/artifacts/008-engine-config.txt)
- [009-al_gate_al_gate.json](content/items/artifacts/009-al_gate_al_gate.json)
- [010-results_2026-11-27T20-32-06.308192.json](content/items/artifacts/010-results_2026-11-27T20-32-06.308192.json)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt)
- [008-engine-config.txt](content/items/artifacts/008-engine-config.txt)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `ofile --url http://192.0.2.1:28300 --model glm5.2-mxfp4 --tokenizer ${WIKI_PATH_001} --concurrency 152 --benchmark-duration 3600 --tokenizer-trust-remote-c` | [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt) (line 1) |
| `WIKI_PATH_002` | `:27201/metrics http://192.0.2.1:27301/metrics --output-artifact-dir ${WIKI_PATH_002} --public-dataset semianalysis_cc_traces_weka_062126` | [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt) (line 1) |
| `WIKI_PATH_003` | ` LD_PRELOAD=/opt/infera-gem/libhip_gem_alloc.so MC_CUSTOM_TOPO_JSON=${WIKI_PATH_003} VLLM_PP_LAYER_PARTITION=20,20,20,18 VLLM_KV_OFFLOAD_MAX_BATCH_DESCRIPT` | [008-engine-config.txt](content/items/artifacts/008-engine-config.txt) (line 2) |
| `WIKI_PATH_004` | ` LD_PRELOAD=/opt/infera-gem/libhip_gem_alloc.so MC_CUSTOM_TOPO_JSON=${WIKI_PATH_004} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1 VLLM` | [008-engine-config.txt](content/items/artifacts/008-engine-config.txt) (line 4) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- Exact probe source launch script and all raw C1 comparison run identities may need cross-reference in holder scripts; actual per-method probe output and published complete C1 score/gate retained.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-pin-summary.txt](content/items/artifacts/001-pin-summary.txt)
- [002-pin-summary.txt](content/items/artifacts/002-pin-summary.txt)
- [003-pin-summary.txt](content/items/artifacts/003-pin-summary.txt)
- [005-score.txt](content/items/artifacts/005-score.txt)
- [006-benchmark_command.txt](content/items/artifacts/006-benchmark_command.txt)
- [007-agentx_conc152_conc152.json](content/items/artifacts/007-agentx_conc152_conc152.json)
- [008-engine-config.txt](content/items/artifacts/008-engine-config.txt)
- [009-al_gate_al_gate.json](content/items/artifacts/009-al_gate_al_gate.json)
- [010-results_2026-11-27T20-32-06.308192.json](content/items/artifacts/010-results_2026-11-27T20-32-06.308192.json)
