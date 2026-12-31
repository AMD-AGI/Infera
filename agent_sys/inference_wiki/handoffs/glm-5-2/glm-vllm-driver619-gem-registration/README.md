# GLM-5.2 vLLM GEM versus ordinary GPU memory registration on amdgpu 6.19

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `bottleneck:kv-transfer` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:analysis` `model:glm-5-2` `moe:routed` `scope:di` `stage:kv` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/rdma-mooncake/README.md).

## Purpose

Compare memory accounting after GEM and ordinary GPU registration.

## Run and environment

MI355X GLM-5.2 vLLM C1 P4D4, different driver generations; 150 GiB controlled allocation/registration probe and successful C152/3600s actual serving. 2026-11-27–28. The AgentX timing used simulated acceptance 3.33.

Original run identities: `probe-driver619-a`, `probe-driver619-b`, `C1-full-a`, `C1-full-b`, `C1-peer-driver616`.

## Results

150 GiB registration on amdgpu 6.19.14: hipMalloc+DMA-BUF or peer memory each report after_reg 0 GiB although real_free 137.7 GiB; GEM DMA-BUF after_reg 137.0 GiB (real_free 0.55–0.56). Same complete C1 operating point GEM scores 70,672 and 70,209; peer on driver 6.16 score 70,647 (max difference 0.7%). Capacity/compatibility gain, no attributable score gain.

Comparison: One-GPU before/after registration on driver 6.19, three transports and host-lib settings. C1 complete measured node comparison verifies practical compatible operating points, not isolated allocator throughput effect.

Validation: All actual probe rows show `mrs 150` and exit 0; C1 GSM8K 0.9682/0.9719 and AL 3.254/golden 3.33 pass; actual score/eval configs and raw probe summaries retained.

### Retained output and validation examples

- [001-pin-summary.txt](content/items/artifacts/001-pin-summary.txt)
- [002-pin-summary.txt](content/items/artifacts/002-pin-summary.txt)
- [003-pin-summary.txt](content/items/artifacts/003-pin-summary.txt)
- [vllm-p4d4-c152-reproduction/002-score.txt](../vllm-p4d4-c152-reproduction/content/items/artifacts/002-score.txt)
- [vllm-p4d4-c152-reproduction/003-benchmark_command.txt](../vllm-p4d4-c152-reproduction/content/items/artifacts/003-benchmark_command.txt)
- [vllm-p4d4-c152-reproduction/004-agentx_conc152_conc152.json](../vllm-p4d4-c152-reproduction/content/items/artifacts/004-agentx_conc152_conc152.json)
- [vllm-p4d4-c152-reproduction/005-engine-config.txt](../vllm-p4d4-c152-reproduction/content/items/artifacts/005-engine-config.txt)
- [vllm-p4d4-c152-reproduction/006-al_gate_al_gate.json](../vllm-p4d4-c152-reproduction/content/items/artifacts/006-al_gate_al_gate.json)
- [vllm-p4d4-c152-reproduction/007-results_2026-11-27T20-32-06.308192.json](../vllm-p4d4-c152-reproduction/content/items/artifacts/007-results_2026-11-27T20-32-06.308192.json)

## Reproduction

For each driver, compare the 150 GiB probes using the same registration count. Read both after_reg and real_free. Check C1 separately as a deployment compatibility example.

### Retained execution inputs

- [vllm-p4d4-c152-reproduction/003-benchmark_command.txt](../vllm-p4d4-c152-reproduction/content/items/artifacts/003-benchmark_command.txt)
- [vllm-p4d4-c152-reproduction/005-engine-config.txt](../vllm-p4d4-c152-reproduction/content/items/artifacts/005-engine-config.txt)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `ofile --url http://192.0.2.1:28300 --model glm5.2-mxfp4 --tokenizer ${WIKI_PATH_001} --concurrency 152 --benchmark-duration 3600 --tokenizer-trust-remote` | [vllm-p4d4-c152-reproduction/003-benchmark_command.txt](../vllm-p4d4-c152-reproduction/content/items/artifacts/003-benchmark_command.txt) (line 1) |
| `WIKI_PATH_002` | `:27201/metrics http://192.0.2.1:27301/metrics --output-artifact-dir ${WIKI_PATH_002} --public-dataset semianalysis_cc_traces_weka_062126` | [vllm-p4d4-c152-reproduction/003-benchmark_command.txt](../vllm-p4d4-c152-reproduction/content/items/artifacts/003-benchmark_command.txt) (line 1) |
| `WIKI_PATH_003` | `LD_PRELOAD=/opt/infera-gem/libhip_gem_alloc.so MC_CUSTOM_TOPO_JSON=${WIKI_PATH_003} VLLM_PP_LAYER_PARTITION=20,20,20,18 VLLM_KV_OFFLOAD_MAX_BATCH_DESCRI` | [vllm-p4d4-c152-reproduction/005-engine-config.txt](../vllm-p4d4-c152-reproduction/content/items/artifacts/005-engine-config.txt) (line 2) |
| `WIKI_PATH_004` | `LD_PRELOAD=/opt/infera-gem/libhip_gem_alloc.so MC_CUSTOM_TOPO_JSON=${WIKI_PATH_004} INFERA_VLLM_DP_ENGINE_LB=1 VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1 VL` | [vllm-p4d4-c152-reproduction/005-engine-config.txt](../vllm-p4d4-c152-reproduction/content/items/artifacts/005-engine-config.txt) (line 4) |

## Limitations

A reported free-memory counter is not a successful allocation test. Do not compare cross-driver scores as a GEM speedup.

Exact probe source launch script and all raw C1 comparison run identities may need cross-reference in holder scripts; actual per-method probe output and published complete C1 score/gate retained.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-pin-summary.txt](content/items/artifacts/001-pin-summary.txt)
- [002-pin-summary.txt](content/items/artifacts/002-pin-summary.txt)
- [003-pin-summary.txt](content/items/artifacts/003-pin-summary.txt)
- [vllm-p4d4-c152-reproduction/002-score.txt](../vllm-p4d4-c152-reproduction/content/items/artifacts/002-score.txt)
- [vllm-p4d4-c152-reproduction/003-benchmark_command.txt](../vllm-p4d4-c152-reproduction/content/items/artifacts/003-benchmark_command.txt)
- [vllm-p4d4-c152-reproduction/004-agentx_conc152_conc152.json](../vllm-p4d4-c152-reproduction/content/items/artifacts/004-agentx_conc152_conc152.json)
- [vllm-p4d4-c152-reproduction/005-engine-config.txt](../vllm-p4d4-c152-reproduction/content/items/artifacts/005-engine-config.txt)
- [vllm-p4d4-c152-reproduction/006-al_gate_al_gate.json](../vllm-p4d4-c152-reproduction/content/items/artifacts/006-al_gate_al_gate.json)
- [vllm-p4d4-c152-reproduction/007-results_2026-11-27T20-32-06.308192.json](../vllm-p4d4-c152-reproduction/content/items/artifacts/007-results_2026-11-27T20-32-06.308192.json)
