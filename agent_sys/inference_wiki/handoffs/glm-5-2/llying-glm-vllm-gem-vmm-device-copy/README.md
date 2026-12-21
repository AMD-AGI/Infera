# GLM-5.2 vLLM gem vmm device copy

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:correctness` `bottleneck:kv-transfer` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:kv-cache` `main_propose:analysis` `model:glm-5-2` `moe:routed` `scope:di` `stage:kv` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/rdma-mooncake/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 vLLM v0.34 ROCm10 MI355X prefill GEM allocator/CPU tier; operator matrix of 256×64KiB and real-size bandwidth test, then PP4/DP4 P4D4 C104 b1-r1. Nov18–19. GEM VMM import via dma-buf posix handle.

Original run identities: `swapdev3-vmm`, `swapperf2-vmm`, `repro-r1-vmm`, `gate-b1-r1`, `score-b1-r1`.

## Results

Device identity failure reproduced: old external-memory import on GPU1/3 batch-copy fault routed to GPU0; VMM import fixes all tested device/stream cases. 5120 random 42 KiB descriptors VMM D2H/H2D51.0/51.7 GB/s vs ordinary50.8. KFD accounting unchanged; full P4D4 gate and 1800 s (33,203 tok/s/GPU) completed without prefill faults.

Comparison: Old imported pointer versus VMM import and plain hipMalloc; single-device vs device1/3 and copy directions/stream binding; actual b1 operational confirmation. b1 score versus s7b cross-node with different KV size is non-attributable.

Validation: Gates actual smoke6/6, GSM8K197/200, zero garble/bad start, needle32/32, long filler31/32, real AL3.458. Isolated device/type matrix passes. 1800 s service check 0 prefill memory faults.

### Retained output and validation examples

- [001-batch_ext_repro.txt](content/items/artifacts/001-batch_ext_repro.txt)
- [002-swapdev3-vmm.txt](content/items/artifacts/002-swapdev3-vmm.txt)
- [003-swapperf2-vmm.txt](content/items/artifacts/003-swapperf2-vmm.txt)
- [004-swapvmm.txt](content/items/artifacts/004-swapvmm.txt)
- [005-hip_gem_alloc-vmm-import.diff](content/items/artifacts/005-hip_gem_alloc-vmm-import.diff)
- [006-config.txt](content/items/artifacts/006-config.txt)
- [007-smoke.out](content/items/artifacts/007-smoke.out)
- [008-summary.txt](content/items/artifacts/008-summary.txt)
- [009-smoke.out](content/items/artifacts/009-smoke.out)
- [010-probe-stats.out](content/items/artifacts/010-probe-stats.out)
- [011-longctx.out](content/items/artifacts/011-longctx.out)
- [012-summary.txt](content/items/artifacts/012-summary.txt)
- [013-engine-config.env](content/items/artifacts/013-engine-config.env)

### Additional measured scope

Tested GEM/VMM prefill memory target raised GPU KV from approximately 4.6M to 12,082,688 tokens, about 2.6x, local prefix hit 14.9%→48.1%, TTFT p50 28.50→18.96 s. b1 full score 33,203 vs 30,091 is +10.3% cross-node and cannot be independently attributed. This is direct usable GPU cache capacity and measured cache/TTFT evidence.

Comparison: s7b ordinary non-GEM P target0.60 versus b1-r1 new VMM allocator with GEM P target0.88, same intended recipe otherwise. Different nodes and no repeated score. Existing VMM device-copy route already uses b1 for separate correctness/device semantics.

Validation: Real-acceptance b1 gate: smoke6/6, GSM8K197/200, needle32/32, long filler31/32, real AL3.458, zero garbled/bad starts and no prefill memory faults. Full 1800 s scored successfully with no prefill fault.

- Current Handoff contains the baseline report and b1 gate, config and score summary, but adding baseline environment/score and metrics-delta improves direct capacity/caching comparison.

## Reproduction

The supplemental artifacts use a distinct placeholder numbering and documentation-address range. Resolve shared deployment roles in the control and candidate configurations when reproducing the recorded runs.

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [005-hip_gem_alloc-vmm-import.diff](content/items/artifacts/005-hip_gem_alloc-vmm-import.diff)
- [006-config.txt](content/items/artifacts/006-config.txt)
- [013-engine-config.env](content/items/artifacts/013-engine-config.env)
- [014-swap_dev_test.py](content/items/artifacts/014-swap_dev_test.py)
- [015-swap_dev_cases.sh](content/items/artifacts/015-swap_dev_cases.sh)
- [016-swap_perf_test.py](content/items/artifacts/016-swap_perf_test.py)
- [017-batch_ext_repro.c](content/items/artifacts/017-batch_ext_repro.c)
- [018-b1_p4d4.sh](content/items/artifacts/018-b1_p4d4.sh)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `:33:59 repro r1-vmm GEM=1 CPU_BYTES=100000000000 ENV_ADD= MOUNT_ADD=${WIKI_PATH_001} ARGS_ADD=` | [006-config.txt](content/items/artifacts/006-config.txt) (line 1) |
| `WIKI_PATH_002` | `RUN=b1-r1-score IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_002} IP=192.0.2.1 P_GEM=1 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [013-engine-config.env](content/items/artifacts/013-engine-config.env) (line 1) |
| `WIKI_PATH_003` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_003} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0 --` | [013-engine-config.env](content/items/artifacts/013-engine-config.env) (line 8) |
| `WIKI_PATH_004` | `R=${R:-${WIKI_PATH_004}}` | [015-swap_dev_cases.sh](content/items/artifacts/015-swap_dev_cases.sh) (line 4) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- Original full raw request records not retained; device matrix output and actual gate, deployment config and score summary available.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-batch_ext_repro.txt](content/items/artifacts/001-batch_ext_repro.txt)
- [002-swapdev3-vmm.txt](content/items/artifacts/002-swapdev3-vmm.txt)
- [003-swapperf2-vmm.txt](content/items/artifacts/003-swapperf2-vmm.txt)
- [004-swapvmm.txt](content/items/artifacts/004-swapvmm.txt)
- [005-hip_gem_alloc-vmm-import.diff](content/items/artifacts/005-hip_gem_alloc-vmm-import.diff)
- [006-config.txt](content/items/artifacts/006-config.txt)
- [007-smoke.out](content/items/artifacts/007-smoke.out)
- [008-summary.txt](content/items/artifacts/008-summary.txt)
- [009-smoke.out](content/items/artifacts/009-smoke.out)
- [010-probe-stats.out](content/items/artifacts/010-probe-stats.out)
- [011-longctx.out](content/items/artifacts/011-longctx.out)
- [012-summary.txt](content/items/artifacts/012-summary.txt)
- [013-engine-config.env](content/items/artifacts/013-engine-config.env)
- [014-swap_dev_test.py](content/items/artifacts/014-swap_dev_test.py)
- [015-swap_dev_cases.sh](content/items/artifacts/015-swap_dev_cases.sh)
- [016-swap_perf_test.py](content/items/artifacts/016-swap_perf_test.py)
- [017-batch_ext_repro.c](content/items/artifacts/017-batch_ext_repro.c)
- [018-b1_p4d4.sh](content/items/artifacts/018-b1_p4d4.sh)
- [024-engine-config.env](content/items/artifacts/024-engine-config.env)
- [031-metrics-delta.json](content/items/artifacts/031-metrics-delta.json)
- [032-s7b-summary.txt](content/items/artifacts/032-s7b-summary.txt)
- [033-agentx_conc104.json](content/items/artifacts/033-agentx_conc104.json)
- [034-engine-config.env](content/items/artifacts/034-engine-config.env)
