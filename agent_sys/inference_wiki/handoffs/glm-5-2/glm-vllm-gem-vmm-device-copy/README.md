# GLM-5.2 vLLM GEM VMM import device identity and copy correctness

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:correctness` `bottleneck:kv-transfer` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:kv-cache` `main_propose:analysis` `model:glm-5-2` `moe:routed` `scope:di` `stage:kv` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/rdma-mooncake/README.md).

## Purpose

Check device identity and copy correctness after GEM VMM import.

## Run and environment

GLM-5.2 vLLM v0.34 ROCm 10 MI355X prefill GEM allocator/CPU tier; operator matrix of 256×64KiB and real-size bandwidth test, then PP4/DP4 P4D4 C104 b1-r1. Nov 18–19. GEM VMM import via dma-buf posix handle. The AgentX timing used simulated acceptance 2.99.

Original run identities: `swapdev3-vmm`, `swapperf2-vmm`, `repro-r1-vmm`, `gate-b1-r1`, `score-b1-r1`.

## Results

Device identity failure reproduced: old external-memory import on GPU 1/3 batch-copy fault routed to GPU 0; VMM import fixes all tested device/stream cases. 5120 random 42 KiB descriptors VMM D2H/H2D 51.0/51.7 GB/s vs ordinary 50.8. KFD accounting unchanged; full P4D4 gate and 1800 s (33,203 tok/s/GPU) completed without prefill faults.

Comparison: Old imported pointer versus VMM import and plain hipMalloc; single-device vs device 1/3 and copy directions/stream binding; actual b1 operational confirmation. b1 score versus s7b cross-node with different KV size is non-attributable.

Validation: Gates actual smoke 6/6, GSM8K 197/200, zero garble/bad start, needle 32/32, long filler 31/32, real AL 3.458. Isolated device/type matrix passes. 1800 s service check 0 prefill memory faults.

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
- [glm-vllm-concurrency-sweep-a49/006-probe-stats.out](../glm-vllm-concurrency-sweep-a49/content/items/artifacts/006-probe-stats.out)
- [011-longctx.out](content/items/artifacts/011-longctx.out)
- [012-summary.txt](content/items/artifacts/012-summary.txt)
- [013-engine-config.env](content/items/artifacts/013-engine-config.env)

### Additional measured scope

Tested GEM/VMM prefill memory target 0.88 grew the prefill GPU-local KV pool from approximately 4.6M to 12,082,688 tokens (about 2.6x) and moved prefix hits from the CPU tier to the GPU (local prefix hit 14.9%→48.1%). Under write-through offload the GPU blocks mostly duplicate CPU-tier blocks, so the source estimates host-plus-device effective capacity as nearly unchanged, and capacity was not binding in the 1,800 s window (recompute share per 5 min 0.036–0.086 in s7b, 0.038–0.078 in b1-r1). TTFT p50 28.50→18.96 s and the score 33,203 vs 30,091 (+10.3%) come from one cross-node pair with run-to-run variation not quantified; the b1-r1 repeat was invalid after a host OOM. Scope: GPU-local capacity and hit locality; latency and throughput effects are tentative.

Comparison: s7b ordinary non-GEM P target 0.60 versus b1-r1 new VMM allocator with GEM P target 0.88, same intended recipe otherwise. Different nodes and no repeated score. Existing VMM device-copy route already uses b1 for separate correctness/device semantics.

Validation: Real-acceptance b1 gate: smoke 6/6, GSM8K 197/200, needle 32/32, long filler 31/32, real AL 3.458, zero garbled/bad starts and no prefill memory faults. Full 1800 s scored successfully with no prefill fault.

- The nodes differed and the score was not repeated. The retained snapshots support the capacity and cache comparison.

## Reproduction

Verify the GPU and stream matrix for the 256-descriptor test. Repeat at 5,120 descriptors of 42 KiB. Check b1-r1 prefill faults independently of the output gate.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher. The supplemental files have their own alias namespace.

The launchers name the engine image `infera-vllm:v0340-0c5e5e89`, built at an Infera development commit. [content/items/code](content/items/code/README.md) rebuilds it functionally from Infera main, the v0.3.4 release and Wiki files, and lists what the recorded runs mounted over it; the other GLM-5.2 vLLM v0.34 Handoffs link it.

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

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `:33:59 repro r1-vmm GEM=1 CPU_BYTES=100000000000 ENV_ADD= MOUNT_ADD=${WIKI_PATH_001} ARGS_ADD=` | [006-config.txt](content/items/artifacts/006-config.txt) (line 1) |
| `WIKI_PATH_002` | `export INFERA_SRC=${WIKI_PATH_002} P_GEM=${P_GEM:-1} D_GEM=1 \` | [018-b1_p4d4.sh](content/items/artifacts/018-b1_p4d4.sh) (line 19) |
| `WIKI_PATH_003` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_003} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0` | [013-engine-config.env](content/items/artifacts/013-engine-config.env) (line 8) |
| `WIKI_PATH_004` | `R=${R:-${WIKI_PATH_004}}` | [015-swap_dev_cases.sh](content/items/artifacts/015-swap_dev_cases.sh) (line 4) |
| `WIKI_PATH_101` | `RUN=b1-r1-gate IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_101} IP=192.0.2.1 P_GEM=1 D_GEM=1 SIM_ACCEPT_LEN=real` | [024-engine-config.env](content/items/artifacts/024-engine-config.env) (line 1) |
| `WIKI_PATH_102` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_102} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0` | [024-engine-config.env](content/items/artifacts/024-engine-config.env) (line 8) |
| `WIKI_PATH_103` | `aa-off1250g-lru-desc512 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_103} IP=198.51.100.2 P_GEM=0 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [034-engine-config.env](content/items/artifacts/034-engine-config.env) (line 1) |

## Limitations

The old import attributed pointers to GPU 0. A passing throughput test on GPU 0 alone would miss the error.

Original full raw request records not retained; device matrix output and actual gate, deployment config and score summary available.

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
- [glm-vllm-concurrency-sweep-a49/006-probe-stats.out](../glm-vllm-concurrency-sweep-a49/content/items/artifacts/006-probe-stats.out)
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
