# DeepSeek-V4.1 Flash hip hardware queue probe

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:communication` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `method:hip-queue-analysis` `method:profiling` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/kernel_profiling/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original deepseek-v4-1-flash experiment collection by llying.

## Run and environment

torch2.14.0+rocm10.1.0, HIP7.16.26385, AMD Instinct MI355X on single GPU, controlled tiny kernels, actual hardware/runtime logging probe. Queue-intercept warning present; describes observed probe, not production performance.

Original run identities: `hip_queue_probe-node-001-1215T0102`.

## Results

Single-GPU HIP runtime logging probe executed four steps and completed with enable/disable rc0. Nine software streams acquired at most four normal hardware queues (limit4); requested high-priority pool stream priority−1 still had normal hardware allocation and no high priority queue. all-CU-masked stream constructed rc0 (256 CUs); log contains queue IDs and virtual pipe IDs plus allocation/release transitions. Logging off verified by terminal marker.

Comparison: Create multiple normal streams, request high priority, create all-CU masked external stream, re-submit after idle; compare actual queue priority/id/pipe independent of software stream declaration.

Validation: Original probe script and complete raw log retained. `PROBE set params rc0`, enable rc0, all-CU stream rc0, disable rc0, LOGGING OFF and done at lines147–149. No correctness or performance assertion beyond successful diagnostic operation.

### Retained output and validation examples

- [001-hip_queue_probe-node-001-1215T0102.log.txt](content/items/artifacts/001-hip_queue_probe-node-001-1215T0102.log.txt)
- [002-hip_queue_probe.py](content/items/artifacts/002-hip_queue_probe.py)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [002-hip_queue_probe.py](content/items/artifacts/002-hip_queue_probe.py)

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-hip_queue_probe-node-001-1215T0102.log.txt](content/items/artifacts/001-hip_queue_probe-node-001-1215T0102.log.txt)
- [002-hip_queue_probe.py](content/items/artifacts/002-hip_queue_probe.py)
- [003-REVIEW-1214-PRs.zh-CN.md](content/items/artifacts/003-REVIEW-1214-PRs.zh-CN.md)
