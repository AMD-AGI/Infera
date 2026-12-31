# DeepSeek-V4.1 Flash HIP stream-to-hardware-queue mapping probe

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:communication` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:aggregated` `main_propose:analysis` `method:hip-queue-analysis` `method:profiling` `model:deepseek-v4-1-flash` `moe:routed` `scope:aggregated` `stage:p`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/kernel_profiling/README.md).

## Purpose

Identify which HIP hardware queues back independently requested software streams.

## Run and environment

torch 2.14.0+rocm10.1.0, HIP 7.16.26385, AMD Instinct MI355X on single GPU, controlled tiny kernels, actual hardware/runtime logging probe. Queue-intercept warning present; describes observed probe, not production performance.

Original run identities: `hip_queue_probe-node-001-1215T0102`.

## Results

Single-GPU HIP runtime logging probe executed four steps and completed with enable/disable rc 0. Nine software streams acquired at most four normal hardware queues (limit 4); requested high-priority pool stream priority −1 still had normal hardware allocation and no high priority queue. all-CU-masked stream constructed rc 0 (256 CUs); log contains queue IDs and virtual pipe IDs plus allocation/release transitions. Logging off verified by terminal marker.

Comparison: Create multiple normal streams, request high priority, create all-CU masked external stream, re-submit after idle; compare actual queue priority/id/pipe independent of software stream declaration.

Validation: Original probe script and complete raw log retained. `PROBE set params rc0`, enable rc 0, all-CU stream rc 0, disable rc 0, LOGGING OFF and done at lines 147–149. No correctness or performance assertion beyond successful diagnostic operation.

### Retained output and validation examples

- [001-hip_queue_probe-node-001-1215T0102.log.txt](content/items/artifacts/001-hip_queue_probe-node-001-1215T0102.log.txt)
- [002-hip_queue_probe.py](content/items/artifacts/002-hip_queue_probe.py)

## Reproduction

Run the queue probe on one GPU, create the nine normal streams, request priority and CU masks, then compare queue and virtual-pipe IDs before and after idle. Check both logging return codes.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [002-hip_queue_probe.py](content/items/artifacts/002-hip_queue_probe.py)

## Limitations

The requested stream priority did not guarantee a high-priority hardware queue. The intercepted run establishes placement only.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-hip_queue_probe-node-001-1215T0102.log.txt](content/items/artifacts/001-hip_queue_probe-node-001-1215T0102.log.txt)
- [002-hip_queue_probe.py](content/items/artifacts/002-hip_queue_probe.py)
- [003-REVIEW-1214-PRs.md](content/items/artifacts/003-REVIEW-1214-PRs.md)
