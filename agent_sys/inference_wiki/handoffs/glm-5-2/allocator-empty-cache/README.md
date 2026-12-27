# Caching-allocator reserve growth and the all-rank empty_cache patch

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:p` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/allocator-empty-cache/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

This node covers one decode-memory lever plus the measurement that found it. A long-running PD decode server was pushed to a higher `--mem-fraction-static` (a bigger KV pool) and died mid-load with a HIP runtime abort (`HSA_STATUS_ERROR_OUT_OF_RESOURCES`), never a torch OOM. A per-step memory log showed what filled the device: live tensors (`torch.cuda.memory_allocated`) were flat, but the PyTorch caching allocator's **reserved** pool (`torch.cuda.memory_reserved`) grew by ~15-17 GiB above them until the device had < 1 GiB free (the link from that to the HIP abort is inferred from timing, not traced). The lever is a small patch to the decode scheduler loop. Every 8 iterations, on **every** decode rank, it checks `torch.cuda.mem_get_info()`. If device free is below 6 GiB it calls `torch.cuda.empty_cache()`. With the patch the decode ran one notch higher (0.88 instead of 0.85): 27,685 vs 25,941 tok/s/chip (+6.7 %, one run each, on different nodes).

Transferability: **[agnostic]** (any PyTorch caching-allocator server) for the diagnosis (log allocated vs reserved vs device free) and the rule "release on every rank". The 6 GiB / 8-iteration numbers and the gain are **[specific]** to GLM-5.2 DCP4 decode on MI355X (ROCm).

Correctness-qualified positive experimental effect in its recorded scope.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/allocator-empty-cache/items/env/environment.md)

## Results

- **S2d and S2e** — Both 0.88 controls without reclaim aborted. The S2e log showed reserved memory up 15.7 GiB while allocated memory grew 0.8 GiB. S2n completed at 0.88 with all-rank reclaim. Score uses simulated acceptance 3.61 on a different node.

- **S2n** — 27685 (reference: S2 25941 / S2r 25433).

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/allocator-empty-cache/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/allocator-empty-cache/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/allocator-empty-cache/README.md)
