# Muse exact host cache LRU index removes compaction cost

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:inprocess` `scope:aggregated` `layout:aggregated` `model:muse-spark-open` `moe:routed` `attention:swa` `attention:full` `engine:vllm` `hardware:mi355x` `evidence:historical` `goal:max-tput`

**Primary evidence** [Successful source projection](content/README.md)

**Producing task** [Related Wiki task](../../../tasks/agentx_experiment_review/README.md).

## Purpose

CPU host KV LRU policy for the vLLM Muse cache tier, original and exact-order replacement on source chunk streams.

## Run and environment

[Recorded environment](content/items/env/environment.md).

## Results

2M/7000 CPU stream: 71.4→51.8 s total, complete_load max 2.010→0.003 s. 500k/2000 CPU stream: 10.6→7.8 s total. The served diagnostic observed a compaction mechanism on the scheduler thread.

Source random differential tests passed (400×4000 operations, then 100×2000 against upstream main); 500k stream had identical evictions, store outcomes and full state.

[Measured rows](content/items/result/summary.json).

## Reproduction

Apply the source patch and run the included differential and stream tests against the recorded upstream implementation, supplying compatible vLLM cache classes.

Run `sh content/items/command` to check saved evidence on CPU.

## Limitations

CPU/stall target proven. Whole-serving throughput contribution requires a separately accepted full test.

## Evidence

- [Source hashes and publication selection](SOURCE.json)
- [Measured result](content/items/result/summary.json)
