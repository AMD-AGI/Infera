# Prefill HiCache (host KV tier)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/hicache/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

This branch is about the **host-memory KV tier on the prefill leg** (SGLang HiCache: device KV pool = L1, pinned host DRAM pool = L2). It applies to PD-disaggregated serving of an agentic, multi-turn workload with long shared prefixes (AgentX: mean input ~120-150k tokens per request, >99 % of the score is input tokens), where the prefill's prefix cache decides how many tokens are recomputed. It sits under `prefill-kv-capacity`: once the device pool is full, the host tier is the next capacity step.

Transferability: **[agnostic]** for the idea, the measurement method and the write-policy / eviction findings (any SGLang HiCache deployment); **[specific ROCm / SGLang]** for the host-pool registration and GTT traps (`hicache-host-pool`); **[arch:DSA]** for the extra indexer host pool (+~23 % over `--hicache-size`) that sparse- attention models with an indexer carry on top of the KV pool.

Takeaway for a new model (what GLM-5.2 taught, in order of weight):

1. Turn the host tier on and keep it large enough: shrinking it from 450 to 50 GB/rank cost -9.1 % (lost host hits became recomputed prefill tokens, +21.6 %), with node/build confounded. But host hits are a small share (2-6 % of tokens at C40-C52), and size gains saturate (274 > 450 GB on a synthetic model; on the final stack 300 GB + E1 was no better than 250 GB + E1, single run, teammate). 2. Budget host memory for **every** pinned pool, per process, times ranks, against the node / benchmark limit (pinned memory is unswappable; GTT on ROCm is MemTotal/2 node-wide; the InferenceX AgentX DRAM budget is 1,499 GB per 4-GPU server). The best measured size (500 GB/rank, +3.2 %) was not deployable for this reason. 3. Do not rely on a size flag or a hit ratio: read the allocated pool from the server log and the HiCache counters (host used / backup / load-back / evicted / dropped) and the computed-token count.

Correctness-qualified positive experimental effect in its recorded scope.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/hicache/items/env/environment.md)

## Results

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/hicache/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/hicache/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/hicache/README.md)
