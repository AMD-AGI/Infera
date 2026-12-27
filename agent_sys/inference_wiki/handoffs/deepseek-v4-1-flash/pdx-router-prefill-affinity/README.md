# DeepSeek-V4.1 prefill affinity with conversation-local routing

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `arch:moe` `attention:csa2` `attention:swa` `bottleneck:capacity` `bottleneck:load-balance` `deployment:single-node` `engine:sglang` `goal:max-tput` `hardware:mi355x` `method:cache-aware-routing` `method:hicache` `method:session-affinity` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `layout:pd-disaggregated` `stage:d` `stage:p` `stage:router` `workload:agentic`

**Primary evidence** [Published evidence projection](content/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

Preserve per-conversation affinity on the prefill side to keep prefix reuse. The source compared the existing cache-aware router with consistent hashing and a larger cache-aware metadata tree.

## Run and environment

Single-node SGLang PD on MI355X with separate device and host KV tiers. Conversation routing and cache-aware metadata capacity varied across the recorded prefill measurements.

## Results

The measured default cache-aware metadata tree held 2^26 characters (~17.7M tokens) per rank, independently of the device and host KV storage (~36M / ~55M tokens/rank). In the source reference, host backups were 190–196M tokens per prefill engine and there were only 71–74 load-backs; host hit share 1.0%. Affinity cases measured 8.3–8.6% host share; P queue/rank and D transfer occupancy changed as recorded in the diagnostic table. The source does not establish independently qualified throughput for those comparisons.

[Selected measured evidence](content/items/result/summary.json).

## Reproduction

Use [the recorded procedure](content/items/command) in the recorded environment.

## Limitations

Long multi-turn workload, C768, 1,200-second source measurement. Single runs on different clusters and no separately established native output gate for the scored comparisons. Treat the observed queue and cache states as diagnostic evidence.

## Evidence

- [Measured independent router/engine metadata observations](content/items/result/router-affinity-diagnostic-source.md)

- [Source projection](content/README.md)
