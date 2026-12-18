# DeepSeek-V4.1 prefill affinity with conversation-local routing

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `arch:moe` `attention:csa2` `attention:swa` `bottleneck:capacity` `bottleneck:load-balance` `deployment:single-node` `engine:sglang` `goal:max-tput` `hardware:mi355x` `method:cache-aware-routing` `method:hicache` `method:session-affinity` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:d` `stage:p` `stage:router` `workload:agentic`

**Primary evidence** [Published evidence projection](content/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

Preserve per-conversation affinity on the prefill side to keep prefix reuse. The source compared the existing cache-aware router with consistent hashing and a larger cache-aware metadata tree.

## Run and environment

The source records the actual configuration and measurement conditions.

## Results

Reference 202,045.1 tok/s/GPU; consistent hashing E1 329,793.7 (+63.2%); enlarged cache-aware tree E1b 339,481.3 (+68.0%). Selected source also retains TTFT, ITL, cache hit and host-tier usage at each arm.

[Selected measured evidence](content/items/result/summary.json).

## Reproduction

Use [the recorded procedure](content/items/command) in the recorded environment.

## Limitations

Long multi-turn workloads, c768, recorded engine and fast 1,200-second measurement. Compare workloads under the actual accepted correctness and latency contract.

## Evidence

- [Source projection](content/README.md)
