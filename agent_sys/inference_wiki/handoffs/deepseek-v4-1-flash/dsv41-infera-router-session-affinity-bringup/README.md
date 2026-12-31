# DeepSeek-V4.1 Infera router session-affinity bring-up

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `model:deepseek-v4-1-flash` `attention:csa2` `attention:swa` `moe:routed` `engine:sglang` `hardware:mi355x` `scope:di` `layout:pd-disaggregated` `goal:max-tput` `stage:router` `stage:p` `bottleneck:load-balance` `method:session-affinity` `method:cache-aware-routing`

**Primary evidence** [Selected source projection](content/README.md)

**Producing task** [Related Wiki Task](../../../tasks/serving-experiment/README.md)

## Purpose

Run the supported Infera router with session affinity and measure actual feature engagement and scored deployment status.

## Run and environment

2026-12-10, MI355X x8, SGLang 2P1D, same derived image and engine flags; Infera 0.3.4 router, C768 FAST 1200-second AgentX. Router tokenize on, session affinity prefill, guarded completion, decode demand weight 1e6. All engines ran with `SGLANG_SIMULATE_ACC_LEN=3.51`, `SGLANG_SIMULATE_ACC_METHOD=match-expected` and `SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token` (simulated DSpark acceptance 3.51).

[Recorded environment](content/items/env/environment.md).

## Results

The Infera 0.3.4 session-affinity candidate completed the source C768 FAST benchmark at 325,578.5 tok/s/GPU, above the ~300k bar the source set for a new InferenceX PR, with 25,191 successful and 6 error records, passing the source benchmark contract and smoke. The source project goal was to reach about the old-gateway best of 339,481.3 tok/s/GPU with `--router-tokenize on` and the Infera #262 token prefix cache; this run was −4.1% below that best and −3.6% below the same-node old gateway (337,706.9), and both features were inert, so the goal was not met. This is a simulated-acceptance contract score (simulated DSpark acceptance 3.51 on all engines). Recorded session-affinity decisions: 22,814 hits, 4,132 new, no expired/invalid/capacity-reached decisions. The native encoder fell back rather than forwarding tokenized prefixes; the source render probe observed zero parity on the workers, so KV-aware prefix scoring was not exercised in this run.

[Selected measured data](content/items/result/summary.json).

## Reproduction

Start the deployment with [inf1b-launch.sh](content/items/code/inf1b-launch.sh), the run's resolved etcd, engine and router commands (derived from Infera 0d6a85acf; engine and router arguments as recorded, with the node address and run directory parameterized). It also needs the GEM allocator files, the SGLang Mooncake overlay and the Engram GTT overlay that the run mounted, which are not in the Wiki; with them it is a functional rebuild of the deployment. The engines register their prefill and decode endpoints in etcd; `--session-affinity` keys on the X-Session-ID header (Infera v0.3.4, infera/server/app.py), which the client fills from its correlation ID (the client env on the script's last line). Check render parity, token forwarding and cache-aware decisions through router metrics separately from session affinity. Keep the deployment flags fixed, including `SGLANG_SIMULATE_ACC_LEN=3.51 SGLANG_SIMULATE_ACC_METHOD=match-expected SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token` on every engine for the simulated-acceptance score contract, and verify smoke plus source benchmark contract. Record first-session and continuing-session TTFT separately.

## Limitations

This is a verified functional deployment record; it did not meet the source project goal. The old gateway was faster on the same-node comparison, so no optimization rating is submitted. Native encoder and token-prefix-cache path were not exercised; subsequent router PR review had no corresponding new run.

## Evidence

- [Source manifest and artifact hashes](SOURCE.json)
- [Retained source artifact: source-router.md](content/items/result/source-router.md)
- [Resolved launch of the inf1b run](content/items/code/inf1b-launch.sh)
