# Muse vLLM exact host metadata optimizations

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `scope:aggregated` `layout:aggregated` `model:muse-spark-open` `moe:routed` `attention:swa` `attention:full` `engine:vllm` `hardware:mi355x` `evidence:historical` `goal:max-tput`

**Primary evidence** [Selected comparison](content/README.md)

**Producing task** [AgentX experiment review](../../../tasks/agentx_experiment_review/README.md).

## Purpose

Original r28 exact exthost comparison vs two r24 controls in the 1 TiB host regime. Combined exthost implementation was bit-exact in its source checks.

## Run and environment

vLLM preview on MI355X TP4 C58, 1 TiB CPU host tier, official 3600 s, simulated acceptance AL4.05

## Results

Control 47,469.35 vs candidate 51,516.70 tok/s/GPU (+8.53%).

Source confirms exthost bit-exact in its exercised all-SWA path. Original accepted validation true; the 647–651 common simulated adapter invalid events are recorded in raw results.

The source also records two exact C40 screens: 42,378.6 and 42,589.5 vs 40,804.2 tok/s/GPU (+4.12% mean), corroborating the C58 comparison. Two later accepted exact r28-regime observations are retained as context; they supply no separate causal gain.

## Reproduction

Use `sh content/items/command` to validate the recorded evidence on CPU; reproduce with the original conditions and saved raw run inputs.

## Limitations

The historical benchmark used simulated acceptance and recurring invalid-response adapter events in both arms. The changed intervention has the independent correctness evidence described above. The result has a scoped historical comparison boundary.

## Evidence

- [Result](content/items/result/summary.json)
- [Original source and publication inventory](SOURCE.json)
