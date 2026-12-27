# Muse TP4 C56 static EP4 matched comparison

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `scope:aggregated` `layout:aggregated` `model:muse-spark-open` `moe:routed` `attention:swa` `attention:full` `engine:sglang` `hardware:mi355x` `evidence:historical` `goal:max-tput`

**Primary evidence** [Selected comparison](content/README.md)

**Producing task** [AgentX experiment review](../../../tasks/agentx_experiment_review/README.md).

## Purpose

Two official runs per arm on the same node, C56 and common cache configuration. Both permuted runs exceeded both controls.

## Run and environment

SGLang 1106, MI355X TP4/EP4 C56, official 3600 s with ten warmups per lane, simulated acceptance AL4.05

## Results

Control 56,093.58 vs candidate 56,898.62 tok/s/GPU (+1.44%).

Independent EP4 overlay test: ALL_OK; 4 emulated ranks, local per-token/slot outputs bitwise in eager and graph; finalized BF16 relative max error 0.0031–0.0040.

## Reproduction

Use `sh content/items/command` to validate the recorded evidence on CPU; reproduce with the original conditions and saved raw run inputs.

## Limitations

The historical benchmark used simulated acceptance and recurring invalid-response adapter events in both arms. The changed intervention has the independent correctness evidence described above. The result has a scoped historical comparison boundary.

## Evidence

- [Result](content/items/result/summary.json)
- [Original source and publication inventory](SOURCE.json)
