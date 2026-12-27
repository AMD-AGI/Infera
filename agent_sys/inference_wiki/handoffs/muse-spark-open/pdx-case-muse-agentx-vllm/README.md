# Muse vLLM CPU host tier at C58

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `scope:aggregated` `layout:aggregated` `model:muse-spark-open` `moe:routed` `attention:swa` `attention:full` `engine:vllm` `hardware:mi355x` `evidence:historical` `goal:max-tput`

**Primary evidence** [Selected comparison](content/README.md)

**Producing task** [AgentX experiment review](../../../tasks/agentx_experiment_review/README.md).

## Purpose

Two independent same-session pairs, host tier on one half and no host tier on the other. Control and candidate use r28-regime configuration apart from host tier; source diagnostic timings collected alongside scores.

## Run and environment

vLLM preview on MI355X TP4 C58, 1 TiB host tier vs no CPU tier, official 3600 s, simulated acceptance AL4.05

## Results

Control 8,726.57 vs candidate 50,171.96 tok/s/GPU (+474.93%).

Independent base probe rc_probe6 passed on both GPU halves; long and short contexts bit-exact 3/3 each against the chunk-grid-matched reference, with branch counters verified. Both source serving sessions report accepted validation under the same benchmark.

## Reproduction

Use `sh content/items/command` to validate the recorded evidence on CPU; reproduce with the original conditions and saved raw run inputs.

## Limitations

The historical benchmark used simulated acceptance and recurring invalid-response adapter events in both arms. The changed intervention has the independent correctness evidence described above. The result has a scoped historical comparison boundary.

## Evidence

- [Result](content/items/result/summary.json)
- [Original source and publication inventory](SOURCE.json)
