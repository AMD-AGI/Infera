# dsv41-calibprof-c320-decode: calibrated rocprofiler window of the DeepSeek-V4.1-Flash SGLang 1.0 PD D engine at AgentX c320 (MI355X)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `attention:csa2` `attention:swa` `bottleneck:kernel` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `method:calibrated-profiling` `method:profiling` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:d`

**Primary evidence** [Archived record](../../../tasks/calibprof_server_profile/assets/examples/dsv41-calibprof-c320-decode/README.md)

**Producing task** [calibprof_server_profile](../../../tasks/calibprof_server_profile/README.md)

## Purpose

Attribute GPU kernel time to draft and target verification phases at the
DeepSeek-V4.1 C320 serving point. The retained window contains 20 VERIFY
steps per physical scheduler process. The reproduction checks the saved
attribution on CPU.

## Run and environment

- [Recorded environment](../../../tasks/calibprof_server_profile/assets/examples/dsv41-calibprof-c320-decode/items/env/environment.md)

## Results

- [Recorded result](../../../tasks/calibprof_server_profile/assets/examples/dsv41-calibprof-c320-decode/items/result/summary.json)
- [table.md](../../../tasks/calibprof_server_profile/assets/examples/dsv41-calibprof-c320-decode/items/result/table.md)

## Reproduction

- [Archived command](../../../tasks/calibprof_server_profile/assets/examples/dsv41-calibprof-c320-decode/items/command)

## Limitations

## Evidence

- [Primary evidence record](../../../tasks/calibprof_server_profile/assets/examples/dsv41-calibprof-c320-decode/README.md)
