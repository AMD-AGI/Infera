# DeepSeek-V4.1 Flash C320 calibrated served GPU profile

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `attention:csa2` `attention:swa` `bottleneck:kernel` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `method:calibrated-profiling` `method:profiling` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `layout:pd-disaggregated` `stage:d`

**Primary evidence** [Published evidence projection](../../../tasks/calibprof_server_profile/assets/examples/dsv41-calibprof-c320-decode/README.md)

**Producing task** [calibprof_server_profile](../../../tasks/calibprof_server_profile/README.md)

## Purpose

Four real TP ranks, twenty VERIFY steps each, in the served SGLang PD decode pool at AgentX C320. Captured attribution passes the calibration gates.

## Run and environment

The v200c2 run instrumented SGLang PD decode at AgentX C320 on MI355X. The calibrated profiler captured twenty VERIFY steps on each of four ranks after the load gate.

## Results

4/4 ranks captured; twenty VERIFY steps per rank; zero unattributed, causality-violation and missing-symbol counts; worst unassigned share 1.69%; smoke window passed. VERIFY kernel time approximately 33.46 ms per step.

[Selected measured evidence](../../../tasks/calibprof_server_profile/assets/examples/dsv41-calibprof-c320-decode/items/result/summary.json).

## Reproduction

Use [the recorded procedure](../../../tasks/calibprof_server_profile/assets/examples/dsv41-calibprof-c320-decode/items/command) in the recorded environment.

## Limitations

Profiler-loaded observation within the captured window and recorded dispatch, establishing diagnostic attribution.

## Evidence

- [Source projection](../../../tasks/calibprof_server_profile/assets/examples/dsv41-calibprof-c320-decode/README.md)
