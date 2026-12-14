# Tools (log-only analysis, probes, run automation, kernel and transfer instrumentation)

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:auxiliary`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/tools/README.md)

## Purpose

Applies to: any PD-disaggregated deployment (SGLang-style scheduler, Mooncake-style RDMA KV transfer, a closed-loop benchmark client). The patterns are engine- and model-agnostic; the concrete scripts read SGLang scheduler lines, aiperf exports, ionic (AMD Pollara) NIC sysfs counters and ROCm/HIP APIs, so the regexes, counter names and API names must be re-checked on a new stack.

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/tools/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/tools/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/tools/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/tools/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/tools/README.md)
