# dsv41-decode-kf-campaign: DSv4.1-Flash decode KernelForge rounds 1-3, overlay integration, c320 AgentX e2e on the nightly and AKLR 0.5.23 images, AKLR submission (MI355X)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `attention:csa2` `attention:swa` `bottleneck:kernel` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `method:kernel-forge` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:d`

**Primary evidence** [Archived record](../../../tasks/kf_kernel_optimization/assets/examples/dsv41-decode-kf-campaign/README.md)

**Producing task** [kf_kernel_optimization](../../../tasks/kf_kernel_optimization/README.md)

## Purpose

The extract retains the measured operator table, rounds and final remeasurements, C320 stage/dispatch records, AKLR validation summary, and the later leave-one-out comparison. Reproduce the decision by comparing the same operator and shape across the search, independent remeasurement and integrated arms. The served decode step estimate belongs to the recorded method. Candidate factories, downloaded libraries, deployment environments and large traces are separate dependencies.

## Run and environment

- [Recorded environment](../../../tasks/kf_kernel_optimization/assets/examples/dsv41-decode-kf-campaign/items/env/environment.md)

## Results

- [Recorded result](../../../tasks/kf_kernel_optimization/assets/examples/dsv41-decode-kf-campaign/items/result/summary.json)

## Reproduction

- [Archived command](../../../tasks/kf_kernel_optimization/assets/examples/dsv41-decode-kf-campaign/items/command)

## Limitations

Knowledge PR 22's routing audit rejected the December 5 Forge overlay arms
with 8.03 and 8.05 ms TPOT p50. The MX_QK change collapsed expert routing.
Retain those measurements as timings of accuracy-invalid arms. The
separate nightly comparison remains open pending a routing guard on that
exact overlay. See the [C320 reintegration handoff](../dsv41-c320-reintegration/README.md).

## Evidence

- [Primary evidence record](../../../tasks/kf_kernel_optimization/assets/examples/dsv41-decode-kf-campaign/README.md)
