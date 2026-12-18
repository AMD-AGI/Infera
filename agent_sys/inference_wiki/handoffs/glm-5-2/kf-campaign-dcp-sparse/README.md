# KF campaign: DCP4 decode sparse MLA (Triton split-K over owned slots + LSE, 64 all-gathered heads)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `arch:mla` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:dcp` `method:kernel-forge` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic` `main-kernel:sparse-mla`

**Primary evidence** [Archived record](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-dcp-sparse/README.md)

**Producing task** [kf_kernel_optimization](../../../tasks/kf_kernel_optimization/README.md)

## Purpose

The handoff covers the chain an engineer or agent repeats for a new model: why the non-DCP kernel work did not apply -> task from metrics-derived synthetic shapes -> 11-iteration campaign (4 kept, 5 orchestration errors, 2 interrupted) -> best 1.691x on the KF driver -> kernel A/B in the serving image + a sweep over every captured row count -> overlay hook -> e2e A/B (bundled with the DCP indexer, then alone) -> what the result does and does not show.

## Run and environment

- [Recorded environment](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-dcp-sparse/items/env/environment.md)

## Results

- [Recorded result](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-dcp-sparse/items/result/summary.json)

## Reproduction

- [Archived command](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-dcp-sparse/items/command)

## Limitations

- [Watch out](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-dcp-sparse/items/watchout)

## Evidence

- [Primary evidence record](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-dcp-sparse/README.md)
- [Related archive copy 1](../../_pd-archive/assets/handbook/handoffs/kf-campaign-dcp-sparse/README.md)
