# KF campaign: decode sparse MLA (Triton `triton_sparse_mla_fwd`, 64-head fp8, MTP verify rows)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:kernel-forge` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic` `main-kernel:sparse-mla`

**Primary evidence** [Published evidence projection](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-sparse-mla/README.md)

**Producing task** [kf_kernel_optimization](../../../tasks/kf_kernel_optimization/README.md)

## Purpose

A complete KernelForge (KF) campaign result for one decode operator of GLM-5.2-MXFP4 on MI355X (gfx950): the DSA sparse-MLA attention kernel that SGLang's Triton DSA backend runs once per layer (78 layers) in every TARGET_VERIFY step of the decode leg (DP-attention layout, all 64 heads per rank, fp8 KV cache, top-2048 slots per query row, MTP verify rows T = 6 x batch). It covers the whole chain an engineer or agent repeats for a new model: workset -> KF task -> 14-iteration campaign -> best kernel (3.165x on the KF driver) -> independent re-measurement (and why it first disagreed) -> kernel A/B inside the serving image -> overlay integration with gates and a live check -> e2e A/B (as part of a three-kernel bundle) -> re-engineered upstream PR with its own single-kernel e2e.

Transferability: [arch:MLA] [arch:DSA] [arch:MTP] for the kernel content (any sparse/top-k MLA decode with all heads on a rank and many short query rows); [agnostic] for the campaign method, the verification ladder and the traps.

Takeaway for a new model: the KF number (mean case ratio, CUDA-graph timing, workset shapes) was real and re-measured in the serving image (3.13-3.48x), and a re-engineered version still gave -11.8 % median ITL on its own in a DPA8 server. But the value only reached the deployment because (a) the timing mode matched production (graph replay; eager timing showed 1.07-1.42x for the same kernel), (b) the gate was calibrated to the incumbent's measured precision, (c) the overlay gated on forward mode and logged engagement, and (d) the kernel happened to engage at the much smaller batches the deployment actually ran. The same kernel was a no-op on a DCP decode layout, which runs a different sparse kernel (`handoff:kf-campaign-dcp-sparse`).

Operator reference and serving-image replay, production-like defined workset, SNR gate 25 dB.

## Run and environment

- [Recorded environment](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-sparse-mla/items/env/environment.md)

## Results

- **kf-iter14** — 3.165172x (0.1151 -> 0.0325 ms) (reference: pristine, KF driver, cudagraph).
- **diff2x2-iter14** — graph 3.13-3.59x / eager 1.07-1.42x (reference: pristine).
- **kbench-serving-image** — 3.13-3.48x (reference: production kernel, same image).

- [Selected measured evidence and source scope](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-sparse-mla/items/result/summary.json)

## Reproduction

- [Retained procedure](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-sparse-mla/items/command)

## Limitations

Operator reference and serving-image replay, production-like defined workset, SNR gate 25 dB.

## Evidence

- [Source projection](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-sparse-mla/README.md)
