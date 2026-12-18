# GLM-5.2 DCP sparse MLA validated synthetic operator benchmark

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `arch:mla` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:dcp` `method:kernel-forge` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic` `main-kernel:sparse-mla`

**Primary evidence** [Published evidence projection](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-dcp-sparse/README.md)

**Producing task** [kf_kernel_optimization](../../../tasks/kf_kernel_optimization/README.md)

## Purpose

A complete KernelForge (KF) campaign result for the sparse-MLA attention kernel of a **decode-context-parallel (DCP4)** decode leg: GLM-5.2-MXFP4 on MI355X (gfx950), SGLang DCP branch (sglang 93034eba91, v0.5.22 base), decode TP4 EP4 DP1 `--dcp-size 4`. In this layout every rank holds all running requests, the 64 query heads are all-gathered over the DCP group, and each rank attends only to the ~512 of the 2048 top-k slots it owns, returning an LSE so the caller can merge the four partials. The function is `triton_sparse_mla_decode_splitk(..., return_lse=True, lengths=...)`, called from `DeepseekSparseAttnBackend._forward_triton_dcp` once per layer (78) per TARGET_VERIFY with T = 6 x running requests rows.

The handoff covers the chain an engineer or agent repeats for a new model: why the non-DCP kernel work did not apply -> task from metrics-derived synthetic shapes -> 11-iteration campaign (4 kept, 5 orchestration errors, 2 interrupted) -> best 1.691x on the KF driver -> kernel A/B in the serving image + a sweep over every captured row count -> overlay hook -> e2e A/B (bundled with the DCP indexer, then alone) -> what the result does and does not show.

Transferability: [arch:MLA] [arch:DSA] [arch:DCP] [arch:MTP] for the kernel content (any MLA decode whose attention is split over owned KV slots with LSE merge, many short query rows, all heads on one program); [agnostic] for the method: expected-gain arithmetic before the campaign, row-coverage sweep, isolated single-kernel e2e arms, and the traps.

Integrated iter5 serving-image synthetic operator suite, SNR >=30 dB, LSE error <=0.05. Production-input qualification is a separate requirement.

## Run and environment

- [Recorded environment](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-dcp-sparse/items/env/environment.md)

## Results

- **KF iter5 (integrated)** — 1.639143 (reference: pristine 1.0).
- **serving-image A/B iter5 weighted** — 0.038455 (reference: 0.063548 ms).

- [Selected measured evidence and source scope](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-dcp-sparse/items/result/summary.json)

## Reproduction

- [Retained procedure](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-dcp-sparse/items/command)

## Limitations

Integrated iter5 serving-image synthetic operator suite, SNR >=30 dB, LSE error <=0.05. Production-input qualification is a separate requirement.

## Evidence

- [Source projection](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-dcp-sparse/README.md)
