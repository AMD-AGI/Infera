# KF campaign: DSA indexer logits + top-2048 (gluon paged-MQA logits + sgl-kernel top-k, MTP verify rows)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:kernel-forge` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:kernel-forge` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic` `main-kernel:dsa-indexer`

**Primary evidence** [Published evidence projection](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-indexer/README.md)

**Producing task** [kf_kernel_optimization](../../../tasks/kf_kernel_optimization/README.md)

## Purpose

A complete KernelForge (KF) campaign result for the DSA top-k indexer of GLM-5.2-MXFP4 decode on MI355X (gfx950): the computation inside SGLang `Indexer._get_topk_paged` for TARGET_VERIFY rows of the decode leg — paged MQA logits over the fp8 index-K cache (aiter gluon kernel `_gluon_deepgemm_fp8_paged_mqa_logits_preshuffle`) followed by an exact top-2048 selection with page-to-slot transform (sgl-kernel `fast_topk_transform_fused`). It runs 21 times per TARGET_VERIFY (the other layers reuse the top-k via `index_share_for_mtp_iteration`) plus once per DRAFT_EXTEND, and the phase-2 decode workset ranked it at **12.4 %** of the distribution-weighted decode iteration — the only decode op whose cost grows with context (`handoff:workset-glm52-decode`).

The chain covered: workset -> KF task (production code copied, pristine == production proven) -> score-based gate calibrated by perturbation -> 16 iteration slots, 9 kept, best iter 15 = **3.153x** on the KF driver (0.4665 -> 0.1352 ms, exact top-k) -> kernel A/B in the serving image (2.77-3.65x, identical sets) -> overlay integration with mode/layout gates -> e2e as part of a three-kernel bundle (TPOT -24 %) -> engagement read-out that showed the indexer ran the KF path only at rows 60-120 -> comparison with newer upstream (top-k v2) and the hazards recorded for an upstream PR.

Exact top-k serving-image operator replay, SNR gate 60 dB; independent matching top-k sets.

## Run and environment

- [Recorded environment](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-indexer/items/env/environment.md)

## Results

- **kf-iter15** — 3.153284x (0.4665 -> 0.1352 ms) (reference: pristine, KF driver, cudagraph).
- **kbench-v0522** — 2.770-3.654x (reference: production kernels in the serving image).
- **upstream-compare-1029** — logits 95-96 us vs aiter main 273-311 us; top-k 47-48 us vs v2 48-96 us (reference: aiter main 6fe1bfc logits, sglang top-k v1/v2).

- [Selected measured evidence and source scope](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-indexer/items/result/summary.json)

## Reproduction

- [Retained procedure](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-indexer/items/command)

## Limitations

Exact top-k serving-image operator replay, SNR gate 60 dB; independent matching top-k sets.

## Evidence

- [Source projection](../../../tasks/kf_kernel_optimization/assets/examples/kf-campaign-indexer/README.md)
