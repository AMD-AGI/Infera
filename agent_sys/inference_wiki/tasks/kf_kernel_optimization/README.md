# Optimize and integrate kernels with Forge

**Tags** `scope:di` `scope:aggregated` `goal:max-tput` `kind:task` `stage:d` `stage:p` `bottleneck:kernel` `method:kernel-forge` `agent_sys_type:task` `main_propose:kernel-forge`

## Purpose

Keep incumbent, workset oracle and deployment score distinct. Inspect driver engagement, challenge inflated baseline anchors, and repeat both workset gates before dispatch promotion and a serving A/B.

## Inputs and prerequisites

An accepted real-input workset with independent validators, live-case weights, expected dispatch and a same-device baseline. Supply the reviewed AKLR and Hyperloom revisions, the authorized budget, GPU and isolated workspace.

## Procedure

From the Infera checkout root, export the task into your
[workspace](../../README.md#export-and-inspect-native-packages),
then inspect the exported package with ASTK.

```sh
astk="$PWD/agent_sys/tools/skill/lib/astk.py"
wiki="$PWD/agent_sys/inference_wiki"
package=$(python3 "$wiki/utils/export_package.py" kf_kernel_optimization "${WIKI_WORKSPACE:?set a dedicated workspace outside agent_sys}/kf_kernel_optimization")
python3 "$astk" inspect "${package:?export the task first}" --var infera_repo="$PWD" --var model_dir="$MODEL_DIR" --var image="$IMAGE"
python3 "$astk" show "${package:?export the task first}" --var infera_repo="$PWD" --var model_dir="$MODEL_DIR" --var image="$IMAGE"
```

Use the [task runner skill](../../../tools/skill/agent-sys-task-runner/SKILL.md)
to prepare and execute the AI leaf. Supply the matching workload, accelerator
allocation and pinned image. Some historical command items refer to pinned
source revisions or fixtures whose public availability varies. Use their
recorded dependencies and limits when deciding whether to reproduce or
port the method.

## Outputs and validation

The [stage gates](../../workflows/decode-kernel-optimization/README.md#stage-gates) describe how the general Forge contract, DeepSeek reference pre-serving screen, serving qualification and AKLR contribution interact.

The native leaf produces kernel campaign result (`kernel_campaign_result`). The original validator and its graph permissions govern what is accepted. A seal verifies that output contract. Live GPU or serving claims require the checks and measured comparisons defined in the leaf.

## Examples and handoffs

- [DeepSeek-V4.1 Flash C320 AKLR qualified operator workloads](../../handoffs/deepseek-v4-1-flash/dsv41-c320-aklr-integration/README.md)
- [DeepSeek-V4.1 decode validated KernelForge operator improvements](../../handoffs/deepseek-v4-1-flash/dsv41-decode-kf-campaign/README.md). [Package evidence](assets/examples/dsv41-decode-kf-campaign/README.md)
- [Locate the binding PD stage (queue states, Little's law)](../../handoffs/glm-5-2/bottleneck-localization/README.md)
- [Correctness gates with real acceptance](../../handoffs/glm-5-2/correctness-gates/README.md)
- [GLM-5.2 DCP sparse MLA validated synthetic operator benchmark](../../handoffs/glm-5-2/kf-campaign-dcp-sparse/README.md). [Package evidence](assets/examples/kf-campaign-dcp-sparse/README.md)
- [GLM-5.2 fused indexer validated operator benchmark](../../handoffs/glm-5-2/kf-campaign-fused-indexer/README.md). [Package evidence](assets/examples/kf-campaign-fused-indexer/README.md)
- [KF campaign: DSA indexer logits + top-2048 (gluon paged-MQA logits + sgl-kernel top-k, MTP verify rows)](../../handoffs/glm-5-2/kf-campaign-indexer/README.md). [Package evidence](assets/examples/kf-campaign-indexer/README.md)
- [KernelForge campaign: GLM-5.2 MXFP4 routed MoE (a4w4, EP1 decode), with the roofline directive](../../handoffs/glm-5-2/kf-campaign-moe-mxfp4/README.md). [Package evidence](assets/examples/kf-campaign-moe-mxfp4/README.md)
- [KF campaign: decode sparse MLA (Triton `triton_sparse_mla_fwd`, 64-head fp8, MTP verify rows)](../../handoffs/glm-5-2/kf-campaign-sparse-mla/README.md). [Package evidence](assets/examples/kf-campaign-sparse-mla/README.md)
- [GLM-5.2 decode kernel overlay installation and engagement checks](../../handoffs/glm-5-2/kf-decode-overlay/README.md)
- [GLM-5.2 KernelForge integration overview](../../handoffs/glm-5-2/kf-overlay-integration/README.md). [Package evidence](assets/examples/kf-overlay-integration/README.md)
- [Simulated acceptance waives correctness](../../handoffs/glm-5-2/sim-acceptance-waiver/README.md)
- [Muse compact-A4 MoE grouped expert weight sweep](../../handoffs/muse-spark-open/muse-compact-a4-weight-sweep/README.md)
- [Muse DFlash draft attention split-KV kernel at larger batch sizes](../../handoffs/muse-spark-open/muse-dflash-draft-split-kv/README.md)
- [Muse contiguous HiCache host/device transfers](../../handoffs/muse-spark-open/muse-hicache-contiguous-transfer/README.md)
- [Muse VERIFY full attention device-planned equal-split worklist](../../handoffs/muse-spark-open/muse-length-aware-verify-worklist/README.md)
- [Muse host radix cache insert walk with key offsets](../../handoffs/muse-spark-open/muse-radix-offset-insert/README.md)
- [Muse exact sparse fused top-k for speculative VERIFY](../../handoffs/muse-spark-open/muse-speculative-fused-topk/README.md)
- [Muse SWA VERIFY persistent equal-split kernel](../../handoffs/muse-spark-open/muse-swa-verify-equal-split/README.md)
- [DeepSeek-V4.1 vLLM indexer and sparse MLA overlay A/B3](../../handoffs/deepseek-v4-1-flash/dsv41-vllm-indexer-sparse-mla-ab3/README.md)
- [DeepSeek-V4.1 SGLang P3 FP8 sparse prefill](../../handoffs/deepseek-v4-1-flash/dsv41-sglang-p3-fp8-sparse-prefill/README.md)
- [DeepSeek-V4.1 SGLang P4 sparse-MLA port from vLLM](../../handoffs/deepseek-v4-1-flash/dsv41-sglang-p4-vllm-sparse-prefill/README.md)
- [DeepSeek-V4.1 corrected sparse MLA MX_QK production-pool integration](../../handoffs/deepseek-v4-1-flash/dsv41-sparse-mla-exact64-reintegration/README.md)

- [Sparse MLA upstream rebase operator validation](../../handoffs/glm-5-2/sglang-sparse-mla-rebase/README.md)

### Original expert experiment examples

- [GLM-5.2 vLLM Gluon flattened-row FP8 indexer in aggregate decode](../../handoffs/glm-5-2/glm-vllm-gluon-indexer-flattened-rows/README.md)
- [GLM-5.2 vLLM sorted exact Triton decode top-k](../../handoffs/glm-5-2/glm-vllm-sorted-exact-decode-topk/README.md)
- [GLM-5.2 SGLang MegaMoE TP decode interactivity at C208](../../handoffs/glm-5-2/glm52-megamoetp-qualified-interactivity/README.md)
- [DeepSeek-V4.1 vLLM native FP8 combine collective qualification](../../handoffs/deepseek-v4-1-flash/dsv41-vllm-fp8-combine-collective/README.md)

### Qwen3.8-Flash-Next on MI455X

- [Qwen3.8-Flash-Next KernelForge decode kernels on the SGLang fork head (one MI455X, AgentX FAST)](../../handoffs/qwen-3-8-flash-next/qwen38-forge-kernels/README.md)

## Similar tasks

- [gemm retune](../gemm_retune/README.md). Prefer config tuning when the incumbent kernel already exposes an applicable table.

## Related tasks

- [operator workset extraction](../operator_workset_extraction/README.md). Preserve the validated timing boundary and numerical reference across the adapter.
- [agentx experiment review](../agentx_experiment_review/README.md). Assess candidate serving A/B and leave-one-out evidence separately from the Forge score.

## References

Original Infera Knowledge draft task `kf_kernel_optimization`. [Parent brief](assets/main.task/readme.md) · [Leaf contract](assets/kf_kernel_optimization.task/readme.md).

[Forge tools and AKLR integration](../../utils/kernel-forge.md) and the [maintained Forge skill](../../../tools/skill/agent-sys-kernel-forge/SKILL.md).

[End-to-end decode kernel optimization](../../workflows/decode-kernel-optimization/README.md).
