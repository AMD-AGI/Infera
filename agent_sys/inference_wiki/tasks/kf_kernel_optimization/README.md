# Optimize and integrate kernels with Forge

**Tags** `scope:di` `scope:aggregated` `goal:max-tput` `kind:task` `stage:d` `stage:p` `bottleneck:kernel` `method:kernel-forge` `agent_sys_type:task` `main_propose:kernel-forge`

## Purpose

Keep incumbent, workset oracle and deployment score distinct. Inspect driver engagement, challenge inflated baseline anchors, and repeat both workset gates before dispatch promotion and a serving A/B.

## Inputs and prerequisites

An accepted real-input workset with independent validators, live-case weights, expected dispatch and a same-device baseline. Supply the reviewed AKLR and Hyperloom revisions, the authorized budget, GPU and isolated workspace.

## Procedure

From the Infera checkout root, export the task into your
[workspace](../../CONTRIBUTING.md#export-and-inspect-native-packages),
then inspect the exported package with ASTK.

```sh
astk="$PWD/agent_sys/tools/skill/lib/astk.py"
wiki="$PWD/agent_sys/inference_wiki"
package=$(python3 "$wiki/utils/export_package.py" kf_kernel_optimization "${WIKI_WORKSPACE:?set a dedicated workspace outside agent_sys}/kf_kernel_optimization")
python3 "$astk" inspect "${package:?export the task first}"
python3 "$astk" show "${package:?export the task first}"
```

Use the [task runner skill](../../../tools/skill/agent-sys-task-runner/SKILL.md)
to prepare and execute the AI leaf. Supply the matching workload, accelerator
allocation and pinned image. Some historical command items refer to pinned
source branches or fixtures whose public availability varies. Use their
recorded dependencies and limits when deciding whether to reproduce or
port the method.

## Outputs and validation

The native leaf produces kernel campaign result (`kernel_campaign_result`). The original validator and its graph permissions govern what is accepted. A seal verifies that output contract. Live GPU or serving claims require the checks and measured comparisons defined in the leaf.

## Examples and handoffs

- [kf-campaign-dcp-indexer](../../handoffs/glm-5-2/kf-campaign-dcp-indexer/README.md). KF campaign: DCP4 split indexer (owned-page logits + local top-2048 + all_gather merge) — 2.39x synthetic, slower in-model. [Package source](assets/examples/kf-campaign-dcp-indexer/README.md).
- [kf-campaign-dcp-sparse](../../handoffs/glm-5-2/kf-campaign-dcp-sparse/README.md). KF campaign: DCP4 decode sparse MLA (Triton split-K over owned slots + LSE, 64 all-gathered heads). [Package source](assets/examples/kf-campaign-dcp-sparse/README.md).
- [kf-campaign-fused-indexer](../../handoffs/glm-5-2/kf-campaign-fused-indexer/README.md). KF campaign: gfx950 fused decode DSA indexer (rows <= 48) - exact 1.33-1.40x operator, no end-to-end gain. [Package source](assets/examples/kf-campaign-fused-indexer/README.md).
- [kf-campaign-indexer](../../handoffs/glm-5-2/kf-campaign-indexer/README.md). KF campaign: DSA indexer logits + top-2048 (gluon paged-MQA logits + sgl-kernel top-k, MTP verify rows). [Package source](assets/examples/kf-campaign-indexer/README.md).
- [kf-campaign-moe-mxfp4](../../handoffs/glm-5-2/kf-campaign-moe-mxfp4/README.md). KernelForge campaign: GLM-5.2 MXFP4 routed MoE (a4w4, EP1 decode), with the roofline directive. [Package source](assets/examples/kf-campaign-moe-mxfp4/README.md).
- [kf-campaign-sparse-mla](../../handoffs/glm-5-2/kf-campaign-sparse-mla/README.md). KF campaign: decode sparse MLA (Triton `triton_sparse_mla_fwd`, 64-head fp8, MTP verify rows). [Package source](assets/examples/kf-campaign-sparse-mla/README.md).
- [kf-overlay-integration](../../handoffs/glm-5-2/kf-overlay-integration/README.md). KF kernels back into SGLang: the sitecustomize overlay, its e2e A/B results, and an overview of the six GLM-5.2 campaigns. [Package source](assets/examples/kf-overlay-integration/README.md).
- [dsv41-decode-kf-campaign](../../handoffs/deepseek-v4-1-flash/dsv41-decode-kf-campaign/README.md). dsv41-decode-kf-campaign: DSv4.1-Flash decode KernelForge rounds 1-3, overlay integration, c320 AgentX e2e on the nightly and AKLR 0.5.23 images, AKLR submission (MI355X). [Package source](assets/examples/dsv41-decode-kf-campaign/README.md).

See the [source notice](../TOOLS.md#source-and-licenses).

- [dsv41-c320-reintegration](../../handoffs/deepseek-v4-1-flash/dsv41-c320-reintegration/README.md). Separates accuracy-invalid MX_QK arms, the open nightly timing result and corrected Forge/AKLR arms.
- [AKLR integration](../../handoffs/deepseek-v4-1-flash/dsv41-c320-aklr-integration/README.md). Independent task verdict and local adapter result.

- Supporting serving handoffs. [kf-decode-overlay](../../handoffs/glm-5-2/kf-decode-overlay/README.md), [decode](../../handoffs/glm-5-2/decode/README.md), [bottleneck-localization](../../handoffs/glm-5-2/bottleneck-localization/README.md), [correctness-gates](../../handoffs/glm-5-2/correctness-gates/README.md), [sim-acceptance-waiver](../../handoffs/glm-5-2/sim-acceptance-waiver/README.md).

- [Muse TP8 kernel composition](../../handoffs/muse-spark-open/pdx-muse-tp8-kernel-composition/README.md).
  Scoped historical VERIFY and EXTEND combinations with controlled results.

Additional historical reference Handoffs demonstrate related executed
operations and recorded comparisons. Their original Task identity and
measurement limits remain in the source evidence.

- [GLM-5.2 DPA kernel overlay and measured serving comparison](../../handoffs/glm-5-2/glm52-dpa-kernel-e2e/README.md)
- [Triton sparse MLA slow path when the KV pool tensor > 2 GiB](../../handoffs/glm-5-2/sparse-mla-2gib/README.md)

## Similar tasks

- [gemm retune](../gemm_retune/README.md). Prefer config tuning when the incumbent kernel already exposes an applicable table.

## Related tasks

- [operator workset extraction](../operator_workset_extraction/README.md). Preserve the validated timing boundary and numerical reference across the adapter.
- [agentx experiment review](../agentx_experiment_review/README.md). Assess candidate serving A/B and leave-one-out evidence separately from the Forge score.

## References

Original Infera Knowledge draft task `kf_kernel_optimization`. [Parent brief](assets/main.task/readme.md) · [Leaf contract](assets/kf_kernel_optimization.task/readme.md).

[Forge tools and AKLR integration](../../utils/kernel-forge.md) and the [maintained Forge skill](../../../tools/skill/agent-sys-kernel-forge/SKILL.md).

[DeepSeek-V4.1 Flash C320 decode workflow](../../workflows/dsv41-c320-decode-kernels/README.md).
