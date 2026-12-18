# Profiling, worksets, GEMM tuning and KernelForge

**Tags** `scope:di` `goal:max-tput` `kind:index` `stage:p` `stage:d` `bottleneck:kernel` `method:profiling` `method:decode-bench` `method:workset-extraction` `method:gemm-tuning` `method:kernel-forge`

These six task templates come from Infera Knowledge. Each retains the original
task graph, output kinds, permission model, AI leaf instructions and validator
entrypoints. Their canonical historical handoffs preserve experiment parameters,
measured evidence, failed attempts and the conditions that made each decision
transferable. Export the task before running its leaf on an allocated serving stack. Use the historical
evidence to set up and challenge the experiment.

See [Forge reproduction coverage](../utils/forge-readiness.md) for the exact
boundary of each example, including calibrated and stock capture, the two
in-process tool types, MTP, workset validation, serving and AKLR integration.

| Start from | Task template | Use a recorded handoff |
| --- | --- | --- |
| End-to-end experiments are long and the suspected change affects one decode path | [Decode-bench tool build](decode_bench_tool_build/README.md) | [Fake input](../handoffs/glm-5-2/tool-fake-input-decode/README.md), [in-process decode](../handoffs/glm-5-2/tool-inprocess-step-bench/README.md), [per-operator replay](../handoffs/glm-5-2/tool-perop-microbench/README.md), [DeepSeek port](../handoffs/deepseek-v4-1-flash/dsv41-decode-bench-tool-nightly/README.md) |
| Phase or kernel ownership is uncertain at the measured operating point | [Kernel profiling](kernel_profiling/README.md) | [Live PD capture](../handoffs/glm-5-2/profile-e2e-live-server/README.md), [decode-side prefill shapes](../handoffs/glm-5-2/profile-decode-side-prefill-shapes/README.md), [TP8 EP sweep](../handoffs/glm-5-2/sweep-tp8-ep8-vs-ep1/README.md) |
| GPU graph or symbol attribution needs an independent check | [Calibrated server profile](calibprof_server_profile/README.md) | [DeepSeek AgentX C320 capture](../handoffs/deepseek-v4-1-flash/dsv41-calibprof-c320-decode/README.md) |
| The profile finds a hot operator whose batch and context shapes vary at live load | [Operator workset extraction](operator_workset_extraction/README.md) | [GLM-5.2 measured distribution and oracle correction](../handoffs/glm-5-2/workset-glm52-decode/README.md), [DeepSeek real-routing and indexer cases](../handoffs/deepseek-v4-1-flash/dsv41-decode-worksets-kfcap/README.md) |
| The deployed GEMM backend dispatches an untuned or suspicious table entry | [GEMM retune](gemm_retune/README.md) | [Exact-M decode](../handoffs/glm-5-2/gemm-retune-decode/README.md), [padded-M prefill plan](../handoffs/glm-5-2/gemm-retune-prefill-bucketed/README.md), [DeepSeek rejected retune](../handoffs/deepseek-v4-1-flash/dsv41-gemm-retune-nightly/README.md) |
| An independently timed operator has enough verified share for a replacement | [KernelForge optimization and integration](kf_kernel_optimization/README.md) | [DCP indexer real-input failure](../handoffs/glm-5-2/kf-campaign-dcp-indexer/README.md), [fused indexer serving regression](../handoffs/glm-5-2/kf-campaign-fused-indexer/README.md), [GLM overlay](../handoffs/glm-5-2/kf-overlay-integration/README.md), [DeepSeek campaign, integration and leave-one-out](../handoffs/deepseek-v4-1-flash/dsv41-decode-kf-campaign/README.md) |

## Worked workflow

The [DeepSeek-V4.1 Flash C320 decode-kernel workflow](../workflows/dsv41-c320-decode-kernels/README.md)
links native phases for the two profiling arms, independent in-process boundaries,
live workset cases, Forge evaluation, serving reintegration and AKLR. It also
points to accuracy-invalid, open timing and corrected arms separately.

## Evidence and decisions

- Follow the observation chain from live operating point through phase
  attribution, rank-local occupancy, representative workset and independent
  serving A/B. Preserve kernel timing and shape capture as separate observations
  when the graph mode makes one of them unavailable.
- Verify that the timed region calls the implementation being optimized. Keep
  assembly and unpacking that occur only in the harness outside it. Keep the
  incumbent on the same device and profile point and check the first baseline
  before allowing other campaigns on the machine to start.
- Check exact engagement on the real serving path. The GLM fused-indexer
  candidate and the DeepSeek GEMM retune demonstrate why favorable microbench
  numbers can fail to produce a serving gain. Replay gates and E2E guardrails
  decide adoption independently.
- Treat retained offline or simulated-acceptance measurements as the operating
  point they describe. Check real acceptance and workload correctness when
  moving a candidate to the production configuration.
- Check each handoff's retained and external artifacts before running its
  historical command. Image pins, SDK behavior and modified engine branches can
  differ. The original handoff measurements and the release validation carry
  separate provenance.

## Source and licenses

The six task graphs, their briefs, original validators and selected historical
evidence come from Infera Knowledge. They are distributed under the
[Apache License 2.0](LICENSE.Apache-2.0). Follow the upstream notices on copied
implementation excerpts and preserve original attribution. The historical
recommendations and acceptance gates are retained with their source evidence.

The GLM-5.2 handoffs are draft historical examples. The five DeepSeek handoffs
are extracts of release proposals undergoing source review. They retain
verified source attachment bytes where portable, with site aliases and
dependency omissions marked. Publication in this Wiki does not carry
forward any private-store seal.
