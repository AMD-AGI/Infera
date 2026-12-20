# Profiling, worksets, GEMM tuning and KernelForge

**Tags** `scope:di` `goal:max-tput` `kind:index` `stage:p` `stage:d` `bottleneck:kernel` `method:profiling` `method:decode-bench` `method:workset-extraction` `method:gemm-tuning` `method:kernel-forge`

These six task templates come from Infera Knowledge. Each preserves the
task graph, output kinds, permission model, AI leaf instructions and validator
entrypoints with the documented portability adaptations. Canonical Handoffs
preserve qualified experiment parameters, evidence, necessary controls and
applicability limitations. Export a Task before dispatching its leaves on an
allocated serving stack. Use the evidence to set up and challenge the experiment.

See [Forge reproduction coverage](../utils/forge-readiness.md) for the exact
boundary of each example, including calibrated and stock capture, the two
in-process tool types, MTP, workset validation, serving and AKLR integration.

| Start from | Task template | Use a recorded handoff |
| --- | --- | --- |
| End-to-end experiments are long and the suspected change affects one decode path | [Decode-bench tool build](decode_bench_tool_build/README.md) | [Fake input](../handoffs/glm-5-2/tool-fake-input-decode/README.md), [in-process decode](../handoffs/glm-5-2/tool-inprocess-step-bench/README.md), [per-operator replay](../handoffs/glm-5-2/tool-perop-microbench/README.md), [DeepSeek port](../handoffs/deepseek-v4-1-flash/dsv41-decode-bench-tool-nightly/README.md) |
| Phase or kernel ownership is uncertain at the measured operating point | [Kernel profiling](kernel_profiling/README.md) | [Live PD capture](../handoffs/glm-5-2/profile-e2e-live-server/README.md), [decode-side prefill shapes](../handoffs/glm-5-2/profile-decode-side-prefill-shapes/README.md), [TP8 EP sweep](../handoffs/glm-5-2/sweep-tp8-ep8-vs-ep1/README.md) |
| GPU graph or symbol attribution needs an independent check | [Calibrated server profile](calibprof_server_profile/README.md) | [DeepSeek AgentX C320 capture](../handoffs/deepseek-v4-1-flash/dsv41-calibprof-c320-decode/README.md) |
| The profile finds a hot operator whose batch and context shapes vary at live load | [Operator workset extraction](operator_workset_extraction/README.md) | [GLM-5.2 measured distribution and oracle correction](../handoffs/glm-5-2/workset-glm52-decode/README.md), [DeepSeek real-routing and indexer cases](../handoffs/deepseek-v4-1-flash/dsv41-decode-worksets-kfcap/README.md) |
| The deployed GEMM backend dispatches an untuned table entry | [GEMM retune](gemm_retune/README.md) | [Exact-M harvesting](../handoffs/glm-5-2/gemm-retune-decode/README.md), [Qualified DeepSeek native workloads](../handoffs/deepseek-v4-1-flash/dsv41-c320-aklr-integration/README.md) |
| An independently timed operator has enough verified share for a replacement | [KernelForge optimization and integration](kf_kernel_optimization/README.md) | [Exact fused indexer measurements](../handoffs/glm-5-2/kf-campaign-fused-indexer/README.md), [GLM overlay dispatch](../handoffs/glm-5-2/kf-overlay-integration/README.md), [DeepSeek measured operator improvements](../handoffs/deepseek-v4-1-flash/dsv41-decode-kf-campaign/README.md) |

## Worked workflow

The [End-to-end decode kernel optimization](../workflows/decode-kernel-optimization/README.md)
links native phases for the two profiling arms, independent in-process boundaries,
live workset cases, Forge evaluation, serving reintegration and AKLR.
Read the recorded qualification scope and remaining evidence gaps before
reusing a candidate.

## Evidence and decisions

- Follow the observation chain from live operating point through phase
  attribution, rank-local occupancy, representative workset and independent
  serving A/B. Preserve kernel timing and shape capture as separate observations
  when the graph mode makes one of them unavailable.
- Verify that the timed region calls the implementation being optimized. Keep
  assembly and unpacking that occur only in the harness outside it. Keep the
  incumbent on the same device and profile point and check the first baseline
  before allowing other campaigns on the machine to start.
- Check exact engagement on the real serving path. The qualified GLM
  fused-indexer and DeepSeek GEMM workloads establish operator-level
  improvements within their measured scope. Replay gates and E2E guardrails
  determine serving adoption independently.
- Treat retained offline or simulated-acceptance measurements as the operating
  point they describe. Check real acceptance and workload correctness when
  moving a candidate to the production configuration.
- Check each handoff's retained and external artifacts before running its
  historical command. Image pins, SDK behavior and modified engine branches can
  differ. The original handoff measurements and the release validation carry
  separate provenance.

## Source and licenses

The six task graphs, their briefs, original validators and selected historical
evidence come from Infera Knowledge. The Wiki uses the
[Apache License 2.0](../LICENSE). Preserve the applicable upstream
licenses and original attribution on copied implementation excerpts.
The historical recommendations and acceptance gates are retained with their
source evidence.

The model-specific Handoffs are curated projections of reviewed source
packups and original runs. They retain verified attachment bytes where
portable, with site aliases, publication transformations and dependency
omissions marked. Their admission follows the [public release eligibility
rules](../MAINTENANCE.md#public-release-eligibility). Validate the runtime
against the recorded scope before sealing a new execution.

## Expert diagnostic replay utilities

| Utility | Canonical Task | Example |
| --- | --- | --- |
| [vLLM server metrics](../utils/vllm_metrics.py) | [Queue residence](queue-residence/README.md) | [Actual DS five-point sweep](../handoffs/deepseek-v4-1-flash/llying-dsv41-original-pd-queue-sweep/README.md) |
| [Live scheduler sampler](../utils/metrics_sampler.py) and [counter residence](../utils/residence.py) | [Queue residence](queue-residence/README.md) | [Actual GLM vLLM rank samples](../handoffs/glm-5-2/llying-glm-vllm-rank-queue-little-law/README.md) |
| [Step-log fit](../utils/step_log_analysis.py) and [request trace analyzer](../utils/trace_analysis.py) | [Trace analysis](trace-analysis/README.md) | [DS K39 exact score and per-rank step replay](../handoffs/deepseek-v4-1-flash/llying-dsv41-k39-trace-step-replay/README.md) |
| [Device span attribution](../utils/profile_spans.py) | [Kernel profiling](kernel_profiling/README.md) | [Actual SGLang trace interval replay](../handoffs/glm-5-2/llying-glm-sglmain-actual-gpu-span-analysis/README.md) |
| [A/B/A comparison replay](../utils/compare_measurements.py) | [AgentX experiment review](agentx_experiment_review/README.md) | [DS MoE paired component comparisons](../handoffs/deepseek-v4-1-flash/llying-dsv41-moe-aba-comparison-replay/README.md) |
| [Joined-cohort occupancy replay](../utils/replay_diagnostics.py) | [Queue residence](queue-residence/README.md) | [GLM SGLang C80/C112 joined diagnostic](../handoffs/glm-5-2/llying-glm52-pd-residence-c80-c112-closure/README.md) |
