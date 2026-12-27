# End-to-end Decode Kernel Optimization

**Tags** `agent_sys_type:task` `main_propose:analysis` `main_propose:e2e` `main_propose:inprocess` `main_propose:auxiliary` `main_propose:kernel-forge` `scope:di` `goal:reduce-tpot` `kind:workflow` `stage:d` `engine:sglang` `model:deepseek-v4-1-flash` `hardware:mi355x` `attention:csa2` `attention:swa` `moe:routed` `main-kernel:mhc` `main-kernel:fp8-gemm` `main-kernel:sparse-mla` `main-kernel:routed-moe` `main-kernel:dsa-indexer`

## Purpose

Reduce decode TPOT in a disaggregated serving deployment by optimizing
the operators that dominate the measured decode iterations. Start
from a measured rank-local operating point and follow the evidence
through an independent workset gate, a scoped KernelForge candidate,
D-engine integration and an AKLR contribution record.

The worked example used DeepSeek-V4.1-Flash with SGLang and AgentX C320 on
one eight-GPU MI355X node. Its historical objective was a 30% decode-step
reduction and ultimately an AKLR submission. The recorded measurements fell
short of the step objective. The case preserves that outcome and the
candidate boundaries. The model, hardware, and operator tags identify the
reference evidence.

## Inputs and prerequisites

- Before running the native Workflow, follow the
  [workspace and task-book initialization](../../prompts/README.md#initialize-the-workspace-and-task-book),
  complete the mission and read the local instructions. Configure
  [O11y mission refresh](../../prompts/README.md#refresh-the-mission-every-20-minutes)
  when active.
- Use a fixed public or authorized workload, model weights, resolved engine
  and router arguments, image digest and usable container allocation. The
  reference placement was 2P1D, each P TP2/attention DP2/EP2, D TP4/attention
  DP4/EP4, with DSPARK block 5. Verify the engine topology at runtime.
- Select a task-owned artifact directory. Prepare the profile kit,
  per-op Tool 2, whole-step Tool 3 and matching kernel sources for the
  same engine build. Record actual dispatch and graph policy.
- Choose a separate native AKLR image and harness for the contribution
  checks. Allow for GPU graph capture, JIT and profiling time. Review the
  leaf-specific resource requirements before allocating.
- Export the workflow into external workspace storage. Use the original Wiki
  path for `wiki_root`, and supply the model, pinned images and serving
  artifact workspace during static inspection. The native package implements
  the reference C320 workload, DeepSeek operator contracts and parity gates.
  Adapt the workload, operator contracts, tools and validation to a different
  target, and qualify them using that target’s measured evidence.

```sh
wiki="$PWD/agent_sys/inference_wiki"
astk="$PWD/agent_sys/tools/skill/lib/astk.py"
flow=$(python3 "$wiki/utils/export_package.py" decode-kernel-optimization "${WIKI_WORKSPACE:?set a dedicated workspace outside agent_sys}/decode-kernel-optimization")
python3 "$astk" inspect "${flow:?export the workflow first}" \
  --var wiki_root="$wiki" --var model_dir="$MODEL_DIR" \
  --var image="$SGLANG_IMAGE" --var workspace="$FLOW_WORKSPACE" \
  --var aklr_image="$AKLR_IMAGE"
```

Open the exported package with the [task runner skill](../../../tools/skill/agent-sys-task-runner/SKILL.md).
The specialist procedures supply deployment and GPU tools. This DAG carries
their contracts and explicit handoffs, with a CPU program for the parity
decision. Static inspection dispatches no work. The
[Task composition](task-links.json) lists the stable reusable Task IDs
for each native local leaf adapter.

## Task graph

Tool preparation and the baseline can start independently. The parity
leaf requires both the serving measurement and in-process measurements
from the actual run. All downstream leaves consume its scoped decision. Use the canonical
[serving-experiment](../../tasks/serving-experiment/README.md) for baseline
and overlay serving measurements, [trace-analysis](../../tasks/trace-analysis/README.md)
for load and context observations, and the existing kernel specialist
Tasks for in-process preparation, profiling, worksets and Forge.
The native workflow retains its particular typed outputs and parity gate.

| Step | Leaf | Inputs → output | Decision |
| --- | --- | --- | --- |
| 1 | [Prepare in-process tools](assets/prepare_inproc_tools.task/readme.md) | Engine build → `inproc_tool_kit` | Tool 2 exports per-op shapes and timing. Tool 3 measures the full configured speculative D iteration. |
| 2 | [Measure baseline](assets/run_agentx_baseline.task/readme.md) | Deployment and workload → `agentx_e2e_baseline` | Profiler-off C320, observed rank occupancy, repeat, client and D-log measures. |
| 3 | [Derive load shapes](assets/derive_decode_load_shapes.task/readme.md) | Baseline → `decode_load_shapes` | Bound rank bins, graph rows, context length and ISL/OSL caps. |
| 4 | [Profile served decode](assets/profile_served_decode.task/readme.md) | Baseline and shapes → `served_profile_summary` | Capture calibrated live windows and observed dispatch. |
| 5 | [Extract worksets](assets/build_operator_workset.task/readme.md) | Tool kit, shapes and profile → `operator_workset_summary` | Recover correct operator layouts, routing, inputs, timing and independent oracle evidence. |
| 6 | [Gate parity](assets/gate_workset_parity.task/readme.md) | Shapes, profile and workset → `workset_parity` | The CPU program permits only graph buckets supported by paired evidence. |
| 7 | [Run Forge](assets/forge_decode_kernels.task/readme.md) | Workset and parity → `kernel_campaign_summary` | Independently remeasure held-out workloads and test the engaged bundle using Tool 3. |
| 8 | [Reintegrate](assets/reintegrate_decode_kernels.task/readme.md) | Kit, baseline, parity and Forge → `kernel_reintegration_result` | Verify D-only engagement, then compare same-node serving with a local repeat and accuracy evidence. |
| 9 | [Qualify AKLR contribution](assets/qualify_aklr_contribution.task/readme.md) | Forge and reintegration → `aklr_pr_record` | Validate each workload and distinguish contributed sources, qualified routes and runtime hits. |

## Analysis and decisions

Apply the decision steps to the measured target. The numerical examples
below come from the reference DeepSeek-V4.1-Flash C320 run.

1. **Select the operating point.** The full C320 profiling phase had D
   running p50 29 and p90 36 per attention-DP rank. Its steady window
   differed from the full phase. B 21–40 accounted for 95.3% of its D log
   lines, B 1–20 for 0.2% and B >40 for 4.5%. The historical bounds were
   ISL P90 300,117 and OSL P90 2,198 in the load-shape analysis. D context
   grows during generation, so use an independent L distribution for
   attention and indexer cases. Reconsider the method when occupancy
   saturates hot operators or falls toward the single-step fusion regime.
2. **Find the served time that can move.** Compare matched phases and
   graph buckets. The calibrated 21–40 window attributed 32.4% of total
   VERIFY plus DRAFT family time to routed MoE, 20.1% to collectives,
   13.3% to FP8 GEMM, 8.0% to sparse MLA and 6.4% to mHC. The B 1–20
   numbers in the source came from Tool 3. A served capture in that
   bin remains outstanding. Check realistic memory and compute bounds
   before allocating Forge effort.
3. **Check real dispatch and parity.** Use Tool 2 for per-op shapes and
   per-call anchors, Tool 3 for totals and overlay effects. Same graph
   bucket is critical. A B32 overlay can use a different sparse MLA
   kernel variant than B40. Recover exact row counts, per-operator
   layouts, representative expert routing and value-sensitive index
   tensors. The archived tools ran simulated acceptance. Tool 3 at
   L128k used a synthetic prefix before 2,048 tokens of real prefill.
   Capture native prompt processing, KV transfer and speculative
   acceptance for phase and production qualification.
4. **Decide the scoped Forge experiment.** Use performance and
   correctness references independently. The archive matched a served B40
   graph bucket, with Tool 3 total +1.5% and a Tool 2 MoE check under
   different routing/ISL assumptions. Bin S remained open, and some
   mHC/GEMM per-call anchor mismatches were unresolved. Use the specific
   buckets in the receipt and keep unsupported shapes on the incumbent.
   Repeat the workset and bundle checks as each candidate changes.
5. **Verify the candidate's measured effect.** The selected round-3 operator
   measurements show mHC at 2.0432× and 2.0309× on sealed S and M worksets.
   The sparse MLA head failed the production-pool check, so its bundle cannot
   establish a qualified step improvement. Recompare the engaged bundle against its
   matched incumbent at the original operating point.
6. **Use correctness at the appropriate stage.** During iteration use
   curl and a known-answer needle with native acceptance. At milestones
   verify production pool sizes, the same active kernel set, routing,
   native prompt/transfer/decode and workload correctness. Qualify
   the actual candidate in its deployed image and scope.
7. **Verify AKLR serving and route scope.** Use native AKLR qualification,
   verify actual dispatch hits and compare the eligible route with a
   matched local control. Keep the per-kernel numerical/speed bars and
   serving-level quality and effect gates explicit.


### Stage gates

- General KernelForge: validate exact operator workloads, and estimate live headroom from share × measured speedup versus the required comparison noise. The standalone Task defines the general procedure.
- DeepSeek reference pre-serving screen: aim for 2× per operator. Require sealed independent remeasurement of at least 1.5× per selected operator and at least 10% full-step Tool 3 reduction for the bundle before live integration. Record user approval for any timing exception. The original campaign targeted a 30% decode-step reduction.
- Serving qualification: compare engaged D-only native and overlay configurations under the same workload, using a same-node repeat band and independent correctness under the applicable acceptance gate.
- AKLR contribution: historically at least one correct workload per kernel file at 1.05× or more for the kernel contribution, and at least 2% same-node model improvement for a new/expanded route. The contribution and serving qualification are distinct gates.


## Outputs and validation

The DAG exports `aklr_pr_record` and keeps each typed intermediate
available in the run store. Each stage has a completeness validator.
Use the allowed `items_schema` keys in the corresponding `steps/*.yaml.in`
(or `steps/*.yaml` in an export). Keep commands, environment and caveats
in the Handoff README when the stage has no separate item for them.
The workset parity validator recomputes the result from its embedded
load, live profile and tool records. It checks 90% or greater family
coverage, total difference at most 5%, material-family and Tool 2
difference at most 10%, exact VERIFY rows and observed GEMM shapes.
A failed paired comparison blocks Forge. A partial receipt restricts
Forge to its explicitly qualified buckets and caps. The input validator before
reintegration enforces the selected scope and historical Forge screening bars.
Separate trustworthiness validators recompute source-stage baseline, load-shape,
calibrated-profile, serving reintegration and AKLR checks from attached measured
extracts. The profile check compares the observed VERIFY range and each
phase's family total with worker measurements and rebuilds the family split
from the worker kernel rows. Parity requires this whole range to fit the
load bin and pad to one graph bucket. It compares declared image digests,
phase bases and acceptance modes across the pair. It cannot recover those
settings from the capture or prove the origin of the reported GEMM shapes.
Review the commands, source and independent correctness evidence before
reusing a result. Production AKLR claims must also replay the attached
kept reintegration record and match its candidate scope.

From the Infera checkout, check the archived partial receipt using the
workflow package and the same `--var` settings as for inspection.

```sh
TMPDIR="${WIKI_WORKSPACE:?set a dedicated workspace}" python3 "$astk" check --package "${flow:?export the workflow first}" --kind workset_parity \
  --content "$wiki/handoffs/deepseek-v4-1-flash/dsv41-c320-workset-parity/content" \
  --var wiki_root="$wiki" --var model_dir="$MODEL_DIR" \
  --var image="$SGLANG_IMAGE" --var workspace="$FLOW_WORKSPACE" \
  --var aklr_image="$AKLR_IMAGE"
```

## Examples and handoffs

The archived parity receipt is a seedable native record and its CPU gate
recomputes the scope. The remaining examples are operational references:
their task-format artifacts or public summary projections do not contain all
of the native Workflow evidence required to seed individual stages. Recollect
the specified source extracts for a new run.


| Stage | Recorded example | Evidence limit |
| --- | --- | --- |
| AgentX C320 baseline | [Baseline](../../handoffs/deepseek-v4-1-flash/dsv41-c320-baseline/README.md) | The 9.80 ms baseline and 9.85 ms cross-node replicate describe the reported load. |
| Workload shape analysis | [Load shapes](../../handoffs/deepseek-v4-1-flash/dsv41-c320-load-shapes/README.md) | Distinct full-phase and steady windows. |
| Tool 2 and Tool 3 | [DeepSeek nightly port](../../handoffs/deepseek-v4-1-flash/dsv41-decode-bench-tool-nightly/README.md) | Historical runner dependencies and synthetic components. |
| Live calibrated profile | [C320 capture](../../handoffs/deepseek-v4-1-flash/dsv41-calibprof-c320-decode/README.md) | Four real D worker windows in bin M. CPU regeneration uses the retained table. |
| Worksets and exact bucket parity | [Operator cases](../../handoffs/deepseek-v4-1-flash/dsv41-decode-worksets-kfcap/README.md) and [partial parity](../../handoffs/deepseek-v4-1-flash/dsv41-c320-workset-parity/README.md) | Source workset captures and original sealed factories require independent inputs. |
| Forge and reintegration | [Qualified operator results](../../handoffs/deepseek-v4-1-flash/dsv41-decode-kf-campaign/README.md) | Published measurements cover independently validated operator worksets. |
| AKLR | [Contribution and SGLang dispatch](../../handoffs/deepseek-v4-1-flash/dsv41-c320-aklr-integration/README.md) | Per-route A/B was unmeasured. Sources and local qualified measurements have different release states. |

## Similar workflows

- [Serving optimization](../serving-optimization/README.md) covers the broader
  DI loop, including goodput targets, queue diagnosis and non-kernel levers.
- [KernelForge procedure](../../utils/kernel-forge.md) covers workset construction,
  independent remeasurement and general integration.

## Related tasks

- [Serving experiment](../../tasks/serving-experiment/README.md)
- [Trace analysis](../../tasks/trace-analysis/README.md)
- [In-process tool build](../../tasks/decode_bench_tool_build/README.md)
- [Calibrated profiler](../../tasks/calibprof_server_profile/README.md)
- [Operator workset extraction](../../tasks/operator_workset_extraction/README.md)
- [KernelForge](../../tasks/kf_kernel_optimization/README.md)

## References

- Infera Knowledge PR #22, revision `3a34d35b9e25c3e924d498ea5180d4f61a4cc046`
  and the separately tracked [wiki evidence releases](../../versions.json).
- [SGLang profiling workflow](https://docs.sglang.io/docs/developer_guide/benchmark_and_profiling).
- [AKLR contribution adapter](../../../tools/skill/agent-sys-kernel-forge/references/aklr.md).
