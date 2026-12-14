# KernelForge tools and reproduction coverage

**Tags** `scope:di` `goal:max-tput` `kind:tool` `stage:p` `stage:d` `engine:sglang` `bottleneck:kernel` `method:kernel-forge` `method:profiling` `method:workset` `model:deepseek-v4-1-flash` `model:glm-5-2`

Use [the Forge procedure](kernel-forge.md) to select the operator, run
the maintained skill and qualify the returned candidate. Use this page
to choose the corresponding tool or handoff and check which part of the
original experiment can be repeated from public files. A saved benchmark,
a rerunnable CPU report and a GPU execution kit support different claims.

| Step | Coverage | Entry and boundary |
| --- | --- | --- |
| 1. Jiejing profiler and a stock live capture | Procedure and calibrated SDK kit | [One profiling task](../tasks/calibprof_server_profile/README.md) covers stock selected regions or Torch, the fork's steady live window and a separate capture-site attribution arm. Its stock smoke covers tool operation. The [C320 handoff](../tasks/calibprof_server_profile/assets/examples/dsv41-calibprof-c320-decode/README.md#reproduce-the-retained-tables-on-cpu) preserves the four-rank fork result. Supply the serving launch harness and original traces for a live replay. |
| 2. Fake-input, decode only | Source-derived implementation and usage | [Tool 1 on GLM-5.2](../tasks/decode_bench_tool_build/assets/examples/tool-fake-input-decode/README.md) includes launcher, client, round gate, fake-handoff fixes and measured curves. It runs the production D scheduler, graph and MTP path with fake bootstrap and unwritten prompt KV. Its reported capacity and step timing use that boundary. P forward, transport, semantic quality and a same-shape matched real-PD comparison remain outside the record. |
| 3. In-process benchmark implementation and use | GLM-5.2 implementations and DeepSeek selected evidence | The [GLM-5.2 whole-step example](../tasks/decode_bench_tool_build/assets/examples/tool-inprocess-step-bench/README.md) includes the maintained driver snapshot, rank layout, runners, graph probes and CPU tests. Its [per-op companion](../tasks/decode_bench_tool_build/assets/examples/tool-perop-microbench/README.md) includes core excerpts and a porting skeleton. The [DeepSeek port](../tasks/decode_bench_tool_build/assets/examples/dsv41-decode-bench-tool-nightly/README.md) retains its port notes, shape and timing artifacts, runner recipe and an archived command. That command references external common helpers, runner sources and image overlay omitted from the public extract. |
| 4. Complete real P and D forward reproduction with MTP | Partial | Tool 3 runs the real weights, model routing and complete configured speculative **decode iteration**, including draft, verify, accept/commit and graph replay. The DeepSeek grid used simulated acceptance, synthetic prefix KV before the final 2,048-token prefill and direct worker calls. Tool 2 performs real prefix forward at ISL 4,096 with balanced MoE routing and simulated acceptance. Its 32k prefill bootstrap hit the SWA pool limit. Full real prompt prefill and native MTP acceptance across both production PD legs remain outside the in-process validation scope. [Exact forward and validation boundaries](../tasks/decode_bench_tool_build/assets/examples/dsv41-decode-bench-tool-nightly/README.md#boundary) |
| 5. Extract and cross-check a workset | Method and original comparisons, partial independent replay | [DeepSeek case contracts](../tasks/operator_workset_extraction/assets/examples/dsv41-decode-worksets-kfcap/README.md) preserve five operator families, cases, anchors, counterexamples and the actual relationship to Tool 2, Tool 3 and the live profile. The [GLM-5.2 case](../tasks/operator_workset_extraction/assets/examples/workset-glm52-decode/README.md) preserves a separate 13-definition, 80-workload exercise and the reference correction. Sealed factories, some value-sensitive tensors and about 56 GB of DeepSeek indexer captures remain outside the extract. [Three-way corroboration](#deepseek-v41-validation-chain) |
| 6. SGLang and DeepSeek-V4.1 Flash Forge example | Worked results with the maintained entrypoint | [December 6 evidence archive](../tasks/kf_kernel_optimization/assets/examples/dsv41-decode-kf-campaign/README.md) has three Forge rounds, five op families and exact source-version and qualification boundaries. Use [the maintained Infera Forge skill](../../tools/skill/agent-sys-kernel-forge/SKILL.md) with a compatible workset. The archived campaign factories and old environment are external. The later measurements below continue the case. |
| 7. Forge result into real serving | Measured end-to-end and integration procedure | The [C320 serving records](../tasks/kf_kernel_optimization/assets/examples/dsv41-decode-kf-campaign/README.md#progress-over-time-updated-2026-12-06) preserve D-only overlay activation, reported engagement and same-node arms. A rerun requires a new authorized deployment with matching engine image, workload, candidate source, staged overlay and client dependencies. The original wrapper expects a separate deployment chain. Its timing used forced acceptance. |
| 8. AKLR integration | Actual integration, proposed kernels and measured dispatch | The [AKLR integration record](../tasks/kf_kernel_optimization/assets/examples/dsv41-decode-kf-campaign/README.md#aklr-integration-2026-12-02---2026-12-05) covers contracts, workload qualification and actual SGLang serving coverage. Use [the maintained native adapter](../../tools/skill/agent-sys-kernel-forge/references/aklr.md) with the chosen image and native AKLR harness. Open proposals and a locally staged serving arm have separate release status. [December 10 follow-up](#december-10-aklr-follow-up) |

## DeepSeek V4.1 validation chain

1. **Locate the expensive served phases.** Keep the profiler-off AgentX
   C320 2P1D measurement. Use a separate calibrated four-rank D window
   and qualify step counts, timing and graph coverage. The recorded
   window identifies VERIFY and DRAFT time by family. Shapes were not
   available from the graph-on trace and came from a separate source.
   Preserve that distinction. [Live C320 capture](../tasks/calibprof_server_profile/assets/examples/dsv41-calibprof-c320-decode/README.md)
2. **Use each in-process tool for a different comparison.** Tool 2 exports
   per-op layout, dispatch shapes and a per-call graph-replay anchor under
   its controlled inputs. Tool 3 measures the complete configured
   speculative decode step and candidate bundle on actual model weights,
   and uses the model router on generated tokens. The recorded Tool 2
   L4k result and Tool 3 long-context result have different prefix and
   routing conditions. Tool 3 matched two L settings against one directly
   comparable B32 serving bin, with two additional indirect comparisons.
   The original broader parity gate remained open. Small-batch MoE
   disagreement is visible, so do not average the tools into one oracle.
   [Bench port and calibration](../tasks/decode_bench_tool_build/assets/examples/dsv41-decode-bench-tool-nightly/README.md#boundary)
3. **Make and qualify each workset.** Join the served mode and observed
   rank-local batch bins to Tool 2's shape export, engine dispatch source
   and captured routing or index values. Retain the real cases where
   regularized input would hide a selector, quantization or load-balance
   risk. Compare the unchanged candidate's per-call baseline with the
   in-model anchor and inspect disagreements against the live profile.
   Seal an independent production-oracle and timing check. Reserve
   validation cases from different seeds or disjoint measured shapes and
   track unsupported cases. In the DeepSeek archive, the per-op baselines,
   whole-step overlays and C320 serving data are connected by their
   boundaries and measured dispatch. The independent per-case oracle
   remains a separate gate for exported workloads.
   [DeepSeek workset and anchors](../tasks/operator_workset_extraction/assets/examples/dsv41-decode-worksets-kfcap/README.md)
4. **Reintegrate only an engaged candidate.** Check graph replay and per-op
   hits for native and candidate arms in Tool 3. Follow with the same-node,
   profiler-off live serving comparison. Verify effective P and D engine
   commands, matched load and active dispatch for each rank. Report
   fallback, unsupported graph buckets and any changed base image. Use
   `curl` and a known-answer needle during iteration. Apply native
   acceptance and the [stage and final correctness policy](../workflows/reference/validation.md)
   at milestones. Preserve historical simulated-acceptance timing as
   timing evidence. [Forge and C320 overlay integration](../tasks/kf_kernel_optimization/assets/examples/dsv41-decode-kf-campaign/README.md)

To establish complete P and D reproduction, record a paired qualification
trace on the target image with actual prompt prefill, KV construction and
transfer, real draft, target verify, acceptance, extend and commit, and
the configured graph, rank and backend paths. Use a real workload and
native acceptance, compare resolved dispatch and tensor shapes phase by
phase, and confirm expected output and the measured serving boundary.
The documented Tool 1, Tool 2 and Tool 3 trials isolate portions of that
chain, and keep their own eligibility gates. [Serving measurements and evidence](../workflows/reference/evidence.md)

## December 5 accuracy correction

The original December 5 six-arm table includes Forge p50 TPOT of 8.03 and
8.05 ms on the 0.5.23 image. The later routing audit invalidated both rows
for promotion. The MX_QK overlay collapsed expert routing and recorded a
routing L1 near 0.81. Preserve the original figures as timings of the invalid
arm. On the separate nightly 9.93 to 8.68 ms result, the exact compared arms
still lack the later routing guard. Use the corrected arms and their
comparison boundary when deciding which overlay to qualify.
[Reintegration handoff](../handoffs/dsv41-c320-reintegration/README.md)

## December 10 AKLR follow-up

**Tags** `scope:di` `goal:max-tput` `kind:example` `stage:d` `engine:sglang` `model:deepseek-v4-1-flash` `attention:csa2` `attention:swa` `moe:routed` `main-kernel:sparse-mla` `method:ab-testing`

The promoted [December 6 campaign](../tasks/kf_kernel_optimization/assets/examples/dsv41-decode-kf-campaign/README.md)
is the main worked example. A later December 10 source packup records
three sequential arms on one MI355X node with the
`lmsysorg/sglang:v0.5.23-rocm10-mi35x` image, C320 AgentX, 2P1D and
D TP4/DPA4/EP4. The run used simulated
acceptance 3.51 and one scored observation per arm.

| Arm | TPOT p50 | Decode step in the 21–40 running-bin |
| --- | ---: | ---: |
| Locally staged AKLR with updated sparse MLA qualification | 8.39 ms | 29.08 ms |
| Forge direct overlay with the MX_QK accuracy correction | 8.54 ms | 29.73 ms |
| Older AKLR serving reference | 8.68 ms | 30.27 ms |

The updated arm combined AKLR core base `a50c68485`, a sparse MLA
one-launch variant and coverage for page-size 256. The older serving arm
used a different AKLR base and the direct overlay kept its own active
component set. Attribute the outcome to the measured package of changes.
The 9.94 ms native reference ran on another node and has a separate
comparison boundary.
The qualified sparse MLA measurements were used in a local serving
overlay. Publication of [the PR series](#aklr-proposals) and acceptance
of the workload in its native harness are separate events.

Source is the December 10 Infera packup, part 29, which records the
same-node serving table and sparse MLA update. This summary retains the
method and scores. The exact site launcher, measured registry directory
and deployment inputs require separate release review.

### AKLR proposals

The archived integration uses five independent proposal contracts for
mHC, MXFP8 GEMM, sparse MLA, EP4 routed MoE and the indexer. At the December 14 review,
#511, #512, #513 and the separate preshuffle-related #515 were merged.
#510 and #514 were open. Use the matching ABI and workload
schema, run native `aklr validate`, and verify `AKLR_TRACE` shows actual
hits and expected fallbacks in the target SGLang image. The historical
record measured the proposals as a locally integrated bundle. For example,
the older C320 arm registered GEMM but served zero GEMM points after a
preshuffle path changed eligibility.
[mHC #510](https://github.com/AMD-AGI/AKLR/pull/510) · [MXFP8 GEMM #511](https://github.com/AMD-AGI/AKLR/pull/511) · [Sparse MLA #512](https://github.com/AMD-AGI/AKLR/pull/512) · [EP4 MoE #513](https://github.com/AMD-AGI/AKLR/pull/513) · [Indexer #514](https://github.com/AMD-AGI/AKLR/pull/514) · [Preshuffle path #515](https://github.com/AMD-AGI/AKLR/pull/515)

## Check what you can run

Use [the source graph](../graph/README.md) to recover each source segment
and the discriminators for trace fidelity and real routing.

```sh
python3 agent_sys/inference_wiki/utils/route.py show choose-the-cheapest-profile
python3 agent_sys/inference_wiki/utils/route.py show dsv41-capture-window-coverage
python3 agent_sys/inference_wiki/utils/route.py show dsv41-preserve-real-routing-in-worksets
python3 agent_sys/inference_wiki/utils/route.py show dsv41-decode-kf-campaign
```

The [archived profiler's two-table replay](../tasks/calibprof_server_profile/assets/examples/dsv41-calibprof-c320-decode/README.md#reproduce-the-retained-tables-on-cpu)
is a runnable CPU check. The [GLM-5.2 in-process example](../tasks/decode_bench_tool_build/assets/examples/tool-inprocess-step-bench/README.md)
has CPU input tests and a compatible-image GPU example. The
[task inventory](../tasks/TOOLS.md) points to ASTK packages, named
validators and additional reports. For a GPU rerun use the package's
mounted-data, model, image and allocation requirements. Treat archived
commands referencing omitted inputs as historical procedures.
