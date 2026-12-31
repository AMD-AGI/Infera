# KernelForge tools and reproduction coverage

Evidence and source references for the [KernelForge Task](../tasks/kf_kernel_optimization/README.md), [decode-bench Task](../tasks/decode_bench_tool_build/README.md), and [calibrated profiling Task](../tasks/calibprof_server_profile/README.md).

Use [the Forge procedure](kernel-forge.md) to select the operator, run
the maintained skill and qualify the returned candidate. Use this page
to choose the corresponding tool or handoff and check which part of the
original experiment can be repeated from public files. A saved benchmark,
a rerunnable CPU report and a GPU execution kit support different claims.

| Step | Coverage | Entry and boundary |
| --- | --- | --- |
| 1. Calibrated profiler and a stock live capture | Procedure and calibrated SDK kit | [One profiling task](../tasks/calibprof_server_profile/README.md) covers stock selected regions or Torch, the fork's steady live window and a separate capture-site attribution arm. Its stock smoke covers tool operation. The [C320 Handoff](../handoffs/deepseek-v4-1-flash/dsv41-calibprof-c320-decode/README.md) preserves the four-rank fork result. Supply the serving launch harness and original traces for a live replay. |
| 2. Fake-input, decode only | Source-derived implementation and usage | [Tool 1 on GLM-5.2](../tasks/decode_bench_tool_build/assets/examples/tool-fake-input-decode/README.md) includes launcher, client, round gate, fake-handoff fixes and measured curves. It runs the production D scheduler, graph and MTP path with fake bootstrap and unwritten prompt KV. Its reported capacity and step timing use that boundary. P forward, transport, semantic quality and a same-shape matched real-PD comparison remain outside the record. |
| 3. In-process benchmark implementation and use | GLM-5.2 implementations and DeepSeek selected evidence | The [GLM-5.2 whole-step example](../tasks/decode_bench_tool_build/assets/examples/tool-inprocess-step-bench/README.md) includes the maintained driver snapshot, rank layout, runners, graph probes and CPU tests. Its [per-op companion](../tasks/decode_bench_tool_build/assets/examples/tool-perop-microbench/README.md) includes core excerpts and a porting skeleton. The [DeepSeek port](../tasks/decode_bench_tool_build/assets/examples/dsv41-decode-bench-tool-nightly/README.md) retains its port notes, shape and timing artifacts, runner recipe and an archived command. That command references external common helpers, runner sources and image overlay omitted from the public extract. |
| 4. Complete real P and D forward reproduction with MTP | Partial | Tool 3 runs the real weights, model routing and complete configured speculative **decode iteration**, including draft, verify, accept/commit and graph replay. The DeepSeek grid used simulated acceptance, synthetic prefix KV before the final 2,048-token prefill and direct worker calls. Tool 2 performs real prefix forward at ISL 4,096 with balanced MoE routing and simulated acceptance. Its 32k prefill bootstrap hit the SWA pool limit. Full real prompt prefill and native MTP acceptance across both production PD legs remain outside the in-process validation scope. [Exact forward and validation boundaries](../tasks/decode_bench_tool_build/assets/examples/dsv41-decode-bench-tool-nightly/README.md#boundary) |
| 5. Extract and cross-check a workset | Method and original comparisons, partial independent replay | [DeepSeek case contracts](../tasks/operator_workset_extraction/assets/examples/dsv41-decode-worksets-kfcap/README.md) preserve five operator families, cases, anchors, counterexamples and the actual relationship to Tool 2, Tool 3 and the live profile. The [GLM-5.2 case](../tasks/operator_workset_extraction/assets/examples/workset-glm52-decode/README.md) preserves a separate 13-definition, 80-workload exercise and the reference correction. Sealed factories, some value-sensitive tensors and about 56 GB of DeepSeek indexer captures remain outside the extract. [Three-way corroboration](#deepseek-v41-validation-chain) |
| 6. SGLang and DeepSeek-V4.1 Flash Forge example | Worked results with the maintained entrypoint | [December 6 evidence archive](../tasks/kf_kernel_optimization/assets/examples/dsv41-decode-kf-campaign/README.md) has three Forge rounds, five op families and exact source-version and qualification boundaries. Use [the maintained Infera Forge skill](../../tools/skill/agent-sys-kernel-forge/SKILL.md) with a compatible workset. The archived campaign factories and old environment are external. The later measurements below continue the case. |
| 7. Forge result into real serving | Integration procedure and qualification boundary | Follow the [decode kernel optimization workflow](../workflows/decode-kernel-optimization/README.md) reintegration step after independent workset qualification. Confirm active dispatch, graph buckets, routing and model correctness, then perform a matched serving comparison under the mission's quality gates. |
| 8. AKLR integration | Native operator qualification and integration procedure | Use the [KernelForge Task](../tasks/kf_kernel_optimization/README.md) and [decode kernel optimization workflow](../workflows/decode-kernel-optimization/README.md) to qualify exact operator results in the native AKLR harness, capture active dispatch and test serving integration separately. |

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

## Serving reintegration and accuracy gates

Check numerical and routing behavior alongside kernel timing on the exact
engine overlay, graph shape and backend that will serve the workload.
Expert-route corruption can make an incorrect implementation appear
faster. Check the actual expert assignments and representative tensor
outputs, then validate graph replay and the end-to-end serving comparison.
The [decode kernel optimization workflow](../workflows/decode-kernel-optimization/README.md)
defines the in-process and serving qualification sequence. Keep completed
independent operator gains scoped to their verified workloads until the
serving qualification gate has passed.

## AKLR qualification

The [December 6 operator evidence](../tasks/kf_kernel_optimization/README.md)
provides independently qualified kernel workloads. The
[KernelForge procedure](kernel-forge.md) and the decode kernel optimization workflow describe
integrating a qualified kernel and confirming active registered dispatch.
Verify numerical and performance acceptance in the native harness and
record the exact package revision. A change to the registry base,
implementation set or supported page-size range requires its own
comparison. Publish only qualification results that establish an
effective improvement under the tested conditions.

### AKLR proposals

The archived integration uses five independent proposal contracts for
mHC, MXFP8 GEMM, sparse MLA, EP4 routed MoE and the indexer. At the December 14 review,
#511, #512, #513 and the separate preshuffle-related #515 were merged.
#510 and #514 were open. Use the matching ABI and workload
schema, run native `aklr validate`, and verify `AKLR_TRACE` shows actual
hits and expected fallbacks in the target SGLang image. Check that registration reaches the intended dispatch and that
preshuffling or an implementation change preserves eligibility.
[mHC #510](https://github.com/AMD-AGI/AKLR/pull/510) · [MXFP8 GEMM #511](https://github.com/AMD-AGI/AKLR/pull/511) · [Sparse MLA #512](https://github.com/AMD-AGI/AKLR/pull/512) · [EP4 MoE #513](https://github.com/AMD-AGI/AKLR/pull/513) · [Indexer #514](https://github.com/AMD-AGI/AKLR/pull/514) · [Preshuffle path #515](https://github.com/AMD-AGI/AKLR/pull/515)

## Check what you can run

Use [the source graph](../README.md#find-candidate-solutions) to recover each source segment
and the discriminators for trace fidelity and real routing.

```sh
python3 agent_sys/inference_wiki/utils/route.py diagnostics --tag stage:d
python3 agent_sys/inference_wiki/utils/route.py candidates --cause "$CAUSE" --tag stage:d
python3 agent_sys/inference_wiki/utils/route.py show "$RELATIONSHIP_ID"
```

The C320 profiler packup retains the two-table CPU
[regeneration script](../tasks/calibprof_server_profile/assets/examples/dsv41-calibprof-c320-decode/items/kit/family_remap/calib_families_regen.py)
and its input. Reconstruct the summarized family and top-kernel tables in
an approved workspace from the checkout root.

```sh
example="$PWD/agent_sys/inference_wiki/tasks/calibprof_server_profile/assets/examples/dsv41-calibprof-c320-decode"
out="${WIKI_WORKSPACE:?set an approved workspace outside agent_sys}/calibprof-c320-tables"
mkdir -p "$out"
python3 -B "$example/items/kit/family_remap/calib_families_regen.py" \
  "$example/items/result/table.json" \
  --families "$out/calib_families.md" --top-kernels "$out/calib_top_kernels.md"
cmp "$out/calib_families.md" "$example/items/result/calib_families.md"
cmp "$out/calib_top_kernels.md" "$example/items/result/calib_top_kernels.md"
```

The [GLM-5.2 in-process example](../tasks/decode_bench_tool_build/assets/examples/tool-inprocess-step-bench/README.md)
has CPU input tests and a compatible-image GPU example. The
[task inventory](../tasks/TOOLS.md) points to ASTK packages, named
validators and additional reports. For a GPU rerun use the package's
mounted-data, model, image and allocation requirements. Treat archived
commands referencing omitted inputs as historical procedures.
