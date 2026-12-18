# Run one reproducible serving experiment

**Tags** `scope:di` `scope:aggregated` `kind:task` `agent_sys_type:task` `main_propose:e2e` `stage:p` `stage:d` `stage:kv` `stage:router` `method:experiment` `method:ab` `workload:agentic`

## Purpose

Perform a specified experiment on an approved inference serving stack.
Use the same Task for a new baseline, a serving configuration change,
a patch or overlay, or an operating-point comparison. Produce the actual
run, reproducible launch and scoped measurement record for subsequent
diagnostic Tasks.

## Inputs and prerequisites

Provide an absolute `experiment_request` file and the Infera source
checkout. Describe the user-defined objective, authorized model and
weight revision, engine source/build and image, hardware and allocation,
PD/aggregated worker layout, effective launch and router commands, and
benchmark/workload revision. Include the specific change requested by the
caller, its exact parameter or patch, and the selected control or baseline
identity. State the offered load and measurement interval, metric unit and
direction, agreed errors, quality and goodput gates, storage, budget and
authorization for the launch. Record configuration dependencies and
expected actual dispatch. The experiment request can reference approved
site-specific inputs and the mission.

Use [tooling preflight](../tooling-preflight/README.md) and the public
Infera recipe or matching Handoff before selecting the deployment
commands. Follow the [standalone parameterized Task instructions](assets/execute_experiment.task/readme.md)
for execution. Actual model, runtime, harness, commands and credentials
are the experiment operator's inputs.

## Procedure

From the Infera checkout root:

```bash
wiki="$PWD/agent_sys/inference_wiki"
astk="$PWD/agent_sys/tools/skill/lib/astk.py"
package=$(python3 "$wiki/utils/export_package.py" serving-experiment "${WIKI_WORKSPACE:?set task artifact workspace}/serving-experiment")
python3 "$astk" inspect "$package" --var experiment_request="$EXPERIMENT_REQUEST" --var infera_checkout="$PWD"
python3 "$astk" show "$package" --var experiment_request="$EXPERIMENT_REQUEST" --var infera_checkout="$PWD"
```

Run the exported package through the
[Agent System task runner](../../../tools/skill/agent-sys-task-runner/SKILL.md).
Static inspection does not dispatch the experiment. The leaf performs the
following under the specified budget and request.

1. Inspect source/configuration and identify the effective deployment
   recipe. Keep the original and candidate config reproducible.
2. Establish matching role/rank, transport and benchmark controls.
   Capture actual process arguments, source revision/patch, active
   backend, container digest, device allocation and successfully engaged
   candidate change.
3. Start the requested stack in the approved allocation. Use
   [serving smoke](../serving-smoke/README.md) and the mission's acceptance
   policy. Record startup, warmup and cache state. Stop a failing arm or
   report the scope of any explicitly authorized timing-only test.
4. Run the specified measurement window with profiler off for a serving
   score. For an operating-point comparison use appropriate control
   arms rather than treating unequal load as a matched configuration
   change. Retain client request exports, queue/log/profile and device
   evidence where applicable. Use actual active devices in the
   denominator and retain the observed errors and goodput.
5. Publish the actual experiment result, including unsuccessful or
   incomparable arms, with conditions, exact commands, observed values
   and evidence references. The caller decides which causes are relevant
   and which experiment follows using the Graph.

## Outputs and validation

The native handoff is `serving_experiment_record`. Its structured text
contract is described in [record-format.md](assets/record-format.md).
The validator checks the required fields, numeric score and measurement
window, control context, smoke status, failure evidence and provenance
references. Measured performance claims require independent evidence
review, and milestone and final serving qualification follow the agreed
[validation policy](../../workflows/reference/validation.md).

A documented unsuccessful experiment can satisfy the recording contract
and be relevant to a negative or inconclusive experience. If a required
allocation or input prevents execution, record the blocker with the user
or calling Workflow and leave the experiment unsealed.

## Examples and handoffs

- [GLM-5.2 same-node and cross-node comparison](../../handoffs/glm-5-2/shape-same-vs-cross-node/README.md).
  Effective topology and comparison boundaries.
- [GLM-5.2 DPA vs DCP](../../handoffs/glm-5-2/decode-dpa-vs-dcp/README.md) and
  [P:D sizing](../../handoffs/glm-5-2/shape-pd-ratio-instances/README.md).
  Configuration and operating-point effects.
- [GLM-5.2 GEM KV installation and result](../../handoffs/glm-5-2/glm52-p8d8-gem-kv/README.md).
  Explicit fabric, allocator and actual path checks.
- [Muse public sweep](../../handoffs/muse-spark-open/pdx-muse-tp4-c58-public-sweep/README.md)
  and [Muse prefill pipeline](../../handoffs/muse-spark-open/pdx-muse-tp4-prefill-pipeline/README.md).
  Aggregate workload contracts, operating-point comparisons and trial limits.
- [DeepSeek C320 baseline](../../handoffs/deepseek-v4-1-flash/dsv41-c320-baseline/README.md)
  and [kernel reintegration](../../handoffs/deepseek-v4-1-flash/dsv41-c320-reintegration/README.md).
  A fixed SGLang PD run and a separate overlay experiment.
- [Best stack real-acceptance failure](../../handoffs/glm-5-2/best-stack-garble/README.md).
  Negative qualification evidence with a separate measured timing result.

The retained Handoffs give historical procedures, context and measurements.
A new experiment uses the current task contract; historical evidence
retains its original schema and qualification limits.

- [Muse TP8 capacity and topology](../../handoffs/muse-spark-open/pdx-muse-tp8-kv-topology/README.md),
  [runtime baseline recovery](../../handoffs/muse-spark-open/pdx-muse-tp8-sdma-baseline/README.md) and
  [kernel composition](../../handoffs/muse-spark-open/pdx-muse-tp8-kernel-composition/README.md).
  Preserved source comparisons include operating-point changes, SDMA
  baseline recovery and separate VERIFY/EXTEND bundle scopes.

Additional historical reference Handoffs demonstrate related executed
operations and recorded comparisons. Their original Task identity and
measurement limits remain in the source evidence.

- [Prefill affinity and router metadata eviction](../../handoffs/deepseek-v4-1-flash/pdx-router-prefill-affinity/README.md)
- [Caching-allocator reserve growth and the all-rank empty_cache patch](../../handoffs/glm-5-2/allocator-empty-cache/README.md)
- [Best stack llr37 (48,204 mean of 3 at C104) and its composition](../../handoffs/glm-5-2/case-best-stack-llr37/README.md)
- [Phase 3 (10-19..10-22): transfer instrumentation, index_share MAF fix, cross-node g3x1 25.5k](../../handoffs/glm-5-2/case-crossnode-g3x1/README.md)
- [Phase 4 (10-21..10-23): DCP4 decode leg, transfer fixes, PP4 prefill, verdict DPA4](../../handoffs/glm-5-2/case-dcp-decode-leg/README.md)
- [Phase 5 (10-23..10-28): reproduce the 4+4 kit, stack one variable at a time to 48.2k](../../handoffs/glm-5-2/case-llrepro-48k/README.md)
- [Phase 1 (09-18..09-23): v0.5.19 starting point, garble root cause, first sweeps](../../handoffs/glm-5-2/case-v0519-start/README.md)
- [Phase 2 (10-09..10-19): v0.5.21 same-node capacity push to 23.8k](../../handoffs/glm-5-2/case-v0521-samenode/README.md)
- [Concurrency sweep; re-sweep after every stack change](../../handoffs/glm-5-2/concurrency-sweep/README.md)
- [Whole-context re-send each turn; decode radix / prefix reuse](../../handoffs/glm-5-2/context-resend-decode-radix/README.md)
- [Porting DCP to a new DSA/MLA model under PD (checklist)](../../handoffs/glm-5-2/dcp-on-pd-enablement/README.md)
- [DCP decode step levers (custom AR, kv_b BF16 q-rep, split indexer, a2a)](../../handoffs/glm-5-2/dcp-step-levers/README.md)
- [Decode admission / allocation policy (runshare cap, prefill_complete) — rejected](../../handoffs/glm-5-2/decode-admission-policy/README.md)
- [Decode --mem-fraction-static](../../handoffs/glm-5-2/decode-mem-fraction/README.md)
- [Deployment shape and topology](../../handoffs/glm-5-2/deployment-shape/README.md)
- [Prefill HiCache (host KV tier)](../../handoffs/glm-5-2/hicache/README.md)
- [Eviction headroom (E1) and the write-back fence](../../handoffs/glm-5-2/hicache-evict-headroom/README.md)
- [index_share_for_mtp_iteration (reuse DSA top-k across draft steps)](../../handoffs/glm-5-2/index-share-for-mtp/README.md)
- [Case: index_share decode memory access fault](../../handoffs/glm-5-2/index-share-maf/README.md)
- [GPU memory budget and KV capacity](../../handoffs/glm-5-2/memory/README.md)
- [MTP depth K3 (EAGLE 3/1/4) vs K5 (5/1/6)](../../handoffs/glm-5-2/mtp-depth/README.md)
- [OffloaderV2: stream MoE expert weights from host to buy prefill KV](../../handoffs/glm-5-2/offloaderv2/README.md)
- [SGLANG_PP_COMM_OVERLAP=1 (PP tensor comm on a dedicated stream)](../../handoffs/glm-5-2/pp-comm-overlap/README.md)
- [Prefill leg](../../handoffs/glm-5-2/prefill/README.md)
- [Late decode allocation: --disaggregation-decode-allocation-policy prefill_complete (rejected)](../../handoffs/glm-5-2/prefill-complete-policy/README.md)
- [Prefill device KV / prefix-cache capacity as the lever](../../handoffs/glm-5-2/prefill-kv-capacity/README.md)
- [PD + MTP: the prefill must carry the decode's EAGLE flags (draft KV seed)](../../handoffs/glm-5-2/prefill-mtp-seed/README.md)
- [PP4 x TP1 prefill instead of TP4/DP4-attention prefill](../../handoffs/glm-5-2/prefill-pp4-tp1/README.md)
- [Shortest-prefill-first schedule policy](../../handoffs/glm-5-2/prefill-spf/README.md)
- [Router and request placement](../../handoffs/glm-5-2/router/README.md)
- [Best shape: 4+4 PP4xTP1 prefill + TP4/DPA4 EAGLE decode, cross-node](../../handoffs/glm-5-2/shape-4plus4-pp4-dpa4/README.md)
- [Speculative decoding (EAGLE / NextN MTP)](../../handoffs/glm-5-2/spec-decoding/README.md)
- [Engine version migration: relax, then step back](../../handoffs/glm-5-2/version-migration/README.md)
- [Fresh vs warm stack protocol (A1 fresh, flush, A2 scored)](../../handoffs/glm-5-2/warm-stack-protocol/README.md)
- [Muse Spark AgentX, aggregated SGLang campaign on MI355X](../../handoffs/muse-spark-open/case-muse-agentx-colocated/README.md)
- [Static per-layer EP4 expert placement from expert-hit histograms (Muse Spark, TP4/EP4 C40): EP wait 1.39 -> 0.72 ms/step in-server, e2e 51,003.4 vs 50,485.2 (+1.0 %, one run)](../../handoffs/muse-spark-open/muse-ep4-expert-placement/README.md)
- [FOOWW: free out-of-window SWA slots so hybrid-SWA prefix hits survive (+5.4 / +5.8 / +6.3 % same-node, Muse TP4 C40)](../../handoffs/muse-spark-open/muse-fooww-prefix-reuse/README.md)
- [Muse TP4 mid-run abort `HSA_STATUS_ERROR_OUT_OF_RESOURCES` (4/6 runs on one node): scratch allocation at ~0.2 GB free; `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0` runs clean](../../handoffs/muse-spark-open/muse-tp4-scratch-crash/README.md)

## Similar tasks

[Serving optimization Workflow](../../workflows/serving-optimization/README.md)
composes many such experiments and diagnostic decisions.

## Related tasks

[Queue residence](../queue-residence/README.md),
[trace analysis](../trace-analysis/README.md),
[RDMA/GEM](../rdma-mooncake/README.md),
[GEMM retune](../gemm_retune/README.md),
[KernelForge](../kf_kernel_optimization/README.md),
[serving smoke](../serving-smoke/README.md) and
[experiment review](../agentx_experiment_review/README.md).

## References

[Experiment evidence rules](../../workflows/reference/evidence.md) ·
[Handoff and Task design](../../DESIGN.md) ·
[Serving workflow intake and experiment loop](../../workflows/serving-optimization/procedure.md).
