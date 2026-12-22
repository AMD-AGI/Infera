# Run one reproducible serving experiment

**Tags** `scope:di` `scope:aggregated` `goal:max-tput` `goal:reduce-tpot` `kind:task` `agent_sys_type:task` `main_propose:e2e` `stage:p` `stage:d` `stage:kv` `stage:router` `method:experiment` `method:ab` `workload:agentic`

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

The [GLM-5.2 C104 writeback quota experiment](../../handoffs/glm-5-2/hicache-backup-quota-c104/README.md)
contains an [actual native experiment record](assets/examples/hicache-backup-quota-c104/README.md).
It preserves its matched controls, simulated timing scope and independent
native correctness gate. Use this record to see the format of a measured
intermediate result; establish fresh conditions and complete provenance
for a new live run. The remaining Handoffs are operational references.

- [DeepSeek-V4.1-Flash SGLang PD AgentX C320 baseline](../../handoffs/deepseek-v4-1-flash/dsv41-c320-baseline/README.md)
- [DeepSeek-V4.1 prefill affinity with conversation-local routing](../../handoffs/deepseek-v4-1-flash/pdx-router-prefill-affinity/README.md)
- [Caching-allocator reserve growth and the all-rank empty_cache patch](../../handoffs/glm-5-2/allocator-empty-cache/README.md)
- [Porting DCP to a new DSA/MLA model under PD (checklist)](../../handoffs/glm-5-2/dcp-on-pd-enablement/README.md)
- [DCP decode step levers (custom AR, kv_b BF16 q-rep, split indexer, a2a)](../../handoffs/glm-5-2/dcp-step-levers/README.md)
- [GLM-5.2 P8D8 GEM-backed KV and RDMA accounting](../../handoffs/glm-5-2/glm52-p8d8-gem-kv/README.md)
- [Prefill HiCache (host KV tier)](../../handoffs/glm-5-2/hicache/README.md)
- [Verified idle-rank index-share metadata repair](../../handoffs/glm-5-2/index-share-maf/README.md)
- [PD + MTP: the prefill must carry the decode's EAGLE flags (draft KV seed)](../../handoffs/glm-5-2/prefill-mtp-seed/README.md)
- [PP4 x TP1 prefill instead of TP4/DP4-attention prefill](../../handoffs/glm-5-2/prefill-pp4-tp1/README.md)
- [Router and request placement](../../handoffs/glm-5-2/router/README.md)
- [Engine version migration: relax, then step back](../../handoffs/glm-5-2/version-migration/README.md)
- [Fresh vs warm stack protocol (A1 fresh, flush, A2 scored)](../../handoffs/glm-5-2/warm-stack-protocol/README.md)
- [Muse static EP4 expert permutation reduces measured peer wait](../../handoffs/muse-spark-open/muse-ep4-expert-placement/README.md)
- [Muse TP4 scratch allocation runtime stability fix](../../handoffs/muse-spark-open/muse-tp4-scratch-crash/README.md)
- [Muse accepted public C58 recipe bundle](../../handoffs/muse-spark-open/pdx-muse-tp4-c58-public-sweep/README.md)
- [Muse TP8 SDMA setting removes observed VERIFY slow mode](../../handoffs/muse-spark-open/pdx-muse-tp8-sdma-baseline/README.md)
- [DeepSeek-V4.1 SGLang in-place uniform E4M3 decode KV](../../handoffs/deepseek-v4-1-flash/dsv41-sglang-uniform-e4m3-kv/README.md)
- [DeepSeek-V4.1 vLLM decode GEMM2 and FP8 combine overlap](../../handoffs/deepseek-v4-1-flash/dsv41-vllm-decode-combine-overlap/README.md)
- [DeepSeek-V4.1 vLLM prefill split AG/RS expert overlap](../../handoffs/deepseek-v4-1-flash/dsv41-vllm-prefill-split-moe-overlap/README.md)
- [DeepSeek-V4.1 vLLM shortest-prefill Ordering and connector lookahead](../../handoffs/deepseek-v4-1-flash/dsv41-vllm-spf-ordering-connector-lookahead/README.md)
- [DeepSeek-V4.1 vLLM MXFP4 dispatch: #72388 on #71277, a4w4 on target and DSpark draft MoE, #72389 not applied](../../handoffs/deepseek-v4-1-flash/dsv41-vllm-mxfp4-target-dispatch/README.md)
- [DeepSeek-V4.1 vLLM native FP8 combine collective qualification](../../handoffs/deepseek-v4-1-flash/dsv41-vllm-fp8-combine-collective/README.md)
- [DeepSeek-V4.1 vLLM 1P1D u16 repeated deployment recipe](../../handoffs/deepseek-v4-1-flash/dsv41-vllm-u16-recipe/README.md)
- [DeepSeek-V4.1 SGLang P16D8 measured deployment point](../../handoffs/deepseek-v4-1-flash/dsv41-sglang-p16d8-official-deployment/README.md)
- [DeepSeek-V4.1 Infera router session-affinity bring-up](../../handoffs/deepseek-v4-1-flash/dsv41-infera-router-session-affinity-bringup/README.md)

- [OffloaderV2 measured prefill capacity with native output gates](../../handoffs/glm-5-2/offloaderv2-capacity-gates/README.md)
- [Decode radix reuse with EAGLE and native accuracy checks](../../handoffs/glm-5-2/decode-radix-mtp-gate/README.md)
- [Decode host-tier restoration with native MTP and DSA](../../handoffs/glm-5-2/decode-hicache-mtp-restore/README.md)
- [Historical PP host-eviction headroom comparison](../../handoffs/glm-5-2/prefill-evict-headroom-c104/README.md)
- [SGLang target-layer online FP8 capacity comparison](../../handoffs/glm-5-2/sglang-dense-fp8-capacity/README.md)
- [vLLM P4D4 C152 repeated deployment reproduction](../../handoffs/glm-5-2/vllm-p4d4-c152-reproduction/README.md)
- [Kimi-K3 native TP8/DCP8/DSpark deployment](../../handoffs/kimi-k3/kimi-k3-tp8-dcp8-bringup/README.md)
- [Kimi-K3 ReplaySSM and state-pool capacity bundle](../../handoffs/kimi-k3/kimi-k3-replayssm-capacity/README.md)
- [Kimi-K3 scratch policy completed constrained load window](../../handoffs/kimi-k3/kimi-k3-scratch-reclaim/README.md)
- [Verified fixed-length workload with controlled actual cache hits](../../handoffs/glm-5-2/fixlen-cache-workload-control/README.md)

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
