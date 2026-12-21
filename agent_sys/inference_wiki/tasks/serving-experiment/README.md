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
   Treat a new job's first run or the first run after a preemption as a
   warmup when source or baseline evidence shows first-round bias. Use a
   confirmed same-node reference before and after small-effect candidates;
   preserve order, cache state, warmup duration and actual phase windows.
   For a combined change, prepare the intermediate arms so the effect of
   each change can be distinguished. Verify the resolved image, loaded
   overlay digest, final arguments and actual dispatch counters before
   starting a scored arm. For focused P/D diagnosis, use the matching
   real-engine stage-only fixed load and confirm relevant graph, MTP and
   workload shapes before connecting the result to DI serving.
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

### Original expert experiment examples

- [DeepSeek-V4.1 Flash decode workspace e06b](../../handoffs/deepseek-v4-1-flash/llying-dsv41-decode-workspace-e06b/README.md)
- [DeepSeek-V4.1 Flash engram cross leg capacity](../../handoffs/deepseek-v4-1-flash/llying-dsv41-engram-cross-leg-capacity/README.md)
- [DeepSeek-V4.1 Flash engram vmm stall repro](../../handoffs/deepseek-v4-1-flash/llying-dsv41-engram-vmm-stall-repro/README.md)
- [DeepSeek-V4.1 Flash k39 f05 serving](../../handoffs/deepseek-v4-1-flash/llying-dsv41-k39-f05-serving/README.md)
- [DeepSeek-V4.1 Flash warmed MoE A/B/A comparison replay](../../handoffs/deepseek-v4-1-flash/llying-dsv41-moe-aba-comparison-replay/README.md)
- [DeepSeek-V4.1 Flash mtp k4 k5 controlled](../../handoffs/deepseek-v4-1-flash/llying-dsv41-mtp-k4-k5-controlled/README.md)
- [DeepSeek-V4.1 Flash prefill a4w4 r1 r4](../../handoffs/deepseek-v4-1-flash/llying-dsv41-prefill-a4w4-r1-r4/README.md)
- [DeepSeek-V4.1 Flash profiling intercept disabled e01](../../handoffs/deepseek-v4-1-flash/llying-dsv41-profiling-intercept-disabled-e01/README.md)
- [DeepSeek-V4.1 Flash router backlog r9b](../../handoffs/deepseek-v4-1-flash/llying-dsv41-router-backlog-r9b/README.md)
- [DeepSeek-V4.1 Flash spf lookahead b020](../../handoffs/deepseek-v4-1-flash/llying-dsv41-spf-lookahead-b020/README.md)
- [DeepSeek-V4.1 Flash uva vmm r14](../../handoffs/deepseek-v4-1-flash/llying-dsv41-uva-vmm-r14/README.md)
- [GLM-5.2 SGLang-main compact KV c136](../../handoffs/glm-5-2/llying-glm-sglmain-compact-kv-c136/README.md)
- [GLM-5.2 SGLang-main FP4 prefill row stride](../../handoffs/glm-5-2/llying-glm-sglmain-fp4-prefill-row-stride/README.md)
- [GLM-5.2 SGLang-main host pool cgroup correctness](../../handoffs/glm-5-2/llying-glm-sglmain-host-pool-cgroup-correctness/README.md)
- [GLM-5.2 SGLang-main target dense online fp8](../../handoffs/glm-5-2/llying-glm-sglmain-target-dense-online-fp8/README.md)
- [GLM-5.2 vLLM activation cap 2048](../../handoffs/glm-5-2/llying-glm-vllm-activation-cap-2048/README.md)
- [GLM-5.2 vLLM agrs full capture](../../handoffs/glm-5-2/llying-glm-vllm-agrs-full-capture/README.md)
- [GLM-5.2 vLLM c1 qualified deployment](../../handoffs/glm-5-2/llying-glm-vllm-c1-qualified-deployment/README.md)
- [GLM-5.2 vLLM composed threshold topk deployment](../../handoffs/glm-5-2/llying-glm-vllm-composed-threshold-topk-deployment/README.md)
- [GLM-5.2 vLLM concurrency sweep a49](../../handoffs/glm-5-2/llying-glm-vllm-concurrency-sweep-a49/README.md)
- [GLM-5.2 vLLM cpu cache lru coalesce](../../handoffs/glm-5-2/llying-glm-vllm-cpu-cache-lru-coalesce/README.md)
- [GLM-5.2 vLLM decode prefix cache preemption](../../handoffs/glm-5-2/llying-glm-vllm-decode-prefix-cache-preemption/README.md)
- [GLM-5.2 vLLM ep shared expert row localization](../../handoffs/glm-5-2/llying-glm-vllm-ep-shared-expert-row-localization/README.md)
- [GLM-5.2 vLLM exact size host pinning](../../handoffs/glm-5-2/llying-glm-vllm-exact-size-host-pinning/README.md)
- [GLM-5.2 vLLM fused shared expert non ep](../../handoffs/glm-5-2/llying-glm-vllm-fused-shared-expert-non-ep/README.md)
- [GLM-5.2 vLLM mxFP4 dispatch historical a7](../../handoffs/glm-5-2/llying-glm-vllm-mxfp4-dispatch-historical-a7/README.md)
- [GLM-5.2 vLLM nonexpert dense fp8](../../handoffs/glm-5-2/llying-glm-vllm-nonexpert-dense-fp8/README.md)
- [GLM-5.2 vLLM prefill long token threshold](../../handoffs/glm-5-2/llying-glm-vllm-prefill-long-token-threshold/README.md)
- [GLM-5.2 vLLM prefill smaller microbatch](../../handoffs/glm-5-2/llying-glm-vllm-prefill-smaller-microbatch/README.md)
- [GLM-5.2 vLLM router nofile limit](../../handoffs/glm-5-2/llying-glm-vllm-router-nofile-limit/README.md)
- [GLM-5.2 vLLM shared offload pp slot width](../../handoffs/glm-5-2/llying-glm-vllm-shared-offload-pp-slot-width/README.md)
- [GLM-5.2 vLLM sparse metadata syncskip](../../handoffs/glm-5-2/llying-glm-vllm-sparse-metadata-syncskip/README.md)
- [GLM-5.2 vLLM target indexer mxFP4](../../handoffs/glm-5-2/llying-glm-vllm-target-indexer-mxfp4/README.md)
- [GLM-5.2 decode hicache mtp host restore](../../handoffs/glm-5-2/llying-glm52-decode-hicache-mtp-host-restore/README.md)
- [GLM-5.2 decode radix mtp compatibility](../../handoffs/glm-5-2/llying-glm52-decode-radix-mtp-compatibility/README.md)
- [GLM-5.2 dp graph bound consistency](../../handoffs/glm-5-2/llying-glm52-dp-graph-bound-consistency/README.md)
- [GLM-5.2 dsa backend triton pd](../../handoffs/glm-5-2/llying-glm52-dsa-backend-triton-pd/README.md)
- [GLM-5.2 mooncake same node rdma loopback](../../handoffs/glm-5-2/llying-glm52-mooncake-same-node-rdma-loopback/README.md)
- [GLM-5.2 p8d4 headroom and unpin](../../handoffs/glm-5-2/llying-glm52-p8d4-headroom-and-unpin/README.md)
- [GLM-5.2 pp8 c208 reference](../../handoffs/glm-5-2/llying-glm52-pp8-c208-reference/README.md)
- [GLM-5.2 prefill seeds draft kv](../../handoffs/glm-5-2/llying-glm52-prefill-seeds-draft-kv/README.md)
- [GLM-5.2 ptpc draft moe backport](../../handoffs/glm-5-2/llying-glm52-ptpc-draft-moe-backport/README.md)
- [GLM-5.2 runtime scratch reclaim recovery](../../handoffs/glm-5-2/llying-glm52-runtime-scratch-reclaim-recovery/README.md)
- [GLM-5.2 topk v2 stock path](../../handoffs/glm-5-2/llying-glm52-topk-v2-stock-path/README.md)

- [GLM-5.2 tp8 decode KV headroom](../../handoffs/glm-5-2/llying-glm52-tp8-decode-kv-headroom/README.md).

- [GLM-5.2 historical dense fp8 capacity](../../handoffs/glm-5-2/llying-glm52-historical-dense-fp8-capacity/README.md).

- [GLM-5.2 dcp4 runtime stability bundle](../../handoffs/glm-5-2/llying-glm52-dcp4-runtime-stability-bundle/README.md).

- [GLM-5.2 vLLM serial mooncake admission](../../handoffs/glm-5-2/llying-glm-vllm-serial-mooncake-admission/README.md).

- [GLM-5.2 vLLM prefill host tier capacity](../../handoffs/glm-5-2/llying-glm-vllm-prefill-host-tier-capacity/README.md).

- [GLM-5.2 vLLM engine dp rank selection](../../handoffs/glm-5-2/llying-glm-vllm-engine-dp-rank-selection/README.md).

- [GLM-5.2 vLLM decode KV budget 097](../../handoffs/glm-5-2/llying-glm-vllm-decode-kv-budget-097/README.md).

- [GLM-5.2 vLLM decode KV weighted engine lb](../../handoffs/glm-5-2/llying-glm-vllm-decode-kv-weighted-engine-lb/README.md).

- [DeepSeek-V4.1 Flash prefill graph KV headroom](../../handoffs/deepseek-v4-1-flash/llying-dsv41-prefill-graph-kv-headroom/README.md).

- [DeepSeek-V4.1 Flash host KV pool expansion](../../handoffs/deepseek-v4-1-flash/llying-dsv41-host-kv-pool-expansion/README.md).

- [DeepSeek-V4.1 Flash prefill shared expert aux](../../handoffs/deepseek-v4-1-flash/llying-dsv41-prefill-shared-expert-aux/README.md).

- [DeepSeek-V4.1 Flash host process thp suppression](../../handoffs/deepseek-v4-1-flash/llying-dsv41-host-process-thp-suppression/README.md).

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
