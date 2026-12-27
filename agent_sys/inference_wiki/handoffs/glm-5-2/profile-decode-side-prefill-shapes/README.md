# Decode-side "prefill" shapes: operator shapes and hot-op ranking of TARGET_VERIFY / DRAFT_EXTEND_V2 on the PD decode leg (GLM-5.2)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:sglang` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `method:profiling` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Published evidence projection](../../../tasks/kernel_profiling/assets/examples/profile-decode-side-prefill-shapes/README.md)

**Producing task** [kernel_profiling](../../../tasks/kernel_profiling/README.md)

## Purpose

A worked kernel profile of the **extend-shaped forwards that an MTP/EAGLE decode leg runs** — target verify (`TARGET_VERIFY`, draft_tokens per request) and the draft model's extend (`DRAFT_EXTEND_V2`) — captured in the deployment's exact parallel layout, with **every hot kernel tied to its operator and tensor shapes**. On GLM-5.2 the live decode leg resolved `speculative_attention_mode=prefill`, so these forwards go through the **prefill** attention backend: kernels tuned for 1-token decode never see them. "Decode-side prefill" is our name for that.

Five pieces, all reusable for a new model:

1. **Shape recorder** (`items/code/shape_capture.py`): one armed iteration of nn.Module hooks, attention-backend wrappers, a Triton `JITFunction.run` launch recorder and named-helper wrappers, tagged with runner + ForwardBatch mode. 2. **Hot-ops table**: graph-ON time ranking (deployment mode) joined with an eager twin's launching op + Input Dims and the recorder's Triton args on (phase, kernel name) (`kernel_shapes.py`, `join_hot_shapes.py`). 3. **Replay-gate patch**: the bench's "graph ON" ran eager after an sglang upgrade until the renamed gate was set; proven by the engine's own `graph_execution_counts`. 4. **Phase-2 handoff**: the profile was turned into a flashinfer-bench workset (13 definitions / 80 workloads) over a batch distribution, with a per-operator share table (see handoff:workset-glm52-decode). 5. **Findings**: structure facts (indexer on 21/78 layers, MoE sees G = 4T rows, draft MoE bf16 vs target MXFP4, only the indexer depends on context) and the ranking that fed the KF campaigns.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../../tasks/kernel_profiling/assets/examples/profile-decode-side-prefill-shapes/items/env/environment.md)

## Results

- **smoke1** — exit 0; one iteration captured: draft DECODE x4 (bs4/4 tok) -> TARGET_VERIFY (bs4/24 tok) -> DRAFT_EXTEND_V2 (bs4/24 tok).
- **p1_bs16_isl110k_off** — graph-OFF trace with Input Dims (profiler steps 8-9) + module shapes (step 12).
- **p1g2_bs16_isl110k_on** — TARGET_VERIFY 33,080 us/iter; DRAFT_EXTEND_V2 1,518 us/iter (reference: deployment ITL p50 13.3 ms).
- **p2_bs16_isl240k_off** — indexer logits f32[24,240064], block table i32[24,3751]; all other shapes identical to p1 (reference: p1: f32[24,110080], i32[24,1720]).

- [Selected measured evidence and source scope](../../../tasks/kernel_profiling/assets/examples/profile-decode-side-prefill-shapes/items/result/summary.json)

## Reproduction

- [Retained procedure](../../../tasks/kernel_profiling/assets/examples/profile-decode-side-prefill-shapes/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../../tasks/kernel_profiling/assets/examples/profile-decode-side-prefill-shapes/README.md)
