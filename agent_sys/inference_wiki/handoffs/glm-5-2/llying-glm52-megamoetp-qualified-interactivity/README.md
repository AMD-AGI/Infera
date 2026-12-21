# GLM-5.2 megamoetp qualified interactivity

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:communication` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main-kernel:aiter-megamoetp` `main_propose:inprocess` `metric:interactivity` `metric:itl` `model:glm-5-2` `moe:routed` `precision:mxfp4` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/kf_kernel_optimization/README.md).

## Purpose

Retain the completed original experiment and corresponding control for the stated observation.

## Run and environment

GLM-5.2 SGLang v0.5.22, MI355X PP8 prefill and TP8 decode, C208, 3600s same allocated node pair, matching repaired model and SIM acceptance benchmark convention. Baseline already contains two operator tuning changes; only MegaMoeTP is added.

Original run identities: `69a6n`, `69a6o`, `arm-C-1p1d-pp8-megatp-mt4 native gate`.

## Results

Same-node measured throughput54,506→54,743 tok/s/GPU (+0.4%, flat), interactivity p90 78.4→84.4 (+7.7%), ITL p90 12.8→11.8ms (−7.8%). At busiest rank16–22 D step improves 2–4ms; tiny batch2–7 slows 1ms. TTFT p90 14.74→15.81s (+7%). Native gate196/200 and AL3.61.

Comparison: 69a6n kopt-nocap and 69a6o MegaMoeTP mt4/npp2/q2 on same allocation and same pair, complete one-hour windows. Earlier different-node score was misleading, corrected by this pair. Exact separate score outputs retained.

Validation: Tuned TP8 native GSM8K196/200, long-context32/32 and31/32, actual AL3.61. True-weight numerical validation selected BF16 transport rather than FP8; raw native gate and score files are preserved. Existing DC52/DC54 experiences established component/in-graph improvement separately.

## Reproduction

Use the producing Task with the pinned engine, model and workload indicated by this record. Inspect the retained launch/configuration, measurement assets and corresponding source manifest. Resolve each `WIKI_PATH_*` placeholder and anonymized endpoint for the authorized deployment. Repeat the stated comparison and its applicable correctness checks.

## Limitations

Original measured operation and its necessary controls within the stated validation boundary.

- Raw original graph trace and request-event stream not tracked in this tree; complete pair of measured aggregate score outputs, original configurations, native gate and derived graph table retained.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-arm-C-1p1d-pp8-kopt-nocap.env](content/items/artifacts/001-arm-C-1p1d-pp8-kopt-nocap.env)
- [002-arm-C-1p1d-pp8-megatp-mt4.env](content/items/artifacts/002-arm-C-1p1d-pp8-megatp-mt4.env)
- [003-score-kopt-pp8-nocap-score7.txt](content/items/artifacts/003-score-kopt-pp8-nocap-score7.txt)
- [004-score-megatp-mt4q2-pp8-score3.txt](content/items/artifacts/004-score-megatp-mt4q2-pp8-score3.txt)
- [005-arm-C-1p1d-pp8-megatp-mt4-1110T2032.probe.jsonl.gz](content/items/artifacts/005-arm-C-1p1d-pp8-megatp-mt4-1110T2032.probe.jsonl.gz)
- [006-arm-C-1p1d-pp8-megatp-mt4-1110T2032.longctx-1-16000.jsonl.gz](content/items/artifacts/006-arm-C-1p1d-pp8-megatp-mt4-1110T2032.longctx-1-16000.jsonl.gz)
- [007-megatp_mt4q2_synth_tp8_ms.txt](content/items/artifacts/007-megatp_mt4q2_synth_tp8_ms.txt)
