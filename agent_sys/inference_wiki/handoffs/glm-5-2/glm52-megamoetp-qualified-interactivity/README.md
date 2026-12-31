# GLM-5.2 SGLang MegaMoE TP decode interactivity at C208

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:communication` `engine:sglang` `evidence:historical` `goal:max-tput` `goal:reduce-tpot` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:aiter-megamoetp` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/kf_kernel_optimization/README.md).

## Purpose

Measure decode interactivity with the MegaMoE TP variant.

## Run and environment

GLM-5.2 SGLang v0.5.22, MI355X PP8 prefill and TP8 decode, C208, 3600s same allocated node pair, matching repaired model and SIM acceptance benchmark convention. Baseline already contains two operator tuning changes; only MegaMoeTP is added. The AgentX timing used simulated acceptance 2.99.

Original run identities: `69a6n`, `69a6o`, `arm-C-1p1d-pp8-megatp-mt4 native gate`.

## Results

Same-node measured throughput 54,506→54,743 tok/s/GPU (+0.4%, flat), interactivity p90 78.4→84.4 (+7.7%), ITL p90 12.8→11.8ms (−7.8%). At busiest rank 16–22 D step improves 2–4ms; tiny batch 2–7 slows 1ms. TTFT p90 14.74→15.81s (+7%). Native gate 196/200 and AL 3.61.

Comparison: 69a6n kopt-nocap and 69a6o MegaMoeTP mt4/npp2/q2 on same allocation and same pair, complete one-hour windows. Earlier different-node score was misleading, corrected by this pair. Exact separate score outputs retained.

Validation: Tuned TP8 native GSM8K 196/200, long-context 32/32 and 31/32, actual AL 3.61. True-weight numerical validation selected BF16 transport rather than FP8; raw native gate and score files are preserved. Existing DC52/DC54 experiences established component/in-graph improvement separately.

## Reproduction

Match 69a6n with 69a6o on the same allocation. Keep both preceding operator changes and BF16 transport fixed. Compare p90 ITL, TTFT and step time by busiest-rank bucket.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `== run=${WIKI_PATH_001} window 2026-11-11 08:22:36 .. 2026-11-11 09:22:36` | [003-score-kopt-pp8-nocap-score7.txt](content/items/artifacts/003-score-kopt-pp8-nocap-score7.txt) (line 1) |
| `WIKI_PATH_002` | `== run=${WIKI_PATH_002} window 2026-11-11 10:04:43 .. 2026-11-11 11:04:43` | [004-score-megatp-mt4q2-pp8-score3.txt](content/items/artifacts/004-score-megatp-mt4q2-pp8-score3.txt) (line 1) |

## Limitations

Batch sizes two to seven slowed. The interactivity benefit at larger loads coincided with higher TTFT and flat throughput.

Raw original graph trace and request-event stream not tracked in this tree; complete pair of measured aggregate score outputs, original configurations, native gate and derived graph table retained.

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
