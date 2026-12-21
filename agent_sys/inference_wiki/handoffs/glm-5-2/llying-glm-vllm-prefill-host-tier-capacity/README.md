# GLM-5.2 vLLM prefill host tier capacity

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:cache` `bottleneck:capacity` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Retain the completed original experiment and corresponding control for the stated observation.

## Run and environment

GLM-5.2 vLLM v0.34 P4D4 PP4 P CPU tier, C104 1800 s, Nov 17–18. Host tier values are decimal bytes. Exclude later m10 1.9 TB over historical per-role evaluation cap; the 1.25 TB case is the source’s within-budget setting.

Original run identities: `s4`, `s7b`.

## Results

Prefill host tier 1.00→1.25 TB (+25% configured capacity); measured five-minute freshly computed fraction 0.08–0.15→0.04–0.08. Full score 26,540.867→30,091.178 (+13.4%) and request rate 2.272→2.511 are sequential bundled operating points. Benefit directly observed is reduced recomputation under the larger tier; throughput causality is unisolated.

Comparison: s4 and s7b both valid full runs with original comparable workload; s7b additionally increased nofile limit after s7 aborted. Both actual tier amounts recorded in engine-config.env and measured compute share. No clean isolated or repeated full-score pair.

Validation: Source applied same v0.34 connector model gate and non-numerical tier size increase, target full runs complete with 4,146/3 and 4,593/5 completed/dropped. Same 1.25 TB tier later independently exercised in b1 real gate with CPU-tier writes, smoke6/6 GSM8K197/200 needle32/32 long31/32. Functional gate is broader deployment, no independent isolated 1.25TB vs1TB real-acceptance test.

## Reproduction

Use the producing Task with the pinned engine, model and workload indicated by this record. Inspect the retained launch/configuration, measurement assets and corresponding source manifest. Resolve each `WIKI_PATH_*` placeholder and anonymized endpoint for the authorized deployment. Repeat the stated comparison and its applicable correctness checks.

## Limitations

Original measured operation and its necessary controls within the stated validation boundary.

- No isolated historical host-tier-only quality or throughput pair; publish deployment bundle and measured cache/capacity scope. Both actual config and output artifacts survive.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [002-engine-config.env](content/items/artifacts/002-engine-config.env)
- [003-agentx_conc104.json](content/items/artifacts/003-agentx_conc104.json)
- [004-hit_timeline.txt](content/items/artifacts/004-hit_timeline.txt)
- [005-replay-command.txt](content/items/artifacts/005-replay-command.txt)
- [006-engine-config.env](content/items/artifacts/006-engine-config.env)
- [007-agentx_conc104.json](content/items/artifacts/007-agentx_conc104.json)
- [008-hit_timeline.txt](content/items/artifacts/008-hit_timeline.txt)
- [009-pd1_up.sh](content/items/artifacts/009-pd1_up.sh)
- [010-summary.txt](content/items/artifacts/010-summary.txt)
- [011-longctx.out](content/items/artifacts/011-longctx.out)
