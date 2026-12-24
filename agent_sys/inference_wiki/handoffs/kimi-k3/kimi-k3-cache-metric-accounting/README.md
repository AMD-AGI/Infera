# Worker-only cache hit metric discrepancy

**Tags** `agent_sys_type:handoff` `attention:kda` `attention:mla` `engine:sglang` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:aggregated` `main_propose:analysis` `method:metric` `model:kimi-k3` `moe:routed` `scope:aggregated` `stage:kv` `stage:router` `workload:agentic`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/trace-analysis/README.md).

## Purpose

Worker-only cache hit metric discrepancy.

## Run and environment

Kimi-K3 AgentX r1/r2 on SGLang through Infera router. Native acceptance C44. Scraped worker and router endpoints initially shared the prompt metric; worker-only scrape and API cached-token fields were used as cross-check.

## Results

Engine-only GPU hit r1 .262, r2 .297 versus reported aggregate .131 and .149. Router reexports prompt_tokens_total, not cached_tokens_total; summing both doubles denominator. API r2 cached token fraction .2973 over 436 records agrees with worker counter .297.

[Structured evidence](content/items/result/summary.json).

## Reproduction

Read worker and router counter names and labels before summing. Compare counter deltas in the same window with API cached_tokens per request. Pass worker endpoints alone to the InferenceX metrics scraper; retain separate router metrics only as diagnostic context.

## Limitations

Measurement repair, not performance improvement. The r3 host-tier denominator mismatch was observed separately and not fully diagnosed.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Source artifact 1](content/items/result/source/metric-accounting-evidence.txt)
- [Source artifact 2](content/items/code/cache_report_check.py.txt)
