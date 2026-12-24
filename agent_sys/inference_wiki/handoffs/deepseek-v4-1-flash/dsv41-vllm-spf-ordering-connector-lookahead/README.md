# DeepSeek-V4.1 vLLM shortest-prefill Ordering and connector lookahead

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `model:deepseek-v4-1-flash` `attention:csa2` `attention:swa` `moe:routed` `engine:vllm` `hardware:mi355x` `scope:di` `layout:pd-disaggregated` `goal:max-tput` `stage:p` `stage:router` `bottleneck:scheduling` `bottleneck:load-balance` `method:scheduling` `method:cache-aware-routing`

**Primary evidence** [Selected source projection](content/README.md)

**Producing task** [Related Wiki Task](../../../tasks/serving-experiment/README.md)

## Purpose

Test the joint new scheduler Ordering and KV connector lookahead on an actual closed-loop DI workload.

## Run and environment

2026-12-17 source PR records; vLLM 899943466 compatible fork stack, 1P1D on one MI355X node per arm, DP2 P and D, Mooncake RDMA, UMBP external tier, C1152 AgentX about 105 minutes. Source scored synthetic acceptance and separate actual output gates.

[Recorded environment](content/items/env/environment.md).

## Results

Source T4R with new #73258 Ordering, #72396 SPF and #72397 connector lookahead measured 856,943 vs the FCFS arm 826,862 tok/s/GPU (+3.6%). TTFT p50/p90 7.11/17.83→3.12/7.79 s, native GSM8K 0.975 in both. Mean D requests per step 327–328→362–372. The two scored runs were on different nodes, each after a warm-up; earlier same-recipe runs spread ±0.65%. The off arm had additional KFD eviction, so the precise throughput effect remains approximate; the much larger TTFT difference is the qualified practical observation.

[Selected measured data](content/items/result/summary.json).

## Reproduction

Use [#72396](https://github.com/vllm-project/vllm/pull/72396) rebuilt as an Ordering on #73258 together with [#72397](https://github.com/vllm-project/vllm/pull/72397). Set `--scheduling-policy shortest_prefill_first`, UMBP `lookup_prefetch_limit=8`, and keep connector and starvation guards. Compare FCFS versus the joint intervention at matched workload and host conditions; observe actual waiting-queue ordering and native output gates.

## Limitations

This is a joint two-PR configuration and scheduler-base change. Isolated effects of #72396 and #72397 were not measured on the new implementation; different physical nodes and eviction events confound fine-grained throughput attribution. Preserve exact TTFT and queue regime.

## Evidence

- [Source manifest and artifact hashes](SOURCE.json)
- [Retained source artifact: source-pr72396.md](content/items/result/source-pr72396.md)
- [Retained source artifact: source-pr72397.md](content/items/result/source-pr72397.md)
