# DeepSeek-V4.1 early-allocation DI queue residence measurements

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `model:deepseek-v4-1-flash` `attention:csa2` `attention:swa` `moe:routed` `engine:sglang` `hardware:mi355x` `scope:di` `layout:pd-disaggregated` `goal:max-tput` `stage:p` `stage:d` `stage:kv` `bottleneck:scheduling` `bottleneck:capacity` `method:queue-analysis` `method:little-law`

**Primary evidence** [Selected source projection](content/README.md)

**Producing task** [Related Wiki Task](../../../tasks/queue-residence/README.md)

## Purpose

Collect matched queue-population, crossing and stage-histogram evidence from a live SGLang DI run.

## Run and environment

2026-11-30, SGLang 6be0d75ae (v0.5.23-rocm10-mi35x-20261111), MI355X P4D4 TP4 DPA4, C768, r20-p3 client profiling window 1229.5 s and 18119 completed requests; an additional differently loaded log run validated state interpretation only.

[Recorded environment](content/items/env/environment.md).

## Results

The measured P bootstrap/waiting/running/inflight population totaled about 367.4 requests versus D transfer 367.9: early D allocation means the D transfer queue includes requests still on P. P waiting averaged 344.5 requests and arrival/completion rate 14.737 req/s in the client window, giving Little residence 23.38 s. Completed P waiting histogram mean 7.84 s and D transfer histogram 8.47 s refer to completed stage observations; source censoring explains why the occupancy estimate and completed histogram differ. D preallocation mean 1.2 ms, D waiting 0.24 ms. The source independently checked 238 five-second metric scrapes and log-stage distributions.

[Selected measured data](content/items/result/summary.json).

## Reproduction

Use [the common queue-residence procedure](../../../tasks/queue-residence/README.md). Scrape the same per-rank metric series and stage histograms across the declared client phase, then capture corresponding server logs. Preserve crossing counts and time domains; sum the P populations across actual ranks and compare against D transfer. The retained script and source table give the original stage definitions and computation.

## Limitations

This is an actual diagnostic Handoff, not an optimization gain. Stage histogram timing includes interval censoring; D transfer residence includes upstream P time under early allocation, and is not a physical-wire latency measurement. The separate logging run had a different request rate and may not substitute for the scored run.

## Evidence

- [Source manifest and artifact hashes](SOURCE.json)
- [Retained source artifact: source-queue.md](content/items/result/source-queue.md)
- [Retained source artifact: qcount-buckets.py](content/items/code/qcount-buckets.py)
- [Retained source artifact: stagebuckets.py](content/items/code/stagebuckets.py)
