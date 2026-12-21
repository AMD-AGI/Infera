# DeepSeek-V4.1 Flash host KV pool expansion

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:capacity` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main_propose:e2e` `method:cache` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:kv` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Retain the completed original experiment and corresponding control for the stated observation.

## Run and environment

Corrected k39 1P1D four MI355X, P/D immutable Engram cross-leg shared table, UMBP 800/1000 GB, same-node C1152. Larger 1100GB unshared pool had pressure/−12.7% throughput. The two pool-size comparison arms both use sharing and had passed gates.

Original run identities: `h02-a08b-xleg800-c1152`, `h01-a08-xleg1000-c1152`, `h03-a05 baseline`, `h04-a08 repeat`.

## Results

With shared Engram and same C1152, host UMBP pool 800 -> 1000 GB increased realized pool by 25%; object evictions 143k ->108k (~−24.5%), P computed tokens per request 8,566 ->8,429 (−1.6%); P full step 448 ->447 ms. KFD evictions zero in both. Throughput 820,621 vs825,266 is not a causal gain (later baseline829,392, repeat831,215 near noise). This demonstrates a cache-capacity benefit and usable budget, independent from the already admitted Engram sharing mechanism.

Comparison: h01 vs h02 isolate pool size within the shared-table arm. h01 first, h02 second, h03 baseline then h04 repeat. Direct eviction and recompute counters are meaningful; E2E throughput attribution is explicitly withdrawn by source after time-drift controls.

Validation: h01 and h02 retained raw GSM8K 196/200 and all three needle contexts 32/32 each; xleg checkpoint validation and no fallback reported. No old b3..d02 numerical comparison is needed.

## Reproduction

Use the producing Task with the pinned engine, model and workload indicated by this record. Inspect the retained launch/configuration, measurement assets and corresponding source manifest. Resolve each `WIKI_PATH_*` placeholder and anonymized endpoint for the authorized deployment. Repeat the stated comparison and its applicable correctness checks.

## Limitations

Original measured operation and its necessary controls within the stated validation boundary.


## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-a08-k39-engramxleg.sh](content/items/artifacts/001-a08-k39-engramxleg.sh)
- [002-a08b-k39-engramxleg-umbp800.sh](content/items/artifacts/002-a08b-k39-engramxleg-umbp800.sh)
- [003-gsm8k.jsonl](content/items/artifacts/003-gsm8k.jsonl)
- [004-needle128k.jsonl](content/items/artifacts/004-needle128k.jsonl)
- [005-needle16k.jsonl](content/items/artifacts/005-needle16k.jsonl)
- [006-needle64k.jsonl](content/items/artifacts/006-needle64k.jsonl)
- [007-profile_export_aiperf.json](content/items/artifacts/007-profile_export_aiperf.json)
- [008-server_metrics_export.csv](content/items/artifacts/008-server_metrics_export.csv)
- [009-arm.sh](content/items/artifacts/009-arm.sh)
- [010-host-telemetry.txt.gz](content/items/artifacts/010-host-telemetry.txt.gz)
- [011-gsm8k.jsonl](content/items/artifacts/011-gsm8k.jsonl)
- [012-needle128k.jsonl](content/items/artifacts/012-needle128k.jsonl)
- [013-needle16k.jsonl](content/items/artifacts/013-needle16k.jsonl)
- [014-needle64k.jsonl](content/items/artifacts/014-needle64k.jsonl)
- [015-profile_export_aiperf.json](content/items/artifacts/015-profile_export_aiperf.json)
- [016-server_metrics_export.csv](content/items/artifacts/016-server_metrics_export.csv)
- [017-arm.sh](content/items/artifacts/017-arm.sh)
- [018-host-telemetry.txt.gz](content/items/artifacts/018-host-telemetry.txt.gz)
