# GLM-5.2 vLLM decode KV budget 097

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Retain the completed original experiment and corresponding control for the stated observation.

## Run and environment

GLM-5.2 vLLM v0.34 MI355X P4D4, C104 and C152, Nov 24–27. Original a25 and a49 stacks use D utilization0.95; actual higher budget0.97. Conditional tested capacity action only.

Original run identities: `a25`, `a27`, `a28-A`, `a28-B`, `a49`, `a53-B`.

## Results

D utilization 0.95→0.97: C104 GPU KV per rank 3,140,480→3,268,224 (+4.07%) in a27 and paired a28; C104 D queue 0.62→0.56s and TTFT p90 5.56→5.22. Two same-node A/B pairs mean score 56,395→56,517 (+0.22%, repeat variation ~0.19%); TTFT means effectively same. C152 a53 capacity 3,490,880→3,622,272 (+3.76%), mean D wait-for-KV requests14.9→11.9; P wait20→24, offloading queue pressure to P, score 71,061→71,314 (+0.36%) within noise. Direct capacity effect repeated, no net E2E gain.

Comparison: Same-node a25→a27 and a28 repeated paired controls; a53 vs a49 single C152 configuration-only comparison. Independent measured token pool size. Prior gate on a25 shadow baseline; capacity setting changes no numerical computation.

Validation: a25-S original real gate clean: smoke6/6 GSM8K197/200 needle32/32, real AL3.481. Higher-memory actual completed 3600s a27/a28, no OOM and zero KFD queue eviction in retained health. a53 also full score and no OOM/eviction. No separate exact higher-GMU gate; source config-only scoring policy. Do not imply complete stress qualification beyond tested runs.

## Reproduction

Use the producing Task with the pinned engine, model and workload indicated by this record. Inspect the retained launch/configuration, measurement assets and corresponding source manifest. Resolve each `WIKI_PATH_*` placeholder and anonymized endpoint for the authorized deployment. Repeat the stated comparison and its applicable correctness checks.

## Limitations

Original measured operation and its necessary controls within the stated validation boundary.


## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [002-gate.txt](content/items/artifacts/002-gate.txt)
- [003-score.txt](content/items/artifacts/003-score.txt)
- [004-decode-kv-size.txt](content/items/artifacts/004-decode-kv-size.txt)
- [005-score-a27-B.env](content/items/artifacts/005-score-a27-B.env)
- [006-score.txt](content/items/artifacts/006-score.txt)
- [007-decode-kv-size.txt](content/items/artifacts/007-decode-kv-size.txt)
- [008-health.txt](content/items/artifacts/008-health.txt)
- [009-score-a28-A.env](content/items/artifacts/009-score-a28-A.env)
- [010-score.txt](content/items/artifacts/010-score.txt)
- [011-decode-kv-size.txt](content/items/artifacts/011-decode-kv-size.txt)
- [012-health.txt](content/items/artifacts/012-health.txt)
- [013-score-a28-B.env](content/items/artifacts/013-score-a28-B.env)
- [014-score.txt](content/items/artifacts/014-score.txt)
- [015-decode-kv-size.txt](content/items/artifacts/015-decode-kv-size.txt)
- [016-health.txt](content/items/artifacts/016-health.txt)
- [017-once.sh](content/items/artifacts/017-once.sh)
- [018-decode-kv-size.txt](content/items/artifacts/018-decode-kv-size.txt)
- [019-score.txt](content/items/artifacts/019-score.txt)
- [020-score-a53-B.env](content/items/artifacts/020-score-a53-B.env)
- [021-decode-kv-size.txt](content/items/artifacts/021-decode-kv-size.txt)
- [022-score.txt](content/items/artifacts/022-score.txt)
- [023-health.txt](content/items/artifacts/023-health.txt)
- [024-once.sh](content/items/artifacts/024-once.sh)
