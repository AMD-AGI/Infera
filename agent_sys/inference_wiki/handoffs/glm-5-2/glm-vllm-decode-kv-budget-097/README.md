# GLM-5.2 vLLM decode GPU memory utilization 0.97 and KV budget

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Measure the additional decode KV budget at utilization 0.97.

## Run and environment

GLM-5.2 vLLM v0.34 MI355X P4D4, C104 and C152, Nov 24–27. Original a25 and a49 stacks use D utilization 0.95; actual higher budget 0.97. Conditional tested capacity action only. The C104 and C152 AgentX runs used simulated acceptance 2.99 and 3.33 respectively. The base m10/a-series stack ran a 1.9 TB (1.73 TiB) prefill CPU KV tier, above the later-identified InferenceX per-role cap of about 1.47 TiB for the 4-GPU prefill; absolute scores and prefill-side deltas are not validated under that cap.

Original run identities: `a25`, `a27`, `a28-A`, `a28-B`, `a49`, `a53-B`.

## Results

D utilization 0.95→0.97: C104 GPU KV per rank 3,140,480→3,268,224 (+4.07%) in a27 and paired a28; C104 decode engine queue time 0.62→0.56 s (a25→a27) and 0.60→0.53 s (a28 pair). TTFT p90 fell 5.56→5.22 s in the first pair but rose 5.22→5.33 s in the a28 repeat. Two same-node A/B pairs mean score 56,395→56,517 (+0.22%, repeat variation ~0.19%); the source saw no visible score or TTFT effect and kept 0.95 for lower OOM risk. C152 a53 capacity 3,490,880→3,622,272 (+3.76%), mean D wait-for-KV requests 14.9→11.9; P wait 20→24, offloading queue pressure to P, score 71,061→71,314 (+0.36%) within noise, which the source did not count as a gain. Direct capacity effect repeated, no net E2E gain.

Comparison: Same-node a25→a27 and a28 repeated paired controls; a53 vs a49 single C152 configuration-only comparison. Independent measured token pool size. Prior gate on a25 shadow baseline; capacity setting changes no numerical computation.

Validation: a25-S original real gate clean: smoke 6/6 GSM8K 197/200 needle 32/32, real AL 3.481. Higher-memory actual completed 3600s a27/a28, no OOM and zero KFD queue eviction in retained health. a53 also full score and no OOM/eviction. No separate exact higher-GMU gate; source config-only scoring policy. Do not imply complete stress qualification beyond tested runs.

## Reproduction

Read a25, a27 and both a28 arms at C104, then compare a49 with a53 at C152. Check KV tokens, worker health, P wait and D wait separately.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `R=${R:-${WIKI_PATH_001}} # run_once.sbatch does not export R` | [017-once.sh](content/items/artifacts/017-once.sh) (line 18) |
| `WIKI_PATH_002` | `B=${WIKI_PATH_002}` | [017-once.sh](content/items/artifacts/017-once.sh) (line 20) |
| `WIKI_PATH_003` | `KF=${WIKI_PATH_003}` | [017-once.sh](content/items/artifacts/017-once.sh) (line 21) |

## Limitations

The larger budget moves waiting toward prefill at C152. There is no separately gated model-quality comparison at the higher budget.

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
- [017-once.sh](content/items/artifacts/017-once.sh) (engine image: [rebuild notes](../glm-vllm-gem-vmm-device-copy/content/items/code/README.md))
- [018-decode-kv-size.txt](content/items/artifacts/018-decode-kv-size.txt)
- [019-score.txt](content/items/artifacts/019-score.txt)
- [020-score-a53-B.env](content/items/artifacts/020-score-a53-B.env)
- [021-decode-kv-size.txt](content/items/artifacts/021-decode-kv-size.txt)
- [022-score.txt](content/items/artifacts/022-score.txt)
- [023-health.txt](content/items/artifacts/023-health.txt)
- [024-once.sh](content/items/artifacts/024-once.sh)
- [025-ttft_breakdown.txt](content/items/artifacts/025-ttft_breakdown.txt)
- [026-ttft_breakdown.txt](content/items/artifacts/026-ttft_breakdown.txt)
- [027-ttft_breakdown.txt](content/items/artifacts/027-ttft_breakdown.txt)
- [028-ttft_breakdown.txt](content/items/artifacts/028-ttft_breakdown.txt)
