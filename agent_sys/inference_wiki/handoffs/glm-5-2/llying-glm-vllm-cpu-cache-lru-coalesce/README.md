# GLM-5.2 vLLM cpu cache lru coalesce

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:cpu` `bottleneck:scheduling` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:kv-cache` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 vLLM v0.34 MI355X PP4/DPA4 P4D4 C104, Nov26. Two CPU-tier metadata optimizations; distinct from host pin allocator fixes.

Original run identities: `a39-D`, `a41-B`.

## Results

With #69540 LRU heap maintenance and #68845 adjacent hit-range coalescing, a41-B score 59,070 vs a39-D 58,901 (+0.3%, node noise). Prefill queue 0.56–0.70→0.34 s; TTFT p90 4.07→3.73 s; source reports 54 scheduler stalls/hour covering 110 s gone on tested 1 TiB host tier.

Comparison: Historical incumbent a39-D on one node and a41-B on another (not same-node causal throughput comparison). Qualify observed queue/stall/TTFT improvement in already admitted source scope, not e2e throughput.

Validation: Metadata-preserving patches; retained original run score/health and queue summaries; a41 source says no KFD withdrawal and long session 103 requests completed. Subsequent recipe/eval validated combined path.

### Retained output and validation examples

- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-summary.txt](content/items/artifacts/003-summary.txt)
- [004-health.txt](content/items/artifacts/004-health.txt)
- [005-decode_pressure.txt](content/items/artifacts/005-decode_pressure.txt)
- [006-ttft_breakdown.txt](content/items/artifacts/006-ttft_breakdown.txt)
- [007-steplog_summary.txt](content/items/artifacts/007-steplog_summary.txt)
- [008-kfd_evictions.txt](content/items/artifacts/008-kfd_evictions.txt)
- [009-window_tput.txt](content/items/artifacts/009-window_tput.txt)
- [010-config.txt](content/items/artifacts/010-config.txt)
- [011-score.txt](content/items/artifacts/011-score.txt)
- [012-summary.txt](content/items/artifacts/012-summary.txt)
- [013-health.txt](content/items/artifacts/013-health.txt)
- [014-decode_pressure.txt](content/items/artifacts/014-decode_pressure.txt)
- [015-ttft_breakdown.txt](content/items/artifacts/015-ttft_breakdown.txt)
- [016-steplog_summary.txt](content/items/artifacts/016-steplog_summary.txt)
- [017-kfd_evictions.txt](content/items/artifacts/017-kfd_evictions.txt)
- [018-window_tput.txt](content/items/artifacts/018-window_tput.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-config.txt](content/items/artifacts/001-config.txt)
- [010-config.txt](content/items/artifacts/010-config.txt)
- [019-68845-coalesce-adjacent-hit-ranges.diff](content/items/artifacts/019-68845-coalesce-adjacent-hit-ranges.diff)
- [020-69540-cpu-lru-no-heap-compaction.diff](content/items/artifacts/020-69540-cpu-lru-no-heap-compaction.diff)
- [023-engine-config.env](content/items/artifacts/023-engine-config.env)
- [035-engine-config.env](content/items/artifacts/035-engine-config.env)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `File "${WIKI_PATH_001}", line 66, in &lt;module&gt;` | [008-kfd_evictions.txt](content/items/artifacts/008-kfd_evictions.txt) (line 3) |
| `WIKI_PATH_002` | `${WIKI_PATH_002} engine 000, 00:05:46 + 3600 s: 0 lines` | [008-kfd_evictions.txt](content/items/artifacts/008-kfd_evictions.txt) (line 16) |
| `WIKI_PATH_003` | `${WIKI_PATH_003} engine 000, 03:45:29 + 3600 s: 359 lines` | [017-kfd_evictions.txt](content/items/artifacts/017-kfd_evictions.txt) (line 8) |
| `WIKI_PATH_004` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_004} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0 --` | [023-engine-config.env](content/items/artifacts/023-engine-config.env) (line 8) |
| `WIKI_PATH_005` | `r2048-topkv3-a8cfg-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_005} IP=192.0.2.1 P_GEM=1 D_GEM=1 MC_PROTO=rdma SIM_ACCEPT_LEN=2.99` | [023-engine-config.env](content/items/artifacts/023-engine-config.env) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- Original per-request heap rebuild event log absent; actual score, configured arms, queue and step summaries maintained.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-summary.txt](content/items/artifacts/003-summary.txt)
- [004-health.txt](content/items/artifacts/004-health.txt)
- [005-decode_pressure.txt](content/items/artifacts/005-decode_pressure.txt)
- [006-ttft_breakdown.txt](content/items/artifacts/006-ttft_breakdown.txt)
- [007-steplog_summary.txt](content/items/artifacts/007-steplog_summary.txt)
- [008-kfd_evictions.txt](content/items/artifacts/008-kfd_evictions.txt)
- [009-window_tput.txt](content/items/artifacts/009-window_tput.txt)
- [010-config.txt](content/items/artifacts/010-config.txt)
- [011-score.txt](content/items/artifacts/011-score.txt)
- [012-summary.txt](content/items/artifacts/012-summary.txt)
- [013-health.txt](content/items/artifacts/013-health.txt)
- [014-decode_pressure.txt](content/items/artifacts/014-decode_pressure.txt)
- [015-ttft_breakdown.txt](content/items/artifacts/015-ttft_breakdown.txt)
- [016-steplog_summary.txt](content/items/artifacts/016-steplog_summary.txt)
- [017-kfd_evictions.txt](content/items/artifacts/017-kfd_evictions.txt)
- [018-window_tput.txt](content/items/artifacts/018-window_tput.txt)
- [019-68845-coalesce-adjacent-hit-ranges.diff](content/items/artifacts/019-68845-coalesce-adjacent-hit-ranges.diff)
- [020-69540-cpu-lru-no-heap-compaction.diff](content/items/artifacts/020-69540-cpu-lru-no-heap-compaction.diff)
- [021-agentx_conc104.json](content/items/artifacts/021-agentx_conc104.json)
- [022-score.txt](content/items/artifacts/022-score.txt)
- [023-engine-config.env](content/items/artifacts/023-engine-config.env)
- [024-prefill_usage.txt](content/items/artifacts/024-prefill_usage.txt)
- [025-hit_timeline.txt](content/items/artifacts/025-hit_timeline.txt)
- [026-ideal_hit.txt](content/items/artifacts/026-ideal_hit.txt)
- [027-render_and_stages.txt](content/items/artifacts/027-render_and_stages.txt)
- [028-samples_summary.txt](content/items/artifacts/028-samples_summary.txt)
- [029-ttft_breakdown.txt](content/items/artifacts/029-ttft_breakdown.txt)
- [030-window_tput.txt](content/items/artifacts/030-window_tput.txt)
- [031-decode_pressure.txt](content/items/artifacts/031-decode_pressure.txt)
- [032-dp_balance.txt](content/items/artifacts/032-dp_balance.txt)
- [033-agentx_conc104.json](content/items/artifacts/033-agentx_conc104.json)
- [034-score.txt](content/items/artifacts/034-score.txt)
- [035-engine-config.env](content/items/artifacts/035-engine-config.env)
- [036-prefill_usage.txt](content/items/artifacts/036-prefill_usage.txt)
- [037-hit_timeline.txt](content/items/artifacts/037-hit_timeline.txt)
- [038-ideal_hit.txt](content/items/artifacts/038-ideal_hit.txt)
- [039-render_and_stages.txt](content/items/artifacts/039-render_and_stages.txt)
- [040-samples_summary.txt](content/items/artifacts/040-samples_summary.txt)
- [041-ttft_breakdown.txt](content/items/artifacts/041-ttft_breakdown.txt)
- [042-window_tput.txt](content/items/artifacts/042-window_tput.txt)
- [043-decode_pressure.txt](content/items/artifacts/043-decode_pressure.txt)
- [044-dp_balance.txt](content/items/artifacts/044-dp_balance.txt)
