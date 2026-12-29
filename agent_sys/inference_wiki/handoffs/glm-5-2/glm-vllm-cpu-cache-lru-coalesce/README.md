# GLM-5.2 vLLM CPU KV tier LRU heap and hit-range coalescing

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:cpu` `bottleneck:scheduling` `engine:vllm` `evidence:e2e-unverified` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:kv-cache` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Score the CPU-tier LRU and hit-range metadata changes against the incumbent and compare prefill queue and TTFT.

## Run and environment

GLM-5.2 vLLM v0.34 MI355X PP4/DPA4 P4D4 C104, Nov 26, 1.9 TB prefill CPU KV tier. Two CPU-tier metadata optimizations; distinct from host pin allocator fixes. The AgentX timing used simulated acceptance 2.99.

Original run identities: `a39-D`, `a41-B`.

## Results

With #69540 LRU heap maintenance and #68845 adjacent hit-range coalescing on the 1.9 TB prefill CPU tier, a41-B score 59,070 vs a39-D 58,901 (+0.3%, node noise). TTFT p90 4.07→3.73 s; prefill queue non-empty 37%→30%; a41-B prefill engine queue time 0.34 s, none recorded for a39-D (the source's earlier 0.56–0.70 s is not a paired control). The 54 scheduler stalls/hour (110 s) are the upstream #69540 author's 1 TiB measurement; this run recorded no stall counts.

Comparison: Historical incumbent a39-D on one node and a41-B on another (not same-node causal throughput comparison). Qualify the observed queue and TTFT change as a tentative latency observation, not e2e throughput.

Validation: Metadata-preserving patches; retained original run score/health and queue summaries. a41-B had no KFD queue eviction of 1 s or more in the scored window; its 37 evictions (1,548.7 s in total) all fell in the warmup before it (03:19–03:31 by the source host telemetry), and the long session's 103 requests completed. a39-D's retained summary shows no eviction of 1 s or more over the whole run, so none in its scored window, although its window breakdown failed on an empty window argument; its engine-log stall check read 0 log lines, so the absence of prefill stalls in that window rests on the source narrative. Subsequent recipe/eval validated combined path.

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

Compare a39-D and a41-B on the same 1.9 TB host tier. Verify both LRU heap maintenance and hit-range coalescing. Compare prefill queue occupancy, engine queue time and p90 TTFT. The source recorded no scheduler stall counts; measure them on a same-node control before attributing a stall reduction.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-config.txt](content/items/artifacts/001-config.txt)
- [010-config.txt](content/items/artifacts/010-config.txt)
- [019-68845-coalesce-adjacent-hit-ranges.diff](content/items/artifacts/019-68845-coalesce-adjacent-hit-ranges.diff)
- 020-69540-cpu-lru-no-heap-compaction.diff: not shipped, unchanged upstream diff. vllm-project/vllm [PR #69540](https://github.com/vllm-project/vllm/pull/69540): `git diff 1b9e16f8bf271dbbf4690f4ded3ece12a4e962fe fc0d568a2c15abc6e4e2edd8ef763434ad361858` for `tests/v1/kv_offload/cpu/policies/test_lru.py`, `tests/v1/kv_offload/cpu/test_manager.py`, `vllm/v1/kv_offload/cpu/policies/lru.py`
- [023-engine-config.env](content/items/artifacts/023-engine-config.env)
- [035-engine-config.env](content/items/artifacts/035-engine-config.env)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `File "${WIKI_PATH_001}", line 66, in <module>` | [008-kfd_evictions.txt](content/items/artifacts/008-kfd_evictions.txt) (line 3) |
| `WIKI_PATH_002` | `${WIKI_PATH_002} engine 000, 00:05:46 + 3600 s: 0 lines` | [008-kfd_evictions.txt](content/items/artifacts/008-kfd_evictions.txt) (line 16) |
| `WIKI_PATH_003` | `${WIKI_PATH_003} engine 000, 03:45:29 + 3600 s: 359 lines` | [017-kfd_evictions.txt](content/items/artifacts/017-kfd_evictions.txt) (line 8) |
| `WIKI_PATH_004` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_004} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0` | [023-engine-config.env](content/items/artifacts/023-engine-config.env) (line 8) |
| `WIKI_PATH_005` | `r2048-topkv3-a8cfg-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_005} IP=192.0.2.1 P_GEM=1 D_GEM=1 MC_PROTO=rdma SIM_ACCEPT_LEN=2.99` | [023-engine-config.env](content/items/artifacts/023-engine-config.env) (line 1) |

## Limitations

The patches were combined. The small score difference is within node noise. Control and candidate ran once each on different nodes.

No heap-rebuild (vpd-lru) log or other scheduler stall count exists for a39-D or a41-B; actual score, configured arms, queue and step summaries maintained.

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
- 020-69540-cpu-lru-no-heap-compaction.diff: not shipped, unchanged upstream diff. vllm-project/vllm [PR #69540](https://github.com/vllm-project/vllm/pull/69540): `git diff 1b9e16f8bf271dbbf4690f4ded3ece12a4e962fe fc0d568a2c15abc6e4e2edd8ef763434ad361858` for `tests/v1/kv_offload/cpu/policies/test_lru.py`, `tests/v1/kv_offload/cpu/test_manager.py`, `vllm/v1/kv_offload/cpu/policies/lru.py`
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
