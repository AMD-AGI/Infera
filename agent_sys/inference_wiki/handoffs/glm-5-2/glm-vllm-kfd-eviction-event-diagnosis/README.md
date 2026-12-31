# GLM-5.2 vLLM prefill stall diagnosis from KFD queue eviction events

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `bottleneck:cpu` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:analysis` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/trace-analysis/README.md).

## Purpose

Locate long prefill stalls in per-worker eviction records.

## Run and environment

GLM-5.2 vLLM v0.34 ROCm P4D4 PP4 prefill with an approximately 1.9 TB CPU KV tier. The November 25 host telemetry covers a clean run and the stall interval of the affected run. The AgentX timing used simulated acceptance 2.99.

Original run identities: `a36-A-clean`, `a38-D-KFD-window-analysis`.

## Results

Successfully localized P long stalls to matching worker KFD queue evictions: source first 190s prefill stall and four PP worker eviction durations 196.8/196.2/88.8/81.0s. Actual partial 626s interval counted 48 events≥500ms, summed worker eviction time 1089.8s, compact_stall 93 and page migrations 28,480. Clean a36A 3600s score window: zero evictions≥1s, zero compact_stall and migrations. Summed worker event time can exceed wall interval. No THP or host-pinning intervention success claimed.

Comparison: Compare matching event timestamps and healthy window from a36; a38 had severe prefill worker queue withdrawals with D still running. Correlation supports observed KFD stall, cooccurring khugepaged/compaction trigger inferred; THP-off efficacy unproven.

Validation: Source actual `kfd_evictions_partial-2012.txt` (small diagnostic result table) and a36 healthy window summary, source report; output of real diagnosis, not an effective optimization arm. Preserve only minimal event/count summary and no complete failed packup.

### Retained output and validation examples

- [001-kfd_evictions_partial-2012.txt](content/items/artifacts/001-kfd_evictions_partial-2012.txt)
- [002-kfd_evictions_window.txt](content/items/artifacts/002-kfd_evictions_window.txt)
- [003-kfd_evict_summary.py](content/items/artifacts/003-kfd_evict_summary.py)
- [005-agentx_conc104.json](content/items/artifacts/005-agentx_conc104.json)
- [006-score.txt](content/items/artifacts/006-score.txt)
- [007-engine-config.env](content/items/artifacts/007-engine-config.env)
- [008-prefill_usage.txt](content/items/artifacts/008-prefill_usage.txt)
- [009-hit_timeline.txt](content/items/artifacts/009-hit_timeline.txt)
- [010-ideal_hit.txt](content/items/artifacts/010-ideal_hit.txt)
- [011-render_and_stages.txt](content/items/artifacts/011-render_and_stages.txt)
- [012-samples_summary.txt](content/items/artifacts/012-samples_summary.txt)
- [013-ttft_breakdown.txt](content/items/artifacts/013-ttft_breakdown.txt)
- [014-window_tput.txt](content/items/artifacts/014-window_tput.txt)
- [015-decode_pressure.txt](content/items/artifacts/015-decode_pressure.txt)
- [016-dp_balance.txt](content/items/artifacts/016-dp_balance.txt)

## Reproduction

Align the first stalled step in a38-D with the PP workers’ KFD intervals. Compare the 626-second sample to the clean a36-A window, recording event count, union and summed worker time separately.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [003-kfd_evict_summary.py](content/items/artifacts/003-kfd_evict_summary.py)
- [004-host_telemetry.sh](content/items/artifacts/004-host_telemetry.sh)
- [007-engine-config.env](content/items/artifacts/007-engine-config.env)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_001} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 8) |
| `WIKI_PATH_002` | `r2048-topkv3-a8cfg-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_002} IP=192.0.2.1 P_GEM=1 D_GEM=1 MC_PROTO=rdma SIM_ACCEPT_LEN=2.99` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 1); engine image and INFERA_SRC: [rebuild notes](../glm-vllm-gem-vmm-device-copy/content/items/code/README.md) |

## Limitations

Concurrent worker evictions overlap. Summed worker seconds can exceed wall time and cannot identify a specific allocator fix.

Full raw host telemetry deliberately replaced with actual minimal source summary; retained source digest and exact temporal match. Avoid copying worker PIDs and failed full logs.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-kfd_evictions_partial-2012.txt](content/items/artifacts/001-kfd_evictions_partial-2012.txt)
- [002-kfd_evictions_window.txt](content/items/artifacts/002-kfd_evictions_window.txt)
- [003-kfd_evict_summary.py](content/items/artifacts/003-kfd_evict_summary.py)
- [004-host_telemetry.sh](content/items/artifacts/004-host_telemetry.sh)
- [005-agentx_conc104.json](content/items/artifacts/005-agentx_conc104.json)
- [006-score.txt](content/items/artifacts/006-score.txt)
- [007-engine-config.env](content/items/artifacts/007-engine-config.env)
- [008-prefill_usage.txt](content/items/artifacts/008-prefill_usage.txt)
- [009-hit_timeline.txt](content/items/artifacts/009-hit_timeline.txt)
- [010-ideal_hit.txt](content/items/artifacts/010-ideal_hit.txt)
- [011-render_and_stages.txt](content/items/artifacts/011-render_and_stages.txt)
- [012-samples_summary.txt](content/items/artifacts/012-samples_summary.txt)
- [013-ttft_breakdown.txt](content/items/artifacts/013-ttft_breakdown.txt)
- [014-window_tput.txt](content/items/artifacts/014-window_tput.txt)
- [015-decode_pressure.txt](content/items/artifacts/015-decode_pressure.txt)
- [016-dp_balance.txt](content/items/artifacts/016-dp_balance.txt)
- [017-README.md](content/items/artifacts/017-README.md)
