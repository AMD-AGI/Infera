# GLM-5.2 vLLM kfd eviction event diagnosis

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `bottleneck:cpu` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `model:glm-5-2` `moe:routed` `role:diagnostic` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/trace-analysis/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 vLLM v0.34 ROCm P4D4 PP4 prefill with ~1.9 TB hipHostAlloc CPU KV tier. Actual source diagnosis/host telemetry Nov25; adverse score arm only necessary causal-observation source (do not publish complete failed optimization data).

Original run identities: `a36-A-clean`, `a38-D-KFD-window-analysis`.

## Results

Successfully localized P long stalls to matching worker KFD queue evictions: source first 190s prefill stall and four PP worker eviction durations196.8/196.2/88.8/81.0s. Actual partial 626s interval counted48 events≥500ms, summed worker eviction time1089.8s, compact_stall93 and page migrations28,480. Clean a36A 3600s score window: zero evictions≥1s, zero compact_stall and migrations. Summed worker event time can exceed wall interval. No THP or host-pinning intervention success claimed.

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

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [003-kfd_evict_summary.py](content/items/artifacts/003-kfd_evict_summary.py)
- [004-host_telemetry.sh](content/items/artifacts/004-host_telemetry.sh)
- [007-engine-config.env](content/items/artifacts/007-engine-config.env)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_001} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0 --` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 8) |
| `WIKI_PATH_002` | `r2048-topkv3-a8cfg-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_002} IP=192.0.2.1 P_GEM=1 D_GEM=1 MC_PROTO=rdma SIM_ACCEPT_LEN=2.99` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- Full raw host telemetry deliberately replaced with actual minimal source summary; retained source digest and exact temporal match. Avoid copying worker PIDs and failed full logs.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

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
- [017-README.zh-CN.md](content/items/artifacts/017-README.zh-CN.md)
