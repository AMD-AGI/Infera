# GLM-5.2 vLLM concurrency sweep bracketing the C152 operating point

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `bottleneck:load-balance` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `method:sweep` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Bracket the C152 operating point with measured load and queue data.

## Run and environment

GLM-5.2 vLLM v0.34 ROCm P4D4 PP4/DPA4 8 MI355X, AgentX 3600 s draft 4 golden AL 3.33. Nov 26. C104/C136 may different nodes; C120/C152 same node; peak point matches cluster B a49 repeat.

Original run identities: `a44-B-C104`, `a47-B-C120`, `a48-B-C136`, `a49-B-C152`, `a49-gsm8k-c152`, `C1-full-C152`.

## Results

Draft 4 same tested recipe score C104 60,170, C120 64,331, C136 68,471, C152 71,061. Same-node C120→C152 gives +10.46%. Prefill queue 0.41→3.32 s and TTFT mean 2.54→8.18 s, decode KV pressure rises. Higher C168 failed to improve and is retained only as excluded applicability boundary; no claim global peak.

Comparison: Control is C120 a47 and treatment C152 a49 same node; C104/C136 helpful approximate sweep observations, not paired causal estimates. Record C152 nine KFD withdrawals totaling 59 s.

Validation: a44 actual gate 197/200, needle 32/32, GSM8K 32/32, genuine AL 4.01; same recipe at C152 full InferenceX GSM8K 0.9689 (actual results/a49-gsm8k-c152 JSON), final C1 real AL 3.254/golden 3.33 and full eval passes.

### Retained output and validation examples

- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-summary.txt](content/items/artifacts/003-summary.txt)
- [004-health.txt](content/items/artifacts/004-health.txt)
- [005-gate.txt](content/items/artifacts/005-gate.txt)
- [006-probe-stats.out](content/items/artifacts/006-probe-stats.out)
- [007-decode_pressure.txt](content/items/artifacts/007-decode_pressure.txt)
- [008-ttft_breakdown.txt](content/items/artifacts/008-ttft_breakdown.txt)
- [009-steplog_summary.txt](content/items/artifacts/009-steplog_summary.txt)
- [010-window_tput.txt](content/items/artifacts/010-window_tput.txt)
- [011-kfd_evictions.txt](content/items/artifacts/011-kfd_evictions.txt)
- [012-config.txt](content/items/artifacts/012-config.txt)
- [013-score.txt](content/items/artifacts/013-score.txt)
- [014-summary.txt](content/items/artifacts/014-summary.txt)
- [015-health.txt](content/items/artifacts/015-health.txt)
- [016-decode_pressure.txt](content/items/artifacts/016-decode_pressure.txt)
- [017-ttft_breakdown.txt](content/items/artifacts/017-ttft_breakdown.txt)
- [018-steplog_summary.txt](content/items/artifacts/018-steplog_summary.txt)

## Reproduction

Order a44, a47, a48 and a49 by concurrency. Use the same-node C120 and C152 arms for the direct score contrast. Compare TTFT, P queue time and D KV pressure together.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-config.txt](content/items/artifacts/001-config.txt)
- [012-config.txt](content/items/artifacts/012-config.txt)
- [021-score-a47-B.env](content/items/artifacts/021-score-a47-B.env)
- [022-config.txt](content/items/artifacts/022-config.txt)
- [031-score-a48-B.env](content/items/artifacts/031-score-a48-B.env)
- [032-config.txt](content/items/artifacts/032-config.txt)
- [041-score-a49-B.env](content/items/artifacts/041-score-a49-B.env)
- [047-engine-config.env](content/items/artifacts/047-engine-config.env)
- [058-engine-config.env](content/items/artifacts/058-engine-config.env)
- [069-engine-config.env](content/items/artifacts/069-engine-config.env)
- [080-engine-config.env](content/items/artifacts/080-engine-config.env)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `${WIKI_PATH_001} engine 000, 11:34:06 + 3600 s: 360 lines` | [011-kfd_evictions.txt](content/items/artifacts/011-kfd_evictions.txt) (line 8) |
| `WIKI_PATH_002` | `${WIKI_PATH_002} engine 000, 13:17:33 + 3600 s: 360 lines` | [020-kfd_evictions.txt](content/items/artifacts/020-kfd_evictions.txt) (line 12) |
| `WIKI_PATH_003` | `${WIKI_PATH_003} engine 000, 14:25:46 + 3600 s: 359 lines` | [030-kfd_evictions.txt](content/items/artifacts/030-kfd_evictions.txt) (line 12) |
| `WIKI_PATH_004` | `${WIKI_PATH_004} engine 000, 14:57:59 + 3600 s: 358 lines` | [040-kfd_evictions.txt](content/items/artifacts/040-kfd_evictions.txt) (line 12) |
| `WIKI_PATH_005` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.2 --model ${WIKI_PATH_005} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0` | [047-engine-config.env](content/items/artifacts/047-engine-config.env) (line 8) |
| `WIKI_PATH_006` | `r2048-topkv3-a8cfg-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_006} IP=192.0.2.2 P_GEM=1 D_GEM=1 MC_PROTO=rdma SIM_ACCEPT_LEN=3.33` | [047-engine-config.env](content/items/artifacts/047-engine-config.env) (line 1) |

## Limitations

The C104 and C136 runs may be on other nodes. The tested maximum does not establish a global peak.

Full raw requests absent in original a47/a49 folders; original config/score/per-role data and actual quality eval retained.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-summary.txt](content/items/artifacts/003-summary.txt)
- [004-health.txt](content/items/artifacts/004-health.txt)
- [005-gate.txt](content/items/artifacts/005-gate.txt)
- [006-probe-stats.out](content/items/artifacts/006-probe-stats.out)
- [007-decode_pressure.txt](content/items/artifacts/007-decode_pressure.txt)
- [008-ttft_breakdown.txt](content/items/artifacts/008-ttft_breakdown.txt)
- [009-steplog_summary.txt](content/items/artifacts/009-steplog_summary.txt)
- [010-window_tput.txt](content/items/artifacts/010-window_tput.txt)
- [011-kfd_evictions.txt](content/items/artifacts/011-kfd_evictions.txt)
- [012-config.txt](content/items/artifacts/012-config.txt)
- [013-score.txt](content/items/artifacts/013-score.txt)
- [014-summary.txt](content/items/artifacts/014-summary.txt)
- [015-health.txt](content/items/artifacts/015-health.txt)
- [016-decode_pressure.txt](content/items/artifacts/016-decode_pressure.txt)
- [017-ttft_breakdown.txt](content/items/artifacts/017-ttft_breakdown.txt)
- [018-steplog_summary.txt](content/items/artifacts/018-steplog_summary.txt)
- [019-window_tput.txt](content/items/artifacts/019-window_tput.txt)
- [020-kfd_evictions.txt](content/items/artifacts/020-kfd_evictions.txt)
- [021-score-a47-B.env](content/items/artifacts/021-score-a47-B.env)
- [022-config.txt](content/items/artifacts/022-config.txt)
- [023-score.txt](content/items/artifacts/023-score.txt)
- [024-summary.txt](content/items/artifacts/024-summary.txt)
- [025-health.txt](content/items/artifacts/025-health.txt)
- [026-decode_pressure.txt](content/items/artifacts/026-decode_pressure.txt)
- [027-ttft_breakdown.txt](content/items/artifacts/027-ttft_breakdown.txt)
- [028-steplog_summary.txt](content/items/artifacts/028-steplog_summary.txt)
- [029-window_tput.txt](content/items/artifacts/029-window_tput.txt)
- [030-kfd_evictions.txt](content/items/artifacts/030-kfd_evictions.txt)
- [031-score-a48-B.env](content/items/artifacts/031-score-a48-B.env)
- [032-config.txt](content/items/artifacts/032-config.txt)
- [033-score.txt](content/items/artifacts/033-score.txt)
- [034-summary.txt](content/items/artifacts/034-summary.txt)
- [035-health.txt](content/items/artifacts/035-health.txt)
- [036-decode_pressure.txt](content/items/artifacts/036-decode_pressure.txt)
- [037-ttft_breakdown.txt](content/items/artifacts/037-ttft_breakdown.txt)
- [038-steplog_summary.txt](content/items/artifacts/038-steplog_summary.txt)
- [039-window_tput.txt](content/items/artifacts/039-window_tput.txt)
- [040-kfd_evictions.txt](content/items/artifacts/040-kfd_evictions.txt)
- [041-score-a49-B.env](content/items/artifacts/041-score-a49-B.env)
- [042-results_2026-11-27T18-39-37.602548.json](content/items/artifacts/042-results_2026-11-27T18-39-37.602548.json)
- [044-al_gate_al_gate.json](content/items/artifacts/044-al_gate_al_gate.json)
- [045-agentx_conc104.json](content/items/artifacts/045-agentx_conc104.json)
- [046-score.txt](content/items/artifacts/046-score.txt)
- [047-engine-config.env](content/items/artifacts/047-engine-config.env)
- [048-prefill_usage.txt](content/items/artifacts/048-prefill_usage.txt)
- [049-hit_timeline.txt](content/items/artifacts/049-hit_timeline.txt)
- [050-ideal_hit.txt](content/items/artifacts/050-ideal_hit.txt)
- [051-render_and_stages.txt](content/items/artifacts/051-render_and_stages.txt)
- [052-samples_summary.txt](content/items/artifacts/052-samples_summary.txt)
- [053-ttft_breakdown.txt](content/items/artifacts/053-ttft_breakdown.txt)
- [054-window_tput.txt](content/items/artifacts/054-window_tput.txt)
- [055-decode_pressure.txt](content/items/artifacts/055-decode_pressure.txt)
- [056-dp_balance.txt](content/items/artifacts/056-dp_balance.txt)
- [057-score.txt](content/items/artifacts/057-score.txt)
- [058-engine-config.env](content/items/artifacts/058-engine-config.env)
- [059-prefill_usage.txt](content/items/artifacts/059-prefill_usage.txt)
- [060-hit_timeline.txt](content/items/artifacts/060-hit_timeline.txt)
- [061-ideal_hit.txt](content/items/artifacts/061-ideal_hit.txt)
- [062-render_and_stages.txt](content/items/artifacts/062-render_and_stages.txt)
- [063-samples_summary.txt](content/items/artifacts/063-samples_summary.txt)
- [064-ttft_breakdown.txt](content/items/artifacts/064-ttft_breakdown.txt)
- [065-window_tput.txt](content/items/artifacts/065-window_tput.txt)
- [066-decode_pressure.txt](content/items/artifacts/066-decode_pressure.txt)
- [067-dp_balance.txt](content/items/artifacts/067-dp_balance.txt)
- [068-score.txt](content/items/artifacts/068-score.txt)
- [069-engine-config.env](content/items/artifacts/069-engine-config.env)
- [070-prefill_usage.txt](content/items/artifacts/070-prefill_usage.txt)
- [071-hit_timeline.txt](content/items/artifacts/071-hit_timeline.txt)
- [072-ideal_hit.txt](content/items/artifacts/072-ideal_hit.txt)
- [073-render_and_stages.txt](content/items/artifacts/073-render_and_stages.txt)
- [074-samples_summary.txt](content/items/artifacts/074-samples_summary.txt)
- [075-ttft_breakdown.txt](content/items/artifacts/075-ttft_breakdown.txt)
- [076-window_tput.txt](content/items/artifacts/076-window_tput.txt)
- [077-decode_pressure.txt](content/items/artifacts/077-decode_pressure.txt)
- [078-dp_balance.txt](content/items/artifacts/078-dp_balance.txt)
- [079-score.txt](content/items/artifacts/079-score.txt)
- [080-engine-config.env](content/items/artifacts/080-engine-config.env)
- [081-prefill_usage.txt](content/items/artifacts/081-prefill_usage.txt)
- [082-hit_timeline.txt](content/items/artifacts/082-hit_timeline.txt)
- [083-ideal_hit.txt](content/items/artifacts/083-ideal_hit.txt)
- [084-render_and_stages.txt](content/items/artifacts/084-render_and_stages.txt)
- [085-samples_summary.txt](content/items/artifacts/085-samples_summary.txt)
- [086-ttft_breakdown.txt](content/items/artifacts/086-ttft_breakdown.txt)
- [087-window_tput.txt](content/items/artifacts/087-window_tput.txt)
- [088-decode_pressure.txt](content/items/artifacts/088-decode_pressure.txt)
- [089-dp_balance.txt](content/items/artifacts/089-dp_balance.txt)
