# GLM-5.2 vLLM decode prefix cache reuse after preemption

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `bottleneck:scheduling` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:kv-cache` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Measure decode prefix reuse after preemption.

## Run and environment

GLM-5.2 vLLM v0.34.0 ROCm MI355X P4D4 PP4/DP4, AgentX C104, 3600s, simulated acceptance score, tested Nov 23, 2026. The AgentX timing used simulated acceptance 2.99. The base m10/a-series stack ran a 1.9 TB (1.73 TiB) prefill CPU KV tier, above the later-identified InferenceX per-role cap of about 1.47 TiB for the 4-GPU prefill; absolute scores and prefill-side deltas are not validated under that cap.

Original run identities: `a1-syncskip`, `a2-dprefix`.

## Results

Same-node a1→a2, both with sparse metadata sync-skip, 49,476→51,572 total tok/s/GPU (+4.24%). Excess decode recompute time 6.6%→0.2%; 17 preemptions recomputed about 11,000 tokens; FULL step p50 remains 48 ms; TTFT mean 4.60→4.10 s and p90 9.57→7.59 s.

Comparison: a2 adds decode prefix cache on the a1 syncskip configuration (same node); a0 is diagnostic context only. Full step timing held constant and benefit explained by recompute removal.

Validation: Gate 197/200 GSM8K probe, 32/32 needle + 31/32 long-context, real AL 3.455; actual gate-dprefix flag lines, probe-stats, score and steplog retained.

### Retained output and validation examples

- [001-once.sh](content/items/artifacts/001-once.sh)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-summary.txt](content/items/artifacts/003-summary.txt)
- [004-steplog_summary.txt](content/items/artifacts/004-steplog_summary.txt)
- [005-decode_pressure.txt](content/items/artifacts/005-decode_pressure.txt)
- [006-gate.txt](content/items/artifacts/006-gate.txt)
- [007-probe-stats.out](content/items/artifacts/007-probe-stats.out)
- [008-smoke.out](content/items/artifacts/008-smoke.out)
- [009-gate-syncskip-counter.txt](content/items/artifacts/009-gate-syncskip-counter.txt)
- [010-window_tput.txt](content/items/artifacts/010-window_tput.txt)
- [011-metrics-delta.json](content/items/artifacts/011-metrics-delta.json)
- [012-once.sh](content/items/artifacts/012-once.sh)
- [013-score.txt](content/items/artifacts/013-score.txt)
- [014-summary.txt](content/items/artifacts/014-summary.txt)
- [015-steplog_summary.txt](content/items/artifacts/015-steplog_summary.txt)
- [016-decode_pressure.txt](content/items/artifacts/016-decode_pressure.txt)
- [017-gate.txt](content/items/artifacts/017-gate.txt)
- [018-probe-stats.out](content/items/artifacts/018-probe-stats.out)

## Reproduction

Hold sync-skip fixed on a1 and a2. Check the decode prefix-cache flag, recompute time and preempted-token count. Compare FULL-step latency and TTFT separately.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-once.sh](content/items/artifacts/001-once.sh)
- [012-once.sh](content/items/artifacts/012-once.sh)
- [024-p4d4-a2-dprefix.sh](content/items/artifacts/024-p4d4-a2-dprefix.sh)
- [025-p4d4-a1-syncskip.sh](content/items/artifacts/025-p4d4-a1-syncskip.sh)
- [026-vpd_steplog.py](content/items/artifacts/026-vpd_steplog.py)
- [027-decode_pressure.py](content/items/artifacts/027-decode_pressure.py)
- [030-engine-config.env](content/items/artifacts/030-engine-config.env)
- [042-engine-config.env](content/items/artifacts/042-engine-config.env)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `R=${R:-${WIKI_PATH_001}} # run_once.sbatch does not export R` | [001-once.sh](content/items/artifacts/001-once.sh) (line 6) |
| `WIKI_PATH_002` | `B=${WIKI_PATH_002}` | [001-once.sh](content/items/artifacts/001-once.sh) (line 8) |
| `WIKI_PATH_003` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_003} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0` | [030-engine-config.env](content/items/artifacts/030-engine-config.env) (line 8) |
| `WIKI_PATH_004` | `a1-syncskip-m10cfg-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_004} IP=192.0.2.1 P_GEM=1 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [030-engine-config.env](content/items/artifacts/030-engine-config.env) (line 1) |

## Limitations

The matched step median stayed at 48 ms. The observed saving came from doing less recomputation.

Raw step CSVs and full client records not retained in these directories; per-run historical step/score summaries and actual gate and launch snapshots retained.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-once.sh](content/items/artifacts/001-once.sh)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-summary.txt](content/items/artifacts/003-summary.txt)
- [004-steplog_summary.txt](content/items/artifacts/004-steplog_summary.txt)
- [005-decode_pressure.txt](content/items/artifacts/005-decode_pressure.txt)
- [006-gate.txt](content/items/artifacts/006-gate.txt)
- [007-probe-stats.out](content/items/artifacts/007-probe-stats.out)
- [008-smoke.out](content/items/artifacts/008-smoke.out)
- [009-gate-syncskip-counter.txt](content/items/artifacts/009-gate-syncskip-counter.txt)
- [010-window_tput.txt](content/items/artifacts/010-window_tput.txt)
- [011-metrics-delta.json](content/items/artifacts/011-metrics-delta.json)
- [012-once.sh](content/items/artifacts/012-once.sh)
- [013-score.txt](content/items/artifacts/013-score.txt)
- [014-summary.txt](content/items/artifacts/014-summary.txt)
- [015-steplog_summary.txt](content/items/artifacts/015-steplog_summary.txt)
- [016-decode_pressure.txt](content/items/artifacts/016-decode_pressure.txt)
- [017-gate.txt](content/items/artifacts/017-gate.txt)
- [018-probe-stats.out](content/items/artifacts/018-probe-stats.out)
- [019-smoke.out](content/items/artifacts/019-smoke.out)
- [020-gate-dprefix-flag-lines.txt](content/items/artifacts/020-gate-dprefix-flag-lines.txt)
- [021-window_tput.txt](content/items/artifacts/021-window_tput.txt)
- [022-ttft_breakdown.txt](content/items/artifacts/022-ttft_breakdown.txt)
- [023-metrics-delta.json](content/items/artifacts/023-metrics-delta.json)
- [024-p4d4-a2-dprefix.sh](content/items/artifacts/024-p4d4-a2-dprefix.sh)
- [025-p4d4-a1-syncskip.sh](content/items/artifacts/025-p4d4-a1-syncskip.sh)
- [026-vpd_steplog.py](content/items/artifacts/026-vpd_steplog.py)
- [027-decode_pressure.py](content/items/artifacts/027-decode_pressure.py)
- [028-agentx_conc104.json](content/items/artifacts/028-agentx_conc104.json)
- [029-score.txt](content/items/artifacts/029-score.txt)
- [030-engine-config.env](content/items/artifacts/030-engine-config.env)
- [031-prefill_usage.txt](content/items/artifacts/031-prefill_usage.txt)
- [032-hit_timeline.txt](content/items/artifacts/032-hit_timeline.txt)
- [033-ideal_hit.txt](content/items/artifacts/033-ideal_hit.txt)
- [034-render_and_stages.txt](content/items/artifacts/034-render_and_stages.txt)
- [035-samples_summary.txt](content/items/artifacts/035-samples_summary.txt)
- [036-ttft_breakdown.txt](content/items/artifacts/036-ttft_breakdown.txt)
- [037-window_tput.txt](content/items/artifacts/037-window_tput.txt)
- [038-decode_pressure.txt](content/items/artifacts/038-decode_pressure.txt)
- [039-dp_balance.txt](content/items/artifacts/039-dp_balance.txt)
- [040-agentx_conc104.json](content/items/artifacts/040-agentx_conc104.json)
- [041-score.txt](content/items/artifacts/041-score.txt)
- [042-engine-config.env](content/items/artifacts/042-engine-config.env)
- [043-prefill_usage.txt](content/items/artifacts/043-prefill_usage.txt)
- [044-hit_timeline.txt](content/items/artifacts/044-hit_timeline.txt)
- [045-ideal_hit.txt](content/items/artifacts/045-ideal_hit.txt)
- [046-render_and_stages.txt](content/items/artifacts/046-render_and_stages.txt)
- [047-samples_summary.txt](content/items/artifacts/047-samples_summary.txt)
- [048-ttft_breakdown.txt](content/items/artifacts/048-ttft_breakdown.txt)
- [049-window_tput.txt](content/items/artifacts/049-window_tput.txt)
- [050-decode_pressure.txt](content/items/artifacts/050-decode_pressure.txt)
- [051-dp_balance.txt](content/items/artifacts/051-dp_balance.txt)
