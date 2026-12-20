# GLM-5.2 vLLM decode prefix cache preemption

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `bottleneck:scheduling` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:kv-cache` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 vLLM v0.34.0 ROCm MI355X P4D4 PP4/DP4, AgentX C104, 3600s, simulated acceptance score, tested Nov 23, 2026.

Original run identities: `a1-syncskip`, `a2-dprefix`.

## Results

Same-node a1→a2, both with sparse metadata sync-skip, 49,476→51,572 total tok/s/GPU (+4.24%). Excess decode recompute time 6.6%→0.2%; 17 preemptions recomputed about 11,000 tokens; FULL step p50 remains 48 ms; TTFT mean 4.60→4.10 s and p90 9.57→7.59 s.

Comparison: a2 adds decode prefix cache on the a1 syncskip configuration (same node); a0 is diagnostic context only. Full step timing held constant and benefit explained by recompute removal.

Validation: Gate 197/200 GSM8K probe, 32/32 needle + 31/32 long-context, real AL3.455; actual gate-dprefix flag lines, probe-stats, score and steplog retained.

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

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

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

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `R=${R:-${WIKI_PATH_001}}   # run_once.sbatch does not export R` | [001-once.sh](content/items/artifacts/001-once.sh) (line 6) |
| `WIKI_PATH_002` | `B=${WIKI_PATH_002}` | [001-once.sh](content/items/artifacts/001-once.sh) (line 8) |
| `WIKI_PATH_003` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_003} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0 --` | [030-engine-config.env](content/items/artifacts/030-engine-config.env) (line 8) |
| `WIKI_PATH_004` | `a1-syncskip-m10cfg-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_004} IP=192.0.2.1 P_GEM=1 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [030-engine-config.env](content/items/artifacts/030-engine-config.env) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- Raw step CSVs and full client records not retained in these directories; per-run historical step/score summaries and actual gate and launch snapshots retained.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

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
