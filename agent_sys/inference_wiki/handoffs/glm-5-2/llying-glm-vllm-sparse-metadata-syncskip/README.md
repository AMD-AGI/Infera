# GLM-5.2 vLLM sparse metadata syncskip

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:cpu` `bottleneck:kernel` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:sparse-mla` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 vLLM v0.34.0 ROCm P4D4 MI355X C104, Nov23 AgentX 3600 s; a0 instrumentation served diagnosis, simulated acceptance timing with independent gate.

Original run identities: `a0-instr`, `a1-syncskip`.

## Results

a0→a1 same-node 45,337→49,476 total tok/s/GPU (+9.1% single historical run including another host sync removal later on main). Decode GPU regular idle reduced 4–8 ms/step to about 0.15 ms/step, busy 99.7%.

Comparison: Same node, same workload/runtime; a0 diagnostic run had instrumentation and occasional trace perturbation. Scope the primary result to observed host-transfer synchronization elimination and combined historical overlay, not a precise isolated current-main gain.

Validation: a1 gate and syncskip build/runtime counter output committed; historical report says gate passed. Preserve actual gate result from retained `probe-stats.out` and `gate.txt`.

### Retained output and validation examples

- [001-once.sh](content/items/artifacts/001-once.sh)
- [002-summary.txt](content/items/artifacts/002-summary.txt)
- [003-score.txt](content/items/artifacts/003-score.txt)
- [004-trace-gaps.txt](content/items/artifacts/004-trace-gaps.txt)
- [005-steplog_summary.txt](content/items/artifacts/005-steplog_summary.txt)
- [006-window_tput.txt](content/items/artifacts/006-window_tput.txt)
- [007-once.sh](content/items/artifacts/007-once.sh)
- [008-summary.txt](content/items/artifacts/008-summary.txt)
- [009-score.txt](content/items/artifacts/009-score.txt)
- [010-gate.txt](content/items/artifacts/010-gate.txt)
- [011-probe-stats.out](content/items/artifacts/011-probe-stats.out)
- [012-syncskip-build-test.txt](content/items/artifacts/012-syncskip-build-test.txt)
- [013-syncskip-counter.txt](content/items/artifacts/013-syncskip-counter.txt)
- [014-gate-syncskip-counter.txt](content/items/artifacts/014-gate-syncskip-counter.txt)
- [015-trace-gaps.txt](content/items/artifacts/015-trace-gaps.txt)
- [016-steplog_summary.txt](content/items/artifacts/016-steplog_summary.txt)
- [017-window_tput.txt](content/items/artifacts/017-window_tput.txt)
- [019-vpd_steplog.py](content/items/artifacts/019-vpd_steplog.py)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-once.sh](content/items/artifacts/001-once.sh)
- [007-once.sh](content/items/artifacts/007-once.sh)
- [018-p4d4-a1-syncskip.sh](content/items/artifacts/018-p4d4-a1-syncskip.sh)
- [019-vpd_steplog.py](content/items/artifacts/019-vpd_steplog.py)
- [022-engine-config.env](content/items/artifacts/022-engine-config.env)
- [034-engine-config.env](content/items/artifacts/034-engine-config.env)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `R=${R:-${WIKI_PATH_001}}   # run_once.sbatch does not export R` | [001-once.sh](content/items/artifacts/001-once.sh) (line 10) |
| `WIKI_PATH_002` | `B=${WIKI_PATH_002}` | [001-once.sh](content/items/artifacts/001-once.sh) (line 12) |
| `WIKI_PATH_003` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_003} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0 --` | [022-engine-config.env](content/items/artifacts/022-engine-config.env) (line 8) |
| `WIKI_PATH_004` | `d4-a0-instr-m10cfg-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_004} IP=192.0.2.1 P_GEM=1 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [022-engine-config.env](content/items/artifacts/022-engine-config.env) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- Full raw GPU trace and isolated nightly A/B for #58710 alone missing; historical original run and gate snapshots retained.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-once.sh](content/items/artifacts/001-once.sh)
- [002-summary.txt](content/items/artifacts/002-summary.txt)
- [003-score.txt](content/items/artifacts/003-score.txt)
- [004-trace-gaps.txt](content/items/artifacts/004-trace-gaps.txt)
- [005-steplog_summary.txt](content/items/artifacts/005-steplog_summary.txt)
- [006-window_tput.txt](content/items/artifacts/006-window_tput.txt)
- [007-once.sh](content/items/artifacts/007-once.sh)
- [008-summary.txt](content/items/artifacts/008-summary.txt)
- [009-score.txt](content/items/artifacts/009-score.txt)
- [010-gate.txt](content/items/artifacts/010-gate.txt)
- [011-probe-stats.out](content/items/artifacts/011-probe-stats.out)
- [012-syncskip-build-test.txt](content/items/artifacts/012-syncskip-build-test.txt)
- [013-syncskip-counter.txt](content/items/artifacts/013-syncskip-counter.txt)
- [014-gate-syncskip-counter.txt](content/items/artifacts/014-gate-syncskip-counter.txt)
- [015-trace-gaps.txt](content/items/artifacts/015-trace-gaps.txt)
- [016-steplog_summary.txt](content/items/artifacts/016-steplog_summary.txt)
- [017-window_tput.txt](content/items/artifacts/017-window_tput.txt)
- [018-p4d4-a1-syncskip.sh](content/items/artifacts/018-p4d4-a1-syncskip.sh)
- [019-vpd_steplog.py](content/items/artifacts/019-vpd_steplog.py)
- [020-agentx_conc104.json](content/items/artifacts/020-agentx_conc104.json)
- [021-score.txt](content/items/artifacts/021-score.txt)
- [022-engine-config.env](content/items/artifacts/022-engine-config.env)
- [023-prefill_usage.txt](content/items/artifacts/023-prefill_usage.txt)
- [024-hit_timeline.txt](content/items/artifacts/024-hit_timeline.txt)
- [025-ideal_hit.txt](content/items/artifacts/025-ideal_hit.txt)
- [026-render_and_stages.txt](content/items/artifacts/026-render_and_stages.txt)
- [027-samples_summary.txt](content/items/artifacts/027-samples_summary.txt)
- [028-ttft_breakdown.txt](content/items/artifacts/028-ttft_breakdown.txt)
- [029-window_tput.txt](content/items/artifacts/029-window_tput.txt)
- [030-decode_pressure.txt](content/items/artifacts/030-decode_pressure.txt)
- [031-dp_balance.txt](content/items/artifacts/031-dp_balance.txt)
- [032-agentx_conc104.json](content/items/artifacts/032-agentx_conc104.json)
- [033-score.txt](content/items/artifacts/033-score.txt)
- [034-engine-config.env](content/items/artifacts/034-engine-config.env)
- [035-prefill_usage.txt](content/items/artifacts/035-prefill_usage.txt)
- [036-hit_timeline.txt](content/items/artifacts/036-hit_timeline.txt)
- [037-ideal_hit.txt](content/items/artifacts/037-ideal_hit.txt)
- [038-render_and_stages.txt](content/items/artifacts/038-render_and_stages.txt)
- [039-samples_summary.txt](content/items/artifacts/039-samples_summary.txt)
- [040-ttft_breakdown.txt](content/items/artifacts/040-ttft_breakdown.txt)
- [041-window_tput.txt](content/items/artifacts/041-window_tput.txt)
- [042-decode_pressure.txt](content/items/artifacts/042-decode_pressure.txt)
- [043-dp_balance.txt](content/items/artifacts/043-dp_balance.txt)
