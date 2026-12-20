# GLM-5.2 vLLM prefill long token threshold

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:scheduling` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:e2e` `method:sweep` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 vLLM v0.34.0 MI355X PP4 prefill, P4D4 C104 AgentX 3600 s Nov 24, 2026. One scheduler-only changed parameter.

Original run identities: `a19-A`, `a19-B`.

## Results

Same-node a19 A (a8) 53,610→B 54,449 total tok/s/GPU (+1.57%), prefill queue 1.15→0.70 s, client TTFT mean −0.54 s, p99 28.8→17.0 s. Uncached ≥64k requests (110, about 0.9%) took 7.9→9.3 s in prefill.

Comparison: Exact same-node pair on a8 base, `--long-prefill-token-threshold 4096` in B only. Historical matched-load analysis with unchanged model computation.

Validation: Already admitted source-qualified experiment. Both score/health/config snapshots retained. Scheduler-only change, a8 incumbent retains prior validated gate; no new direct a19 model-eval record in this pair.

### Retained output and validation examples

- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-summary.txt](content/items/artifacts/003-summary.txt)
- [004-health.txt](content/items/artifacts/004-health.txt)
- [005-ttft_analyze.txt](content/items/artifacts/005-ttft_analyze.txt)
- [006-steplog_summary.txt](content/items/artifacts/006-steplog_summary.txt)
- [007-samples_summary.txt](content/items/artifacts/007-samples_summary.txt)
- [008-score-a19-A.env](content/items/artifacts/008-score-a19-A.env)
- [009-window_tput.txt](content/items/artifacts/009-window_tput.txt)
- [010-config.txt](content/items/artifacts/010-config.txt)
- [011-score.txt](content/items/artifacts/011-score.txt)
- [012-summary.txt](content/items/artifacts/012-summary.txt)
- [013-health.txt](content/items/artifacts/013-health.txt)
- [014-ttft_analyze.txt](content/items/artifacts/014-ttft_analyze.txt)
- [015-steplog_summary.txt](content/items/artifacts/015-steplog_summary.txt)
- [016-samples_summary.txt](content/items/artifacts/016-samples_summary.txt)
- [017-score-a19-B.env](content/items/artifacts/017-score-a19-B.env)
- [018-window_tput.txt](content/items/artifacts/018-window_tput.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-config.txt](content/items/artifacts/001-config.txt)
- [008-score-a19-A.env](content/items/artifacts/008-score-a19-A.env)
- [010-config.txt](content/items/artifacts/010-config.txt)
- [017-score-a19-B.env](content/items/artifacts/017-score-a19-B.env)
- [019-score-a19-A.env](content/items/artifacts/019-score-a19-A.env)
- [020-score-a19-B.env](content/items/artifacts/020-score-a19-B.env)
- [021-ttft_analyze.py](content/items/artifacts/021-ttft_analyze.py)
- [024-engine-config.env](content/items/artifacts/024-engine-config.env)
- [036-engine-config.env](content/items/artifacts/036-engine-config.env)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_001} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0 --` | [024-engine-config.env](content/items/artifacts/024-engine-config.env) (line 8) |
| `WIKI_PATH_002` | `2048-dplbkv14-gemm-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_002} IP=192.0.2.1 P_GEM=1 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [024-engine-config.env](content/items/artifacts/024-engine-config.env) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- No raw per-request data or a separate A/B model-quality gate; exact configs, measured scores, health and latency-bucket outputs retained.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-summary.txt](content/items/artifacts/003-summary.txt)
- [004-health.txt](content/items/artifacts/004-health.txt)
- [005-ttft_analyze.txt](content/items/artifacts/005-ttft_analyze.txt)
- [006-steplog_summary.txt](content/items/artifacts/006-steplog_summary.txt)
- [007-samples_summary.txt](content/items/artifacts/007-samples_summary.txt)
- [008-score-a19-A.env](content/items/artifacts/008-score-a19-A.env)
- [009-window_tput.txt](content/items/artifacts/009-window_tput.txt)
- [010-config.txt](content/items/artifacts/010-config.txt)
- [011-score.txt](content/items/artifacts/011-score.txt)
- [012-summary.txt](content/items/artifacts/012-summary.txt)
- [013-health.txt](content/items/artifacts/013-health.txt)
- [014-ttft_analyze.txt](content/items/artifacts/014-ttft_analyze.txt)
- [015-steplog_summary.txt](content/items/artifacts/015-steplog_summary.txt)
- [016-samples_summary.txt](content/items/artifacts/016-samples_summary.txt)
- [017-score-a19-B.env](content/items/artifacts/017-score-a19-B.env)
- [018-window_tput.txt](content/items/artifacts/018-window_tput.txt)
- [019-score-a19-A.env](content/items/artifacts/019-score-a19-A.env)
- [020-score-a19-B.env](content/items/artifacts/020-score-a19-B.env)
- [021-ttft_analyze.py](content/items/artifacts/021-ttft_analyze.py)
- [022-agentx_conc104.json](content/items/artifacts/022-agentx_conc104.json)
- [023-score.txt](content/items/artifacts/023-score.txt)
- [024-engine-config.env](content/items/artifacts/024-engine-config.env)
- [025-prefill_usage.txt](content/items/artifacts/025-prefill_usage.txt)
- [026-hit_timeline.txt](content/items/artifacts/026-hit_timeline.txt)
- [027-ideal_hit.txt](content/items/artifacts/027-ideal_hit.txt)
- [028-render_and_stages.txt](content/items/artifacts/028-render_and_stages.txt)
- [029-samples_summary.txt](content/items/artifacts/029-samples_summary.txt)
- [030-ttft_breakdown.txt](content/items/artifacts/030-ttft_breakdown.txt)
- [031-window_tput.txt](content/items/artifacts/031-window_tput.txt)
- [032-decode_pressure.txt](content/items/artifacts/032-decode_pressure.txt)
- [033-dp_balance.txt](content/items/artifacts/033-dp_balance.txt)
- [034-agentx_conc104.json](content/items/artifacts/034-agentx_conc104.json)
- [035-score.txt](content/items/artifacts/035-score.txt)
- [036-engine-config.env](content/items/artifacts/036-engine-config.env)
- [037-prefill_usage.txt](content/items/artifacts/037-prefill_usage.txt)
- [038-hit_timeline.txt](content/items/artifacts/038-hit_timeline.txt)
- [039-ideal_hit.txt](content/items/artifacts/039-ideal_hit.txt)
- [040-render_and_stages.txt](content/items/artifacts/040-render_and_stages.txt)
- [041-samples_summary.txt](content/items/artifacts/041-samples_summary.txt)
- [042-ttft_breakdown.txt](content/items/artifacts/042-ttft_breakdown.txt)
- [043-window_tput.txt](content/items/artifacts/043-window_tput.txt)
- [044-decode_pressure.txt](content/items/artifacts/044-decode_pressure.txt)
- [045-dp_balance.txt](content/items/artifacts/045-dp_balance.txt)
