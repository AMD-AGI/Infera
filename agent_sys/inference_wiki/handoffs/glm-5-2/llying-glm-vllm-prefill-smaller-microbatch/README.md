# GLM-5.2 vLLM prefill smaller microbatch

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:scheduling` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:e2e` `method:pp` `method:sweep` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 vLLM v0.34 MI355X PP4 pipeline prefill/P4D4 C104, Nov24. Target is measured prefill small-batch pipeline duration, not a strong throughput claim.

Original run identities: `a19-A`, `a20-B`, `a25-B`, `a37-A1`.

## Results

Original a20 same-node P batching 8192 to 4096 reduced prefill processing/pipeline mean from 0.82 to 0.58 s; the observed whole-run 0.79% delta is within local single-run variability. The exact P4096 setting was retained in the independently qualified a37/a49 combined stack. Scope: measured pipeline/service-time component.

Comparison: a20 one scheduler knob vs same-node a19-A a8 config. Later a25/A37 same chunk size with threshold2048 and actual quality gate (different combined config; disclose this).

Validation: No independent a20-only full gate. The exact P4096 chunk size was used in actual subsequent a25-S shadow/gate and a37 A1 full1319 GSM8K1273, needle32/32, filler31/32; a49/C1 full evaluation used same chunk. This is a scheduling-only knob, validated in final combined configuration. Qualify measured P-pipeline component and actual adopted config; do not claim exact standalone quality test.

### Retained output and validation examples

- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-summary.txt](content/items/artifacts/003-summary.txt)
- [004-health.txt](content/items/artifacts/004-health.txt)
- [005-ttft_analyze.txt](content/items/artifacts/005-ttft_analyze.txt)
- [006-ttft_breakdown.txt](content/items/artifacts/006-ttft_breakdown.txt)
- [007-steplog_summary.txt](content/items/artifacts/007-steplog_summary.txt)
- [008-config.txt](content/items/artifacts/008-config.txt)
- [009-score.txt](content/items/artifacts/009-score.txt)
- [010-summary.txt](content/items/artifacts/010-summary.txt)
- [011-health.txt](content/items/artifacts/011-health.txt)
- [012-ttft_analyze.txt](content/items/artifacts/012-ttft_analyze.txt)
- [013-ttft_breakdown.txt](content/items/artifacts/013-ttft_breakdown.txt)
- [014-steplog_summary.txt](content/items/artifacts/014-steplog_summary.txt)
- [015-score-a20-B.env](content/items/artifacts/015-score-a20-B.env)
- [016-config.txt](content/items/artifacts/016-config.txt)
- [017-score.txt](content/items/artifacts/017-score.txt)
- [018-summary.txt](content/items/artifacts/018-summary.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-config.txt](content/items/artifacts/001-config.txt)
- [008-config.txt](content/items/artifacts/008-config.txt)
- [015-score-a20-B.env](content/items/artifacts/015-score-a20-B.env)
- [016-config.txt](content/items/artifacts/016-config.txt)
- [023-score-a25-B.env](content/items/artifacts/023-score-a25-B.env)
- [024-config.txt](content/items/artifacts/024-config.txt)
- [028-score-a20-B.env](content/items/artifacts/028-score-a20-B.env)
- [029-score-a25-B.env](content/items/artifacts/029-score-a25-B.env)
- [030-ttft_analyze.py](content/items/artifacts/030-ttft_analyze.py)
- [033-engine-config.env](content/items/artifacts/033-engine-config.env)
- [045-engine-config.env](content/items/artifacts/045-engine-config.env)
- [057-engine-config.env](content/items/artifacts/057-engine-config.env)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_001} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0 --` | [033-engine-config.env](content/items/artifacts/033-engine-config.env) (line 8) |
| `WIKI_PATH_002` | `2048-dplbkv14-gemm-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_002} IP=192.0.2.1 P_GEM=1 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [033-engine-config.env](content/items/artifacts/033-engine-config.env) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- a20 direct independent quality gate missing; subsequent exact P4096 cap in combined a37/A1 validated. Actual run data, parameter and measured latency decomposition retained.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-summary.txt](content/items/artifacts/003-summary.txt)
- [004-health.txt](content/items/artifacts/004-health.txt)
- [005-ttft_analyze.txt](content/items/artifacts/005-ttft_analyze.txt)
- [006-ttft_breakdown.txt](content/items/artifacts/006-ttft_breakdown.txt)
- [007-steplog_summary.txt](content/items/artifacts/007-steplog_summary.txt)
- [008-config.txt](content/items/artifacts/008-config.txt)
- [009-score.txt](content/items/artifacts/009-score.txt)
- [010-summary.txt](content/items/artifacts/010-summary.txt)
- [011-health.txt](content/items/artifacts/011-health.txt)
- [012-ttft_analyze.txt](content/items/artifacts/012-ttft_analyze.txt)
- [013-ttft_breakdown.txt](content/items/artifacts/013-ttft_breakdown.txt)
- [014-steplog_summary.txt](content/items/artifacts/014-steplog_summary.txt)
- [015-score-a20-B.env](content/items/artifacts/015-score-a20-B.env)
- [016-config.txt](content/items/artifacts/016-config.txt)
- [017-score.txt](content/items/artifacts/017-score.txt)
- [018-summary.txt](content/items/artifacts/018-summary.txt)
- [019-health.txt](content/items/artifacts/019-health.txt)
- [020-ttft_analyze.txt](content/items/artifacts/020-ttft_analyze.txt)
- [021-ttft_breakdown.txt](content/items/artifacts/021-ttft_breakdown.txt)
- [022-steplog_summary.txt](content/items/artifacts/022-steplog_summary.txt)
- [023-score-a25-B.env](content/items/artifacts/023-score-a25-B.env)
- [024-config.txt](content/items/artifacts/024-config.txt)
- [025-gate.txt](content/items/artifacts/025-gate.txt)
- [026-probe-stats.out](content/items/artifacts/026-probe-stats.out)
- [027-longctx.out](content/items/artifacts/027-longctx.out)
- [028-score-a20-B.env](content/items/artifacts/028-score-a20-B.env)
- [029-score-a25-B.env](content/items/artifacts/029-score-a25-B.env)
- [030-ttft_analyze.py](content/items/artifacts/030-ttft_analyze.py)
- [031-agentx_conc104.json](content/items/artifacts/031-agentx_conc104.json)
- [032-score.txt](content/items/artifacts/032-score.txt)
- [033-engine-config.env](content/items/artifacts/033-engine-config.env)
- [034-prefill_usage.txt](content/items/artifacts/034-prefill_usage.txt)
- [035-hit_timeline.txt](content/items/artifacts/035-hit_timeline.txt)
- [036-ideal_hit.txt](content/items/artifacts/036-ideal_hit.txt)
- [037-render_and_stages.txt](content/items/artifacts/037-render_and_stages.txt)
- [038-samples_summary.txt](content/items/artifacts/038-samples_summary.txt)
- [039-ttft_breakdown.txt](content/items/artifacts/039-ttft_breakdown.txt)
- [040-window_tput.txt](content/items/artifacts/040-window_tput.txt)
- [041-decode_pressure.txt](content/items/artifacts/041-decode_pressure.txt)
- [042-dp_balance.txt](content/items/artifacts/042-dp_balance.txt)
- [043-agentx_conc104.json](content/items/artifacts/043-agentx_conc104.json)
- [044-score.txt](content/items/artifacts/044-score.txt)
- [045-engine-config.env](content/items/artifacts/045-engine-config.env)
- [046-prefill_usage.txt](content/items/artifacts/046-prefill_usage.txt)
- [047-hit_timeline.txt](content/items/artifacts/047-hit_timeline.txt)
- [048-ideal_hit.txt](content/items/artifacts/048-ideal_hit.txt)
- [049-render_and_stages.txt](content/items/artifacts/049-render_and_stages.txt)
- [050-samples_summary.txt](content/items/artifacts/050-samples_summary.txt)
- [051-ttft_breakdown.txt](content/items/artifacts/051-ttft_breakdown.txt)
- [052-window_tput.txt](content/items/artifacts/052-window_tput.txt)
- [053-decode_pressure.txt](content/items/artifacts/053-decode_pressure.txt)
- [054-dp_balance.txt](content/items/artifacts/054-dp_balance.txt)
- [055-agentx_conc104.json](content/items/artifacts/055-agentx_conc104.json)
- [056-score.txt](content/items/artifacts/056-score.txt)
- [057-engine-config.env](content/items/artifacts/057-engine-config.env)
- [058-prefill_usage.txt](content/items/artifacts/058-prefill_usage.txt)
- [059-hit_timeline.txt](content/items/artifacts/059-hit_timeline.txt)
- [060-ideal_hit.txt](content/items/artifacts/060-ideal_hit.txt)
- [061-render_and_stages.txt](content/items/artifacts/061-render_and_stages.txt)
- [062-samples_summary.txt](content/items/artifacts/062-samples_summary.txt)
- [063-ttft_breakdown.txt](content/items/artifacts/063-ttft_breakdown.txt)
- [064-window_tput.txt](content/items/artifacts/064-window_tput.txt)
- [065-decode_pressure.txt](content/items/artifacts/065-decode_pressure.txt)
- [066-dp_balance.txt](content/items/artifacts/066-dp_balance.txt)
