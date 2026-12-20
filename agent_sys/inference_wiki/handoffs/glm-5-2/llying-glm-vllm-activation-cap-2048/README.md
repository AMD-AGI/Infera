# GLM-5.2 vLLM activation cap 2048

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:kv-cache` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 vLLM v0.34 MI355X P4D4 DP4 C104, decode activation reserve, Nov24. Scope direct capacity improvement; tested final a25/a37/a49 retain D2048.

Original run identities: `a5`, `a6`, `a37-A1`, `a49-B`.

## Results

Original a5/a6 D batching 8192 to 2048 increased measured usable KV per rank from 2,955,712 to 3,141,120 tokens (+6.27%). The source reports 47% to 35% KV-full samples and an unchanged matched FULL-step time. The independent a37/a49 gate retained this cap. Scope: device capacity and workload headroom; single-run throughput variation does not establish an isolated speedup.

Comparison: a6 only caps D workspace on same a5 node/config. a37 A1 actual final configuration contains D2048 and independent full correctness; no direct a6 separate gate. The prior1024 cap failure had an ambiguous cause and does not qualify 1024.

Validation: a37 actual A1 config retained D --max-num-batched-tokens 2048 and P4096; full GSM8K1273/1319, needle32/32, filler31/32, real AL3.414. Later a49/C1 recipe with D2048 full eval. Capacity directly observed in a6 and exact tested final cap validated; scope quality to final matched knob.

### Retained output and validation examples

- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-summary.txt](content/items/artifacts/003-summary.txt)
- [004-health.txt](content/items/artifacts/004-health.txt)
- [005-decode_pressure.txt](content/items/artifacts/005-decode_pressure.txt)
- [006-steplog_summary.txt](content/items/artifacts/006-steplog_summary.txt)
- [007-window_tput.txt](content/items/artifacts/007-window_tput.txt)
- [008-config.txt](content/items/artifacts/008-config.txt)
- [009-score.txt](content/items/artifacts/009-score.txt)
- [010-summary.txt](content/items/artifacts/010-summary.txt)
- [011-health.txt](content/items/artifacts/011-health.txt)
- [012-decode-kv-size.txt](content/items/artifacts/012-decode-kv-size.txt)
- [013-decode_pressure.txt](content/items/artifacts/013-decode_pressure.txt)
- [014-steplog_summary.txt](content/items/artifacts/014-steplog_summary.txt)
- [015-score-a6.env](content/items/artifacts/015-score-a6.env)
- [016-window_tput.txt](content/items/artifacts/016-window_tput.txt)
- [017-config.txt](content/items/artifacts/017-config.txt)
- [018-gate.txt](content/items/artifacts/018-gate.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-config.txt](content/items/artifacts/001-config.txt)
- [008-config.txt](content/items/artifacts/008-config.txt)
- [015-score-a6.env](content/items/artifacts/015-score-a6.env)
- [017-config.txt](content/items/artifacts/017-config.txt)
- [021-score-a37-A.env](content/items/artifacts/021-score-a37-A.env)
- [022-score-a6.env](content/items/artifacts/022-score-a6.env)
- [023-score-a37-A.env](content/items/artifacts/023-score-a37-A.env)
- [026-engine-config.env](content/items/artifacts/026-engine-config.env)
- [038-engine-config.env](content/items/artifacts/038-engine-config.env)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_001} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0 --` | [026-engine-config.env](content/items/artifacts/026-engine-config.env) (line 8) |
| `WIKI_PATH_002` | `4-dprefix-syncskip-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_002} IP=192.0.2.1 P_GEM=1 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [026-engine-config.env](content/items/artifacts/026-engine-config.env) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- a6 no directly separate full model gate; exact cap later used in independently validated a37/a49 final config. Original a6 deployment and capacity result present.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-summary.txt](content/items/artifacts/003-summary.txt)
- [004-health.txt](content/items/artifacts/004-health.txt)
- [005-decode_pressure.txt](content/items/artifacts/005-decode_pressure.txt)
- [006-steplog_summary.txt](content/items/artifacts/006-steplog_summary.txt)
- [007-window_tput.txt](content/items/artifacts/007-window_tput.txt)
- [008-config.txt](content/items/artifacts/008-config.txt)
- [009-score.txt](content/items/artifacts/009-score.txt)
- [010-summary.txt](content/items/artifacts/010-summary.txt)
- [011-health.txt](content/items/artifacts/011-health.txt)
- [012-decode-kv-size.txt](content/items/artifacts/012-decode-kv-size.txt)
- [013-decode_pressure.txt](content/items/artifacts/013-decode_pressure.txt)
- [014-steplog_summary.txt](content/items/artifacts/014-steplog_summary.txt)
- [015-score-a6.env](content/items/artifacts/015-score-a6.env)
- [016-window_tput.txt](content/items/artifacts/016-window_tput.txt)
- [017-config.txt](content/items/artifacts/017-config.txt)
- [018-gate.txt](content/items/artifacts/018-gate.txt)
- [019-probe-stats.out](content/items/artifacts/019-probe-stats.out)
- [020-longctx.out](content/items/artifacts/020-longctx.out)
- [021-score-a37-A.env](content/items/artifacts/021-score-a37-A.env)
- [022-score-a6.env](content/items/artifacts/022-score-a6.env)
- [023-score-a37-A.env](content/items/artifacts/023-score-a37-A.env)
- [024-agentx_conc104.json](content/items/artifacts/024-agentx_conc104.json)
- [025-score.txt](content/items/artifacts/025-score.txt)
- [026-engine-config.env](content/items/artifacts/026-engine-config.env)
- [027-prefill_usage.txt](content/items/artifacts/027-prefill_usage.txt)
- [028-hit_timeline.txt](content/items/artifacts/028-hit_timeline.txt)
- [029-ideal_hit.txt](content/items/artifacts/029-ideal_hit.txt)
- [030-render_and_stages.txt](content/items/artifacts/030-render_and_stages.txt)
- [031-samples_summary.txt](content/items/artifacts/031-samples_summary.txt)
- [032-ttft_breakdown.txt](content/items/artifacts/032-ttft_breakdown.txt)
- [033-window_tput.txt](content/items/artifacts/033-window_tput.txt)
- [034-decode_pressure.txt](content/items/artifacts/034-decode_pressure.txt)
- [035-dp_balance.txt](content/items/artifacts/035-dp_balance.txt)
- [036-agentx_conc104.json](content/items/artifacts/036-agentx_conc104.json)
- [037-score.txt](content/items/artifacts/037-score.txt)
- [038-engine-config.env](content/items/artifacts/038-engine-config.env)
- [039-prefill_usage.txt](content/items/artifacts/039-prefill_usage.txt)
- [040-hit_timeline.txt](content/items/artifacts/040-hit_timeline.txt)
- [041-ideal_hit.txt](content/items/artifacts/041-ideal_hit.txt)
- [042-render_and_stages.txt](content/items/artifacts/042-render_and_stages.txt)
- [043-samples_summary.txt](content/items/artifacts/043-samples_summary.txt)
- [044-ttft_breakdown.txt](content/items/artifacts/044-ttft_breakdown.txt)
- [045-window_tput.txt](content/items/artifacts/045-window_tput.txt)
- [046-decode_pressure.txt](content/items/artifacts/046-decode_pressure.txt)
- [047-dp_balance.txt](content/items/artifacts/047-dp_balance.txt)
