# GLM-5.2 vLLM smaller prefill batch and PP pipeline residence

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:scheduling` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `method:pp` `method:sweep` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Measure pipeline residence when reducing prefill batch tokens.

## Run and environment

GLM-5.2 vLLM v0.34 MI355X PP4 pipeline prefill/P4D4 C104, Nov 24. Target is measured prefill small-batch pipeline duration, not a strong throughput claim. The AgentX timing used simulated acceptance 2.99. The base m10/a-series stack ran a 1.9 TB (1.73 TiB) prefill CPU KV tier, above the later-identified InferenceX per-role cap of about 1.47 TiB for the 4-GPU prefill; absolute scores and prefill-side deltas are not validated under that cap.

Original run identities: `a19-A`, `a20-B`, `a25-B`, `a37-A1`.

## Results

Original a20 same-node P batching 8192 to 4096 reduced prefill processing/pipeline mean from 0.82 to 0.58 s; the observed whole-run 0.79% delta is within local single-run variability. The exact P4096 setting was retained in the independently qualified a37/a49 combined stack. Scope: measured pipeline/service-time component.

Comparison: a20 one scheduler knob vs same-node a19-A a8 config. Later a25/A37 same chunk size with threshold 2048 and actual quality gate (different combined config; disclose this).

Validation: No independent a20-only full gate. The exact P4096 chunk size was used in actual subsequent a25-S shadow/gate and a37 A1 full 1319 GSM8K 1273, needle 32/32, filler 31/32; a49/C1 full evaluation used same chunk. This is a scheduling-only knob, validated in final combined configuration. Qualify measured P-pipeline component and actual adopted config; do not claim exact standalone quality test. The retained a37 gate file ends with `gate clean: no` because the source `scripts/gate_ok.py` reads only a 200-question probe count (`correct=N/200`, at least 190); this full 1319-question gate meets its other criteria: smoke 6/6, garbled 0, bad_start 1 (at most 1), acceptance 3.513 (at least 3.0).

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

Compare a19-A with a20 on the same node. Change the P cap from 8,192 to 4,096. Check the latency decomposition. Verify the retained 4,096 setting separately in a25 and a37.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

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
- [067-gate_ok.py](content/items/artifacts/067-gate_ok.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_001} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0` | [033-engine-config.env](content/items/artifacts/033-engine-config.env) (line 8) |
| `WIKI_PATH_002` | `2048-dplbkv14-gemm-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_002} IP=192.0.2.1 P_GEM=1 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [033-engine-config.env](content/items/artifacts/033-engine-config.env) (line 1) |

## Limitations

The later stacks also changed the threshold. A small aggregate score difference cannot isolate the pipeline change.

a20 direct independent quality gate missing; subsequent exact P4096 cap in combined a37/A1 validated. Actual run data, parameter and measured latency decomposition retained.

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
- [067-gate_ok.py](content/items/artifacts/067-gate_ok.py)
