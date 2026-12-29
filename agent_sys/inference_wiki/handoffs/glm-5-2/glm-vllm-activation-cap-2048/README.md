# GLM-5.2 vLLM decode batched-token cap 2048 and KV headroom

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:kv-cache` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Measure decode KV headroom recovered by a smaller activation reserve.

## Run and environment

GLM-5.2 vLLM v0.34 MI355X P4D4 DP4 C104, decode activation reserve, Nov 24. Scope direct capacity improvement; tested final a25/a37/a49 retain D2048. The a5 and a6 timing runs used simulated acceptance 2.99. The later C152 reference used 3.33. The base m10/a-series stack ran a 1.9 TB (1.73 TiB) prefill CPU KV tier, above the later-identified InferenceX per-role cap of about 1.47 TiB for the 4-GPU prefill; absolute scores and prefill-side deltas are not validated under that cap.

Original run identities: `a5`, `a6`, `a37-A1`, `a49-B`.

## Results

Original a5/a6 D batching 8192 to 2048 increased measured usable KV per rank from 2,955,712 to 3,141,120 tokens (+6.27%). The source reports 47% to 35% KV-full samples and an unchanged matched FULL-step time. The independent a37/a49 gate retained this cap. Scope: device capacity and workload headroom; single-run throughput variation does not establish an isolated speedup.

Comparison: a6 only caps D workspace on same a5 node/config. a37 A1 actual final configuration contains D2048 and independent full correctness; no direct a6 separate gate. The prior 1024 cap failure had an ambiguous cause and does not qualify 1024.

Validation: a37 actual A1 config retained D --max-num-batched-tokens 2048 and P4096; full GSM8K 1273/1319, needle 32/32, filler 31/32, gate acceptance 3.513, or 3.414 with runaway answers removed (`results/gate-accept/fit-1125-1900.txt`). The retained a37 gate file ends with `gate clean: no` because the source `scripts/gate_ok.py` reads only a 200-question probe count (`correct=N/200`, at least 190); this full 1319-question gate meets its other criteria: smoke 6/6, garbled 0, bad_start 1 (at most 1), acceptance 3.513 (at least 3.0). Later a49/C1 recipe with D2048 full eval. Capacity directly observed in a6 and exact tested final cap validated; scope quality to final matched knob.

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
- [048-lb-kv-active.txt](content/items/artifacts/048-lb-kv-active.txt)
- [049-fit-1125-1900.txt](content/items/artifacts/049-fit-1125-1900.txt)

## Reproduction

Hold C104 fixed and compare a5 and a6 with D batch-token caps of 8,192 and 2,048. Read capacity per rank and KV-full sample shares. Confirm the exact cap in a37 and a49.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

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
- [050-gate_ok.py](content/items/artifacts/050-gate_ok.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_001} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0` | [026-engine-config.env](content/items/artifacts/026-engine-config.env) (line 8) |
| `WIKI_PATH_002` | `4-dprefix-syncskip-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_002} IP=192.0.2.1 P_GEM=1 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [026-engine-config.env](content/items/artifacts/026-engine-config.env) (line 1) |

## Limitations

Later independent gates cover the adopted configuration. They do not isolate a6 as a throughput or model-quality test.

a6 no directly separate full model gate; exact cap later used in independently validated a37/a49 final config. Original a6 deployment and capacity result present.

The a5 control's 2,955,712 tokens per rank has no engine log line in the source results: a5's run script did not capture the KV size, a capture that a6's script added (`012-decode-kv-size.txt`). The value comes from the source comparison table, which matches the earlier m-series value at decode utilization 0.95. The retained `048-lb-kv-active.txt` shows a5's decode load balancer configured with that capacity; a6 kept the same setting, so it is configuration, not a measurement.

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
- [048-lb-kv-active.txt](content/items/artifacts/048-lb-kv-active.txt)
- [049-fit-1125-1900.txt](content/items/artifacts/049-fit-1125-1900.txt)
- [050-gate_ok.py](content/items/artifacts/050-gate_ok.py)
