# GLM-5.2 vLLM decode step-cost fit for request and context rank skew

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:load-balance` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:analysis` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/trace-analysis/README.md).

## Purpose

Estimate how request and context skew contribute to decode cost.

## Run and environment

GLM-5.2 vLLM P4D4 DP4 MI355X C104; actual instrumented step log summaries and DP rank fits at successive recipes, Nov 23–26. The AgentX timing used simulated acceptance 2.99.

Original run identities: `a2-dprefix`, `a3-dplb`, `a5-dplbkv`, `a42-B`.

## Results

The a3 FULL-step fit is 26.7 ms +0.74ms×busiest rank request count +3.9ms×context M. a2 route-balanced excess 2.95ms/step (request 2.46/context 0.49), a3 engine LB excess 1.86ms (request 1.02/context 0.83); request count improves while context skew worsens. After kernel changes a42 fit across 19,067 steps 27.5+0.592×requests+0.83×M context, so recompute weighting; W=14 became too context-heavy. Such observations feed several cause candidates, throughput causality not established by balance alone.

Comparison: Compare measured busiest rank cost against mean at same step, then compare coefficient fits after kernels change. Preserve step timestamp alignment and active shape. Avoid deriving new throughput gain from a43 invalid withdrawal run.

Validation: Actual source DP/step summary files and `vpd_steplog.py`, `dp_imbalance.py`; full raw original step CSV files not in the tree, so this is a reproducible method with retained measured summary and boundaries, no independent new fit replay claimed.

### Retained output and validation examples

- [001-steplog_summary.txt](content/items/artifacts/001-steplog_summary.txt)
- [002-dp_balance.txt](content/items/artifacts/002-dp_balance.txt)
- [003-decode_pressure.txt](content/items/artifacts/003-decode_pressure.txt)
- [004-summary.txt](content/items/artifacts/004-summary.txt)
- [005-steplog_summary.txt](content/items/artifacts/005-steplog_summary.txt)
- [006-dp_balance.txt](content/items/artifacts/006-dp_balance.txt)
- [007-decode_pressure.txt](content/items/artifacts/007-decode_pressure.txt)
- [008-summary.txt](content/items/artifacts/008-summary.txt)
- [009-steplog_summary.txt](content/items/artifacts/009-steplog_summary.txt)
- [010-dp_balance.txt](content/items/artifacts/010-dp_balance.txt)
- [011-decode_pressure.txt](content/items/artifacts/011-decode_pressure.txt)
- [012-summary.txt](content/items/artifacts/012-summary.txt)
- [013-config.txt](content/items/artifacts/013-config.txt)
- [014-steplog_summary.txt](content/items/artifacts/014-steplog_summary.txt)
- [015-dp_balance.txt](content/items/artifacts/015-dp_balance.txt)
- [016-dp_imbalance.txt](content/items/artifacts/016-dp_imbalance.txt)
- [017-decode_pressure.txt](content/items/artifacts/017-decode_pressure.txt)
- [018-summary.txt](content/items/artifacts/018-summary.txt)

## Reproduction

Fit FULL steps within each recipe, using the busiest rank’s request count and context in millions of tokens. Compare a2 and a3 component terms, then fit a42 anew.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [013-config.txt](content/items/artifacts/013-config.txt)
- [019-config.txt](content/items/artifacts/019-config.txt)
- [020-dp_imbalance.py](content/items/artifacts/020-dp_imbalance.py)
- [021-vpd_steplog.py](content/items/artifacts/021-vpd_steplog.py)
- [022-decode_gen_rate.py](content/items/artifacts/022-decode_gen_rate.py)
- [025-engine-config.env](content/items/artifacts/025-engine-config.env)
- [037-engine-config.env](content/items/artifacts/037-engine-config.env)
- [049-engine-config.env](content/items/artifacts/049-engine-config.env)
- [061-engine-config.env](content/items/artifacts/061-engine-config.env)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `${WIKI_PATH_001} 107730 matched FULL steps over 4 ranks; cost = 0.74 * reqs + 3.9 * c` | [016-dp_imbalance.txt](content/items/artifacts/016-dp_imbalance.txt) (line 1) |
| `WIKI_PATH_002` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_002} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0` | [025-engine-config.env](content/items/artifacts/025-engine-config.env) (line 8) |
| `WIKI_PATH_003` | `-a2-dprefix-m10cfg-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_003} IP=192.0.2.1 P_GEM=1 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [025-engine-config.env](content/items/artifacts/025-engine-config.env) (line 1) |

## Limitations

The context coefficient changed after kernel updates. The old W14 weight does not describe a42.

The raw per-step CSV is unavailable. The source retains per-run summaries and analysis scripts.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-steplog_summary.txt](content/items/artifacts/001-steplog_summary.txt)
- [002-dp_balance.txt](content/items/artifacts/002-dp_balance.txt)
- [003-decode_pressure.txt](content/items/artifacts/003-decode_pressure.txt)
- [004-summary.txt](content/items/artifacts/004-summary.txt)
- [005-steplog_summary.txt](content/items/artifacts/005-steplog_summary.txt)
- [006-dp_balance.txt](content/items/artifacts/006-dp_balance.txt)
- [007-decode_pressure.txt](content/items/artifacts/007-decode_pressure.txt)
- [008-summary.txt](content/items/artifacts/008-summary.txt)
- [009-steplog_summary.txt](content/items/artifacts/009-steplog_summary.txt)
- [010-dp_balance.txt](content/items/artifacts/010-dp_balance.txt)
- [011-decode_pressure.txt](content/items/artifacts/011-decode_pressure.txt)
- [012-summary.txt](content/items/artifacts/012-summary.txt)
- [013-config.txt](content/items/artifacts/013-config.txt)
- [014-steplog_summary.txt](content/items/artifacts/014-steplog_summary.txt)
- [015-dp_balance.txt](content/items/artifacts/015-dp_balance.txt)
- [016-dp_imbalance.txt](content/items/artifacts/016-dp_imbalance.txt)
- [017-decode_pressure.txt](content/items/artifacts/017-decode_pressure.txt)
- [018-summary.txt](content/items/artifacts/018-summary.txt)
- [019-config.txt](content/items/artifacts/019-config.txt)
- [020-dp_imbalance.py](content/items/artifacts/020-dp_imbalance.py)
- [021-vpd_steplog.py](content/items/artifacts/021-vpd_steplog.py)
- [022-decode_gen_rate.py](content/items/artifacts/022-decode_gen_rate.py)
- [023-agentx_conc104.json](content/items/artifacts/023-agentx_conc104.json)
- [024-score.txt](content/items/artifacts/024-score.txt)
- [025-engine-config.env](content/items/artifacts/025-engine-config.env)
- [026-prefill_usage.txt](content/items/artifacts/026-prefill_usage.txt)
- [027-hit_timeline.txt](content/items/artifacts/027-hit_timeline.txt)
- [028-ideal_hit.txt](content/items/artifacts/028-ideal_hit.txt)
- [029-render_and_stages.txt](content/items/artifacts/029-render_and_stages.txt)
- [030-samples_summary.txt](content/items/artifacts/030-samples_summary.txt)
- [031-ttft_breakdown.txt](content/items/artifacts/031-ttft_breakdown.txt)
- [032-window_tput.txt](content/items/artifacts/032-window_tput.txt)
- [033-decode_pressure.txt](content/items/artifacts/033-decode_pressure.txt)
- [034-dp_balance.txt](content/items/artifacts/034-dp_balance.txt)
- [035-agentx_conc104.json](content/items/artifacts/035-agentx_conc104.json)
- [036-score.txt](content/items/artifacts/036-score.txt)
- [037-engine-config.env](content/items/artifacts/037-engine-config.env)
- [038-prefill_usage.txt](content/items/artifacts/038-prefill_usage.txt)
- [039-hit_timeline.txt](content/items/artifacts/039-hit_timeline.txt)
- [040-ideal_hit.txt](content/items/artifacts/040-ideal_hit.txt)
- [041-render_and_stages.txt](content/items/artifacts/041-render_and_stages.txt)
- [042-samples_summary.txt](content/items/artifacts/042-samples_summary.txt)
- [043-ttft_breakdown.txt](content/items/artifacts/043-ttft_breakdown.txt)
- [044-window_tput.txt](content/items/artifacts/044-window_tput.txt)
- [045-decode_pressure.txt](content/items/artifacts/045-decode_pressure.txt)
- [046-dp_balance.txt](content/items/artifacts/046-dp_balance.txt)
- [047-agentx_conc104.json](content/items/artifacts/047-agentx_conc104.json)
- [048-score.txt](content/items/artifacts/048-score.txt)
- [049-engine-config.env](content/items/artifacts/049-engine-config.env)
- [050-prefill_usage.txt](content/items/artifacts/050-prefill_usage.txt)
- [051-hit_timeline.txt](content/items/artifacts/051-hit_timeline.txt)
- [052-ideal_hit.txt](content/items/artifacts/052-ideal_hit.txt)
- [053-render_and_stages.txt](content/items/artifacts/053-render_and_stages.txt)
- [054-samples_summary.txt](content/items/artifacts/054-samples_summary.txt)
- [055-ttft_breakdown.txt](content/items/artifacts/055-ttft_breakdown.txt)
- [056-window_tput.txt](content/items/artifacts/056-window_tput.txt)
- [057-decode_pressure.txt](content/items/artifacts/057-decode_pressure.txt)
- [058-dp_balance.txt](content/items/artifacts/058-dp_balance.txt)
- [059-agentx_conc104.json](content/items/artifacts/059-agentx_conc104.json)
- [060-score.txt](content/items/artifacts/060-score.txt)
- [061-engine-config.env](content/items/artifacts/061-engine-config.env)
- [062-prefill_usage.txt](content/items/artifacts/062-prefill_usage.txt)
- [063-hit_timeline.txt](content/items/artifacts/063-hit_timeline.txt)
- [064-ideal_hit.txt](content/items/artifacts/064-ideal_hit.txt)
- [065-render_and_stages.txt](content/items/artifacts/065-render_and_stages.txt)
- [066-samples_summary.txt](content/items/artifacts/066-samples_summary.txt)
- [067-ttft_breakdown.txt](content/items/artifacts/067-ttft_breakdown.txt)
- [068-window_tput.txt](content/items/artifacts/068-window_tput.txt)
- [069-decode_pressure.txt](content/items/artifacts/069-decode_pressure.txt)
- [070-dp_balance.txt](content/items/artifacts/070-dp_balance.txt)
- [071-README.md](content/items/artifacts/071-README.md)
