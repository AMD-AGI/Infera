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

- [glm-vllm-engine-dp-rank-selection/005-steplog_summary.txt](../glm-vllm-engine-dp-rank-selection/content/items/artifacts/005-steplog_summary.txt)
- [002-dp_balance.txt](content/items/artifacts/002-dp_balance.txt)
- [glm-vllm-decode-prefix-cache-preemption/016-decode_pressure.txt](../glm-vllm-decode-prefix-cache-preemption/content/items/artifacts/016-decode_pressure.txt)
- [glm-vllm-engine-dp-rank-selection/004-score.txt](../glm-vllm-engine-dp-rank-selection/content/items/artifacts/004-score.txt)
- [glm-vllm-decode-kv-weighted-engine-lb/008-steplog_summary.txt](../glm-vllm-decode-kv-weighted-engine-lb/content/items/artifacts/008-steplog_summary.txt)
- [006-dp_balance.txt](content/items/artifacts/006-dp_balance.txt)
- [007-decode_pressure.txt](content/items/artifacts/007-decode_pressure.txt)
- [glm-vllm-decode-kv-weighted-engine-lb/007-score.txt](../glm-vllm-decode-kv-weighted-engine-lb/content/items/artifacts/007-score.txt)
- [glm-vllm-decode-kv-weighted-engine-lb/014-steplog_summary.txt](../glm-vllm-decode-kv-weighted-engine-lb/content/items/artifacts/014-steplog_summary.txt)
- [glm-vllm-activation-cap-2048/035-dp_balance.txt](../glm-vllm-activation-cap-2048/content/items/artifacts/035-dp_balance.txt)
- [glm-vllm-mxfp4-dispatch-historical-a7/035-decode_pressure.txt](../glm-vllm-mxfp4-dispatch-historical-a7/content/items/artifacts/035-decode_pressure.txt)
- [glm-vllm-decode-kv-weighted-engine-lb/011-score.txt](../glm-vllm-decode-kv-weighted-engine-lb/content/items/artifacts/011-score.txt)
- [glm-vllm-activation-cap-2048/001-config.txt](../glm-vllm-activation-cap-2048/content/items/artifacts/001-config.txt)
- [014-steplog_summary.txt](content/items/artifacts/014-steplog_summary.txt)
- [015-dp_balance.txt](content/items/artifacts/015-dp_balance.txt)
- [016-dp_imbalance.txt](content/items/artifacts/016-dp_imbalance.txt)
- [017-decode_pressure.txt](content/items/artifacts/017-decode_pressure.txt)
- [018-summary.txt](content/items/artifacts/018-summary.txt)

## Reproduction

Fit FULL steps within each recipe, using the busiest rank’s request count and context in millions of tokens. Compare a2 and a3 component terms, then fit a42 anew.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [glm-vllm-activation-cap-2048/001-config.txt](../glm-vllm-activation-cap-2048/content/items/artifacts/001-config.txt)
- [019-config.txt](content/items/artifacts/019-config.txt)
- [glm-vllm-engine-dp-rank-selection/012-dp_imbalance.py](../glm-vllm-engine-dp-rank-selection/content/items/artifacts/012-dp_imbalance.py)
- [glm-vllm-decode-prefix-cache-preemption/026-vpd_steplog.py](../glm-vllm-decode-prefix-cache-preemption/content/items/artifacts/026-vpd_steplog.py)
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
| `WIKI_PATH_003` | `-a2-dprefix-m10cfg-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_003} IP=192.0.2.1 P_GEM=1 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [025-engine-config.env](content/items/artifacts/025-engine-config.env) (line 1); engine image and INFERA_SRC: [rebuild notes](../glm-vllm-gem-vmm-device-copy/content/items/code/README.md) |

## Limitations

The context coefficient changed after kernel updates. The old W14 weight does not describe a42.

The raw per-step CSV is unavailable. The source retains per-run summaries and analysis scripts.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [glm-vllm-engine-dp-rank-selection/005-steplog_summary.txt](../glm-vllm-engine-dp-rank-selection/content/items/artifacts/005-steplog_summary.txt)
- [002-dp_balance.txt](content/items/artifacts/002-dp_balance.txt)
- [glm-vllm-decode-prefix-cache-preemption/016-decode_pressure.txt](../glm-vllm-decode-prefix-cache-preemption/content/items/artifacts/016-decode_pressure.txt)
- [glm-vllm-engine-dp-rank-selection/004-score.txt](../glm-vllm-engine-dp-rank-selection/content/items/artifacts/004-score.txt)
- [glm-vllm-decode-kv-weighted-engine-lb/008-steplog_summary.txt](../glm-vllm-decode-kv-weighted-engine-lb/content/items/artifacts/008-steplog_summary.txt)
- [006-dp_balance.txt](content/items/artifacts/006-dp_balance.txt)
- [007-decode_pressure.txt](content/items/artifacts/007-decode_pressure.txt)
- [glm-vllm-decode-kv-weighted-engine-lb/007-score.txt](../glm-vllm-decode-kv-weighted-engine-lb/content/items/artifacts/007-score.txt)
- [glm-vllm-decode-kv-weighted-engine-lb/014-steplog_summary.txt](../glm-vllm-decode-kv-weighted-engine-lb/content/items/artifacts/014-steplog_summary.txt)
- [glm-vllm-activation-cap-2048/035-dp_balance.txt](../glm-vllm-activation-cap-2048/content/items/artifacts/035-dp_balance.txt)
- [glm-vllm-mxfp4-dispatch-historical-a7/035-decode_pressure.txt](../glm-vllm-mxfp4-dispatch-historical-a7/content/items/artifacts/035-decode_pressure.txt)
- [glm-vllm-decode-kv-weighted-engine-lb/011-score.txt](../glm-vllm-decode-kv-weighted-engine-lb/content/items/artifacts/011-score.txt)
- [glm-vllm-activation-cap-2048/001-config.txt](../glm-vllm-activation-cap-2048/content/items/artifacts/001-config.txt)
- [014-steplog_summary.txt](content/items/artifacts/014-steplog_summary.txt)
- [015-dp_balance.txt](content/items/artifacts/015-dp_balance.txt)
- [016-dp_imbalance.txt](content/items/artifacts/016-dp_imbalance.txt)
- [017-decode_pressure.txt](content/items/artifacts/017-decode_pressure.txt)
- [018-summary.txt](content/items/artifacts/018-summary.txt)
- [019-config.txt](content/items/artifacts/019-config.txt)
- [glm-vllm-engine-dp-rank-selection/012-dp_imbalance.py](../glm-vllm-engine-dp-rank-selection/content/items/artifacts/012-dp_imbalance.py)
- [glm-vllm-decode-prefix-cache-preemption/026-vpd_steplog.py](../glm-vllm-decode-prefix-cache-preemption/content/items/artifacts/026-vpd_steplog.py)
- [022-decode_gen_rate.py](content/items/artifacts/022-decode_gen_rate.py)
- [023-agentx_conc104.json](content/items/artifacts/023-agentx_conc104.json)
- [025-engine-config.env](content/items/artifacts/025-engine-config.env)
- [glm-vllm-decode-prefix-cache-preemption/043-prefill_usage.txt](../glm-vllm-decode-prefix-cache-preemption/content/items/artifacts/043-prefill_usage.txt)
- [glm-vllm-decode-prefix-cache-preemption/044-hit_timeline.txt](../glm-vllm-decode-prefix-cache-preemption/content/items/artifacts/044-hit_timeline.txt)
- [glm-vllm-decode-prefix-cache-preemption/045-ideal_hit.txt](../glm-vllm-decode-prefix-cache-preemption/content/items/artifacts/045-ideal_hit.txt)
- [glm-vllm-engine-dp-rank-selection/006-samples_summary.txt](../glm-vllm-engine-dp-rank-selection/content/items/artifacts/006-samples_summary.txt)
- [glm-vllm-decode-prefix-cache-preemption/022-ttft_breakdown.txt](../glm-vllm-decode-prefix-cache-preemption/content/items/artifacts/022-ttft_breakdown.txt)
- [035-agentx_conc104.json](content/items/artifacts/035-agentx_conc104.json)
- [037-engine-config.env](content/items/artifacts/037-engine-config.env)
- [039-hit_timeline.txt](content/items/artifacts/039-hit_timeline.txt)
- [040-ideal_hit.txt](content/items/artifacts/040-ideal_hit.txt)
- [glm-vllm-engine-dp-rank-selection/011-samples_summary.txt](../glm-vllm-engine-dp-rank-selection/content/items/artifacts/011-samples_summary.txt)
- [047-agentx_conc104.json](content/items/artifacts/047-agentx_conc104.json)
- [049-engine-config.env](content/items/artifacts/049-engine-config.env)
- [051-hit_timeline.txt](content/items/artifacts/051-hit_timeline.txt)
- [052-ideal_hit.txt](content/items/artifacts/052-ideal_hit.txt)
- [059-agentx_conc104.json](content/items/artifacts/059-agentx_conc104.json)
- [061-engine-config.env](content/items/artifacts/061-engine-config.env)
- [glm-vllm-mxfp4-dispatch-historical-a7/029-hit_timeline.txt](../glm-vllm-mxfp4-dispatch-historical-a7/content/items/artifacts/029-hit_timeline.txt)
- [glm-vllm-mxfp4-dispatch-historical-a7/030-ideal_hit.txt](../glm-vllm-mxfp4-dispatch-historical-a7/content/items/artifacts/030-ideal_hit.txt)
- [glm-vllm-decode-kv-weighted-engine-lb/013-samples_summary.txt](../glm-vllm-decode-kv-weighted-engine-lb/content/items/artifacts/013-samples_summary.txt)
- [glm-vllm-activation-cap-2048/007-window_tput.txt](../glm-vllm-activation-cap-2048/content/items/artifacts/007-window_tput.txt)
- [071-README.md](content/items/artifacts/071-README.md)
