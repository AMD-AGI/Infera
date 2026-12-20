# GLM-5.2 vLLM composed threshold topk deployment

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `method:pp` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 vLLM v0.34 MI355X P4D4 C104, Nov24; accepted measured scheduler/compute combined configuration, simulated score and separate real gate.

Original run identities: `a19-A`, `a22-B`, `a25-B`, `a25-S`, `a37-A1`.

## Results

Actual a22 same-node composed config 56,004 vs a8 53,610 tok/s/GPU (+4.47%); includes long-threshold4096 and sorted Triton top-k. a25 combines prefill chunk4096, threshold2048 and existing top-k; observed56,342, later repeats average56,395 (+5.2% vs a8). Gate a25/S validates exact logits and final a37 baseline quality. This is an actual deployed successful stack and an example of interacting P/D bottlenecks, not one independent new route gain.

Comparison: Controlled a22 vs source a19/A (same node); a25 modifies chunk and threshold together. Attribution to each individual method measured elsewhere, retain bundle and interaction context.

Validation: Actual a22 gate and a25/S production shadow/needle/filler, real acceptance gate, later a37 full GSM8K same config. Source gate-fit explains original acceptance artifact. Preserve exact historical result and context.

### Retained output and validation examples

- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-summary.txt](content/items/artifacts/003-summary.txt)
- [004-health.txt](content/items/artifacts/004-health.txt)
- [005-ttft_analyze.txt](content/items/artifacts/005-ttft_analyze.txt)
- [006-steplog_summary.txt](content/items/artifacts/006-steplog_summary.txt)
- [007-config.txt](content/items/artifacts/007-config.txt)
- [008-score.txt](content/items/artifacts/008-score.txt)
- [009-summary.txt](content/items/artifacts/009-summary.txt)
- [010-health.txt](content/items/artifacts/010-health.txt)
- [011-gate.txt](content/items/artifacts/011-gate.txt)
- [012-probe-stats.out](content/items/artifacts/012-probe-stats.out)
- [013-longctx.out](content/items/artifacts/013-longctx.out)
- [014-ttft_analyze.txt](content/items/artifacts/014-ttft_analyze.txt)
- [015-steplog_summary.txt](content/items/artifacts/015-steplog_summary.txt)
- [016-score-a22-B.env](content/items/artifacts/016-score-a22-B.env)
- [017-config.txt](content/items/artifacts/017-config.txt)
- [018-score.txt](content/items/artifacts/018-score.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-config.txt](content/items/artifacts/001-config.txt)
- [007-config.txt](content/items/artifacts/007-config.txt)
- [016-score-a22-B.env](content/items/artifacts/016-score-a22-B.env)
- [017-config.txt](content/items/artifacts/017-config.txt)
- [023-score-a25-B.env](content/items/artifacts/023-score-a25-B.env)
- [024-config.txt](content/items/artifacts/024-config.txt)
- [029-score-a25-S.env](content/items/artifacts/029-score-a25-S.env)
- [030-config.txt](content/items/artifacts/030-config.txt)
- [034-score-a22-B.env](content/items/artifacts/034-score-a22-B.env)
- [035-score-a25-B.env](content/items/artifacts/035-score-a25-B.env)
- [036-p4d4-pair3.sh](content/items/artifacts/036-p4d4-pair3.sh)
- [039-engine-config.env](content/items/artifacts/039-engine-config.env)
- [051-engine-config.env](content/items/artifacts/051-engine-config.env)
- [063-engine-config.env](content/items/artifacts/063-engine-config.env)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `R=${R:-${WIKI_PATH_001}}   # run_once.sbatch does not export R` | [036-p4d4-pair3.sh](content/items/artifacts/036-p4d4-pair3.sh) (line 18) |
| `WIKI_PATH_002` | `B=${WIKI_PATH_002}` | [036-p4d4-pair3.sh](content/items/artifacts/036-p4d4-pair3.sh) (line 20) |
| `WIKI_PATH_003` | `KF=${WIKI_PATH_003}` | [036-p4d4-pair3.sh](content/items/artifacts/036-p4d4-pair3.sh) (line 21) |
| `WIKI_PATH_004` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_004} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0 --` | [039-engine-config.env](content/items/artifacts/039-engine-config.env) (line 8) |
| `WIKI_PATH_005` | `2048-dplbkv14-gemm-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_005} IP=192.0.2.1 P_GEM=1 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [039-engine-config.env](content/items/artifacts/039-engine-config.env) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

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
- [007-config.txt](content/items/artifacts/007-config.txt)
- [008-score.txt](content/items/artifacts/008-score.txt)
- [009-summary.txt](content/items/artifacts/009-summary.txt)
- [010-health.txt](content/items/artifacts/010-health.txt)
- [011-gate.txt](content/items/artifacts/011-gate.txt)
- [012-probe-stats.out](content/items/artifacts/012-probe-stats.out)
- [013-longctx.out](content/items/artifacts/013-longctx.out)
- [014-ttft_analyze.txt](content/items/artifacts/014-ttft_analyze.txt)
- [015-steplog_summary.txt](content/items/artifacts/015-steplog_summary.txt)
- [016-score-a22-B.env](content/items/artifacts/016-score-a22-B.env)
- [017-config.txt](content/items/artifacts/017-config.txt)
- [018-score.txt](content/items/artifacts/018-score.txt)
- [019-summary.txt](content/items/artifacts/019-summary.txt)
- [020-health.txt](content/items/artifacts/020-health.txt)
- [021-ttft_analyze.txt](content/items/artifacts/021-ttft_analyze.txt)
- [022-steplog_summary.txt](content/items/artifacts/022-steplog_summary.txt)
- [023-score-a25-B.env](content/items/artifacts/023-score-a25-B.env)
- [024-config.txt](content/items/artifacts/024-config.txt)
- [025-gate.txt](content/items/artifacts/025-gate.txt)
- [026-probe-stats.out](content/items/artifacts/026-probe-stats.out)
- [027-longctx.out](content/items/artifacts/027-longctx.out)
- [028-shadow-lines.txt](content/items/artifacts/028-shadow-lines.txt)
- [029-score-a25-S.env](content/items/artifacts/029-score-a25-S.env)
- [030-config.txt](content/items/artifacts/030-config.txt)
- [031-gate.txt](content/items/artifacts/031-gate.txt)
- [032-probe-stats.out](content/items/artifacts/032-probe-stats.out)
- [033-longctx.out](content/items/artifacts/033-longctx.out)
- [034-score-a22-B.env](content/items/artifacts/034-score-a22-B.env)
- [035-score-a25-B.env](content/items/artifacts/035-score-a25-B.env)
- [036-p4d4-pair3.sh](content/items/artifacts/036-p4d4-pair3.sh)
- [037-agentx_conc104.json](content/items/artifacts/037-agentx_conc104.json)
- [038-score.txt](content/items/artifacts/038-score.txt)
- [039-engine-config.env](content/items/artifacts/039-engine-config.env)
- [040-prefill_usage.txt](content/items/artifacts/040-prefill_usage.txt)
- [041-hit_timeline.txt](content/items/artifacts/041-hit_timeline.txt)
- [042-ideal_hit.txt](content/items/artifacts/042-ideal_hit.txt)
- [043-render_and_stages.txt](content/items/artifacts/043-render_and_stages.txt)
- [044-samples_summary.txt](content/items/artifacts/044-samples_summary.txt)
- [045-ttft_breakdown.txt](content/items/artifacts/045-ttft_breakdown.txt)
- [046-window_tput.txt](content/items/artifacts/046-window_tput.txt)
- [047-decode_pressure.txt](content/items/artifacts/047-decode_pressure.txt)
- [048-dp_balance.txt](content/items/artifacts/048-dp_balance.txt)
- [049-agentx_conc104.json](content/items/artifacts/049-agentx_conc104.json)
- [050-score.txt](content/items/artifacts/050-score.txt)
- [051-engine-config.env](content/items/artifacts/051-engine-config.env)
- [052-prefill_usage.txt](content/items/artifacts/052-prefill_usage.txt)
- [053-hit_timeline.txt](content/items/artifacts/053-hit_timeline.txt)
- [054-ideal_hit.txt](content/items/artifacts/054-ideal_hit.txt)
- [055-render_and_stages.txt](content/items/artifacts/055-render_and_stages.txt)
- [056-samples_summary.txt](content/items/artifacts/056-samples_summary.txt)
- [057-ttft_breakdown.txt](content/items/artifacts/057-ttft_breakdown.txt)
- [058-window_tput.txt](content/items/artifacts/058-window_tput.txt)
- [059-decode_pressure.txt](content/items/artifacts/059-decode_pressure.txt)
- [060-dp_balance.txt](content/items/artifacts/060-dp_balance.txt)
- [061-agentx_conc104.json](content/items/artifacts/061-agentx_conc104.json)
- [062-score.txt](content/items/artifacts/062-score.txt)
- [063-engine-config.env](content/items/artifacts/063-engine-config.env)
- [064-prefill_usage.txt](content/items/artifacts/064-prefill_usage.txt)
- [065-hit_timeline.txt](content/items/artifacts/065-hit_timeline.txt)
- [066-ideal_hit.txt](content/items/artifacts/066-ideal_hit.txt)
- [067-render_and_stages.txt](content/items/artifacts/067-render_and_stages.txt)
- [068-samples_summary.txt](content/items/artifacts/068-samples_summary.txt)
- [069-ttft_breakdown.txt](content/items/artifacts/069-ttft_breakdown.txt)
- [070-window_tput.txt](content/items/artifacts/070-window_tput.txt)
- [071-decode_pressure.txt](content/items/artifacts/071-decode_pressure.txt)
- [072-dp_balance.txt](content/items/artifacts/072-dp_balance.txt)
- [073-README.zh-CN.md](content/items/artifacts/073-README.zh-CN.md)
