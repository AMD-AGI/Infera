# GLM-5.2 vLLM combined prefill scheduling and sorted top-k deployment

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:top-k` `main_propose:e2e` `method:scheduling` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Reproduce the deployed combination of prefill scheduling and sorted top-k.

## Run and environment

GLM-5.2 vLLM v0.34 MI355X P4D4 C104, Nov 24; accepted measured scheduler/compute combined configuration, simulated score and separate real gate. The AgentX timing used simulated acceptance 2.99. The base m10/a-series stack ran a 1.9 TB (1.73 TiB) prefill CPU KV tier, above the later-identified InferenceX per-role cap of about 1.47 TiB for the 4-GPU prefill; absolute scores and prefill-side deltas are not validated under that cap.

Original run identities: `a19-A`, `a22-B`, `a25-B`, `a25-S`, `a37-A1`.

## Results

Actual a22 same-node composed config 56,004 vs a8 53,610 tok/s/GPU (+4.47%); includes long-threshold 4096 and sorted Triton top-k. a25 combines prefill chunk 4096, threshold 2048 and existing top-k; observed 56,342, later repeats average 56,395 (+5.2% vs a8). Gate a25/S validates exact logits and final a37 baseline quality. This is an actual deployed successful stack and an example of interacting P/D bottlenecks, not one independent new route gain.

Comparison: Controlled a22 vs source a19/A (same node); a25 modifies chunk and threshold together. Attribution to each individual method measured elsewhere, retain bundle and interaction context.

Validation: Actual a22 gate and a25/S production shadow/needle/filler, real acceptance gate, later a37 full GSM8K same config. Source gate-fit explains original acceptance artifact. Preserve exact historical result and context. The retained a37 gate file ends with `gate clean: no` because the source `scripts/gate_ok.py` reads only a 200-question probe count (`correct=N/200`, at least 190); this full 1319-question gate meets its other criteria: smoke 6/6, garbled 0, bad_start 1 (at most 1), acceptance 3.513 (at least 3.0).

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

Compare a19-A, a22 and a25 with their own long-token threshold and P chunk sizes. Check a25-S selected values and the a37 baseline gate separately.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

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
- [074-gate_ok.py](content/items/artifacts/074-gate_ok.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `R=${R:-${WIKI_PATH_001}} # run_once.sbatch does not export R` | [036-p4d4-pair3.sh](content/items/artifacts/036-p4d4-pair3.sh) (line 18) |
| `WIKI_PATH_002` | `B=${WIKI_PATH_002}` | [036-p4d4-pair3.sh](content/items/artifacts/036-p4d4-pair3.sh) (line 20) |
| `WIKI_PATH_003` | `KF=${WIKI_PATH_003}` | [036-p4d4-pair3.sh](content/items/artifacts/036-p4d4-pair3.sh) (line 21) |
| `WIKI_PATH_004` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_004} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0` | [039-engine-config.env](content/items/artifacts/039-engine-config.env) (line 8) |
| `WIKI_PATH_005` | `2048-dplbkv14-gemm-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_005} IP=192.0.2.1 P_GEM=1 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [039-engine-config.env](content/items/artifacts/039-engine-config.env) (line 1) |

## Limitations

The threshold, chunk size and top-k implementation interact. These scores represent complete configurations. Paired against the a8 configuration on three other nodes, one run per arm: a24 (a22 configuration) +0.1% (53,462 vs 53,418 tok/s/GPU) is inconclusive because a 91 s prefill stall hit the a22 arm, which led by 3.2% over 300–1800 s before it; a26 (a22 configuration) −1.7% (47,440 vs 48,247) ran on a node whose decode was about 30% slower, where Triton top-k took about 130 µs per call against aiter's 104.7 µs; a29 (a25 configuration) +4.9% (56,280 vs 53,629) ran on a second healthy node. The Triton top-k advantage depends on a healthy node.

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
- [073-README.md](content/items/artifacts/073-README.md)
- [074-gate_ok.py](content/items/artifacts/074-gate_ok.py)
