# GLM-5.2 vLLM target non-expert dense online FP8 with a BF16 draft

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `bottleneck:kernel` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:gemm` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Measure target dense FP8 with draft precision fixed.

## Run and environment

GLM-5.2 vLLM v0.34.0 ROCm P4D4 MI355X C104, a25 incumbent, target-model nonexpert online FP8 only, draft BF16 preserved, 2026-11-25. The AgentX timing used simulated acceptance 2.99. The base m10/a-series stack ran a 1.9 TB (1.73 TiB) prefill CPU KV tier, above the later-identified InferenceX per-role cap of about 1.47 TiB for the 4-GPU prefill; absolute scores and prefill-side deltas are not validated under that cap.

Original run identities: `a34-A`, `a34-B`, `a37-A1`, `a37-B1`.

## Results

a34 same-node clean pair 56,277→58,065 total tok/s/GPU (+3.18%), KV headroom +8.1%. Dense M=56 GEMM measured 5.64→4.48 ms/step. Repeat a38 was confounded by late KFD stalls and is not an independent clean +3.9% proof.

Comparison: Matched same-node a34 A/B, no prefill stall/send failure; whole scored windows and actual workload reported. Compare independent a37 quality arms on same validated layer scope.

Validation: a34 gate 198/200, needle 32/32, GSM8K long filler 32/32. a37 1319-item full GSM8K and 86k-context needle/filler: base 1273/1319 (96.5%), dense FP8 within 1 pt, all needle 32/32, no garbled; real AL changes within ±0.4%. Both retained a37 gate files end with `gate clean: no` because the source `scripts/gate_ok.py` reads only a 200-question probe count (`correct=N/200`, at least 190); these full 1319-question gates meet its other criteria: smoke 6/6, garbled 0, bad_start 1 and 0 (at most 1), acceptance 3.513 and 3.46 (at least 3.0).

### Retained output and validation examples

- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-summary.txt](content/items/artifacts/003-summary.txt)
- [004-health.txt](content/items/artifacts/004-health.txt)
- [005-score-a34-A.env](content/items/artifacts/005-score-a34-A.env)
- [006-window_tput.txt](content/items/artifacts/006-window_tput.txt)
- [007-config.txt](content/items/artifacts/007-config.txt)
- [008-score.txt](content/items/artifacts/008-score.txt)
- [009-summary.txt](content/items/artifacts/009-summary.txt)
- [010-health.txt](content/items/artifacts/010-health.txt)
- [011-gate.txt](content/items/artifacts/011-gate.txt)
- [012-probe-stats.out](content/items/artifacts/012-probe-stats.out)
- [013-smoke.out](content/items/artifacts/013-smoke.out)
- [014-longctx.out](content/items/artifacts/014-longctx.out)
- [015-score-a34-B.env](content/items/artifacts/015-score-a34-B.env)
- [016-window_tput.txt](content/items/artifacts/016-window_tput.txt)
- [017-config.txt](content/items/artifacts/017-config.txt)
- [018-gate.txt](content/items/artifacts/018-gate.txt)

## Reproduction

Match a34 A and B by node, context and C104 load. Check the target-only exclusions, the M56 GEMM time, startup KV space and independent native gate.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-config.txt](content/items/artifacts/001-config.txt)
- [005-score-a34-A.env](content/items/artifacts/005-score-a34-A.env)
- [007-config.txt](content/items/artifacts/007-config.txt)
- [015-score-a34-B.env](content/items/artifacts/015-score-a34-B.env)
- [017-config.txt](content/items/artifacts/017-config.txt)
- [022-score-a37-A.env](content/items/artifacts/022-score-a37-A.env)
- [023-config.txt](content/items/artifacts/023-config.txt)
- [028-score-a37-B.env](content/items/artifacts/028-score-a37-B.env)
- [029-bench_dense_fp8.py](content/items/artifacts/029-bench_dense_fp8.py)
- [030-score-a34-A.env](content/items/artifacts/030-score-a34-A.env)
- [031-score-a34-B.env](content/items/artifacts/031-score-a34-B.env)
- [034-engine-config.env](content/items/artifacts/034-engine-config.env)
- [046-engine-config.env](content/items/artifacts/046-engine-config.env)
- [056-gate_ok.py](content/items/artifacts/056-gate_ok.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_002` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_002} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0` | [034-engine-config.env](content/items/artifacts/034-engine-config.env) (line 8) |
| `WIKI_PATH_003` | `r2048-topkv3-a8cfg-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_003} IP=192.0.2.1 P_GEM=1 D_GEM=1 MC_PROTO=rdma SIM_ACCEPT_LEN=2.99` | [034-engine-config.env](content/items/artifacts/034-engine-config.env) (line 1) |

## Limitations

Late KFD stalls affected a38. It is not a clean repeat of a34.

Full original per-request score records not in these run buckets; observed score, exact config, stand-alone GEMM script and full quality gate output retained.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-summary.txt](content/items/artifacts/003-summary.txt)
- [004-health.txt](content/items/artifacts/004-health.txt)
- [005-score-a34-A.env](content/items/artifacts/005-score-a34-A.env)
- [006-window_tput.txt](content/items/artifacts/006-window_tput.txt)
- [007-config.txt](content/items/artifacts/007-config.txt)
- [008-score.txt](content/items/artifacts/008-score.txt)
- [009-summary.txt](content/items/artifacts/009-summary.txt)
- [010-health.txt](content/items/artifacts/010-health.txt)
- [011-gate.txt](content/items/artifacts/011-gate.txt)
- [012-probe-stats.out](content/items/artifacts/012-probe-stats.out)
- [013-smoke.out](content/items/artifacts/013-smoke.out)
- [014-longctx.out](content/items/artifacts/014-longctx.out)
- [015-score-a34-B.env](content/items/artifacts/015-score-a34-B.env)
- [016-window_tput.txt](content/items/artifacts/016-window_tput.txt)
- [017-config.txt](content/items/artifacts/017-config.txt)
- [018-gate.txt](content/items/artifacts/018-gate.txt)
- [019-probe-stats.out](content/items/artifacts/019-probe-stats.out)
- [020-smoke.out](content/items/artifacts/020-smoke.out)
- [021-longctx.out](content/items/artifacts/021-longctx.out)
- [022-score-a37-A.env](content/items/artifacts/022-score-a37-A.env)
- [023-config.txt](content/items/artifacts/023-config.txt)
- [024-gate.txt](content/items/artifacts/024-gate.txt)
- [025-probe-stats.out](content/items/artifacts/025-probe-stats.out)
- [026-smoke.out](content/items/artifacts/026-smoke.out)
- [027-longctx.out](content/items/artifacts/027-longctx.out)
- [028-score-a37-B.env](content/items/artifacts/028-score-a37-B.env)
- [029-bench_dense_fp8.py](content/items/artifacts/029-bench_dense_fp8.py)
- [030-score-a34-A.env](content/items/artifacts/030-score-a34-A.env)
- [031-score-a34-B.env](content/items/artifacts/031-score-a34-B.env)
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
- [044-agentx_conc104.json](content/items/artifacts/044-agentx_conc104.json)
- [045-score.txt](content/items/artifacts/045-score.txt)
- [046-engine-config.env](content/items/artifacts/046-engine-config.env)
- [047-prefill_usage.txt](content/items/artifacts/047-prefill_usage.txt)
- [048-hit_timeline.txt](content/items/artifacts/048-hit_timeline.txt)
- [049-ideal_hit.txt](content/items/artifacts/049-ideal_hit.txt)
- [050-render_and_stages.txt](content/items/artifacts/050-render_and_stages.txt)
- [051-samples_summary.txt](content/items/artifacts/051-samples_summary.txt)
- [052-ttft_breakdown.txt](content/items/artifacts/052-ttft_breakdown.txt)
- [053-window_tput.txt](content/items/artifacts/053-window_tput.txt)
- [054-decode_pressure.txt](content/items/artifacts/054-decode_pressure.txt)
- [055-dp_balance.txt](content/items/artifacts/055-dp_balance.txt)
- [056-gate_ok.py](content/items/artifacts/056-gate_ok.py)
