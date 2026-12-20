# GLM-5.2 vLLM mxFP4 dispatch historical a7

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:communication` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:all-gather` `main-kernel:moe` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 vLLM v0.34 ROCm MI355X P4D4 DP4 decode, target AITER W4A4 MoE, MTP BF16 stays unchanged, AgentX C104 Nov24. Quantize-before-dispatch original overlay.

Original run identities: `a5-dplbkv`, `a7-fp4dispatch`.

## Results

Original a7 same-node a5→FP4 dispatch score52,784→53,092 (+0.58%, small), hidden AG p10/p25/p50 19.6/23.6/28.7→4.8/5.0/8.4 us, actual matched FULL step1–2 ms shorter. Payload 12,288→3,264 B/token (separate hidden FP4 and scale).

Comparison: a7 only adds routed activation FP4 to a5 incumbent; same node. Scope strong collective component and matched step result; e2e +0.6% is small and not an independently repeated gain.

Validation: One-GPU actual build test FP4/scale BF16 views roundtrip bit-identical; gate smoke6/6, GSM8K197/200, needle32/32, long-prefix31/32, 0 garbled, real AL3.477; decoded actual path logs present.

### Retained output and validation examples

- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-summary.txt](content/items/artifacts/003-summary.txt)
- [004-health.txt](content/items/artifacts/004-health.txt)
- [005-steplog_summary.txt](content/items/artifacts/005-steplog_summary.txt)
- [006-window_tput.txt](content/items/artifacts/006-window_tput.txt)
- [007-once.sh](content/items/artifacts/007-once.sh)
- [008-overlay-build-test.txt](content/items/artifacts/008-overlay-build-test.txt)
- [009-config.txt](content/items/artifacts/009-config.txt)
- [010-score.txt](content/items/artifacts/010-score.txt)
- [011-summary.txt](content/items/artifacts/011-summary.txt)
- [012-health.txt](content/items/artifacts/012-health.txt)
- [013-gate.txt](content/items/artifacts/013-gate.txt)
- [014-probe-stats.out](content/items/artifacts/014-probe-stats.out)
- [015-smoke.out](content/items/artifacts/015-smoke.out)
- [016-steplog_summary.txt](content/items/artifacts/016-steplog_summary.txt)
- [017-kernel-dist-dp1.txt](content/items/artifacts/017-kernel-dist-dp1.txt)
- [018-window_tput.txt](content/items/artifacts/018-window_tput.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-config.txt](content/items/artifacts/001-config.txt)
- [007-once.sh](content/items/artifacts/007-once.sh)
- [009-config.txt](content/items/artifacts/009-config.txt)
- [019-once.sh](content/items/artifacts/019-once.sh)
- [022-make_fp4dispatch_overlay.py](content/items/artifacts/022-make_fp4dispatch_overlay.py)
- [023-test_fp4dispatch.py](content/items/artifacts/023-test_fp4dispatch.py)
- [024-p4d4-a7-fp4dispatch.sh](content/items/artifacts/024-p4d4-a7-fp4dispatch.sh)
- [027-engine-config.env](content/items/artifacts/027-engine-config.env)
- [039-engine-config.env](content/items/artifacts/039-engine-config.env)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `R=${R:-${WIKI_PATH_001}}   # run_once.sbatch does not export R` | [007-once.sh](content/items/artifacts/007-once.sh) (line 6) |
| `WIKI_PATH_002` | `B=${WIKI_PATH_002}` | [007-once.sh](content/items/artifacts/007-once.sh) (line 8) |
| `WIKI_PATH_003` | `wrote ${WIKI_PATH_003}` | [008-overlay-build-test.txt](content/items/artifacts/008-overlay-build-test.txt) (line 4) |
| `WIKI_PATH_004` | `wrote ${WIKI_PATH_004}` | [020-overlay-build-test.txt](content/items/artifacts/020-overlay-build-test.txt) (line 6) |
| `WIKI_PATH_005` | `wrote ${WIKI_PATH_005}` | [020-overlay-build-test.txt](content/items/artifacts/020-overlay-build-test.txt) (line 11) |
| `WIKI_PATH_006` | `wrote ${WIKI_PATH_006}` | [020-overlay-build-test.txt](content/items/artifacts/020-overlay-build-test.txt) (line 12) |
| `WIKI_PATH_007` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_007} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0 --` | [027-engine-config.env](content/items/artifacts/027-engine-config.env) (line 8) |
| `WIKI_PATH_008` | `=False, scaleAB=False, bpreshuffle=False, not found tuned config in ${WIKI_PATH_008}, will use default config! using torch solution:0` | [021-gate-decode-errors.txt](content/items/artifacts/021-gate-decode-errors.txt) (line 6) |
| `WIKI_PATH_009` | `4-dprefix-syncskip-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_009} IP=192.0.2.1 P_GEM=1 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [027-engine-config.env](content/items/artifacts/027-engine-config.env) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- Clean-nightly swapped performance comparisons quoted by current pr23-DC82 not fully tracked, see separate UP61 candidate; original distinct a7 experiment well documented.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-summary.txt](content/items/artifacts/003-summary.txt)
- [004-health.txt](content/items/artifacts/004-health.txt)
- [005-steplog_summary.txt](content/items/artifacts/005-steplog_summary.txt)
- [006-window_tput.txt](content/items/artifacts/006-window_tput.txt)
- [007-once.sh](content/items/artifacts/007-once.sh)
- [008-overlay-build-test.txt](content/items/artifacts/008-overlay-build-test.txt)
- [009-config.txt](content/items/artifacts/009-config.txt)
- [010-score.txt](content/items/artifacts/010-score.txt)
- [011-summary.txt](content/items/artifacts/011-summary.txt)
- [012-health.txt](content/items/artifacts/012-health.txt)
- [013-gate.txt](content/items/artifacts/013-gate.txt)
- [014-probe-stats.out](content/items/artifacts/014-probe-stats.out)
- [015-smoke.out](content/items/artifacts/015-smoke.out)
- [016-steplog_summary.txt](content/items/artifacts/016-steplog_summary.txt)
- [017-kernel-dist-dp1.txt](content/items/artifacts/017-kernel-dist-dp1.txt)
- [018-window_tput.txt](content/items/artifacts/018-window_tput.txt)
- [019-once.sh](content/items/artifacts/019-once.sh)
- [020-overlay-build-test.txt](content/items/artifacts/020-overlay-build-test.txt)
- [021-gate-decode-errors.txt](content/items/artifacts/021-gate-decode-errors.txt)
- [022-make_fp4dispatch_overlay.py](content/items/artifacts/022-make_fp4dispatch_overlay.py)
- [023-test_fp4dispatch.py](content/items/artifacts/023-test_fp4dispatch.py)
- [024-p4d4-a7-fp4dispatch.sh](content/items/artifacts/024-p4d4-a7-fp4dispatch.sh)
- [025-agentx_conc104.json](content/items/artifacts/025-agentx_conc104.json)
- [026-score.txt](content/items/artifacts/026-score.txt)
- [027-engine-config.env](content/items/artifacts/027-engine-config.env)
- [028-prefill_usage.txt](content/items/artifacts/028-prefill_usage.txt)
- [029-hit_timeline.txt](content/items/artifacts/029-hit_timeline.txt)
- [030-ideal_hit.txt](content/items/artifacts/030-ideal_hit.txt)
- [031-render_and_stages.txt](content/items/artifacts/031-render_and_stages.txt)
- [032-samples_summary.txt](content/items/artifacts/032-samples_summary.txt)
- [033-ttft_breakdown.txt](content/items/artifacts/033-ttft_breakdown.txt)
- [034-window_tput.txt](content/items/artifacts/034-window_tput.txt)
- [035-decode_pressure.txt](content/items/artifacts/035-decode_pressure.txt)
- [036-dp_balance.txt](content/items/artifacts/036-dp_balance.txt)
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
