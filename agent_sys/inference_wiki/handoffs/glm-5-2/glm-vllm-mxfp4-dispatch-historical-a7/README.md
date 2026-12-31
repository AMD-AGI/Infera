# GLM-5.2 vLLM MXFP4 quantization before expert dispatch

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:communication` `engine:vllm` `evidence:e2e-unverified` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:all-gather` `main-kernel:moe` `main_propose:e2e` `method:mxfp4` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Measure how quantizing before expert dispatch changes communication cost.

## Run and environment

GLM-5.2 vLLM v0.34 ROCm MI355X P4D4 DP4 decode, target AITER W4A4 MoE, MTP BF16 stays unchanged, AgentX C104 Nov 24. Quantize-before-dispatch original overlay. The AgentX timing used simulated acceptance 2.99. The base m10/a-series stack ran a 1.9 TB (1.73 TiB) prefill CPU KV tier, above the later-identified InferenceX per-role cap of about 1.47 TiB for the 4-GPU prefill; absolute scores and prefill-side deltas are not validated under that cap.

Original run identities: `a5-dplbkv`, `a7-fp4dispatch`.

## Results

The same-node a5 to a7 score changed from 52,784 to 53,092 tok/s/GPU (+0.58%, within single-run noise). In a separate trace comparison, the hidden all-gather took 19.6/23.6/28.7 µs (p10/p25/p50) per call in a3, with one BF16 call per MoE layer, and 4.8/5.0/8.4 µs per call in a7, with two calls per layer for the FP4 values and the scales (9,945 calls against 4,875 quantization calls). The per-layer saving is smaller than the per-call difference; the source's pre-run estimate was 8–11 µs per layer. Matched FULL steps were 1–2 ms shorter. Payload fell from 12,288 to 3,264 B/token including the FP4 values and scales.

Comparison: a7 only adds routed activation FP4 to a5 incumbent; same node. Scope strong collective component and matched step result; e2e +0.6% is small and not an independently repeated gain.

Validation: One-GPU actual build test FP4/scale BF16 views roundtrip bit-identical; gate smoke 6/6, GSM8K 197/200, needle 32/32, long-prefix 31/32, 0 garbled, real AL 3.477; decoded actual path logs present.

### Retained output and validation examples

- [glm-vllm-activation-cap-2048/001-config.txt](../glm-vllm-activation-cap-2048/content/items/artifacts/001-config.txt)
- [glm-vllm-decode-kv-weighted-engine-lb/011-score.txt](../glm-vllm-decode-kv-weighted-engine-lb/content/items/artifacts/011-score.txt)
- [glm-vllm-activation-cap-2048/004-health.txt](../glm-vllm-activation-cap-2048/content/items/artifacts/004-health.txt)
- [glm-vllm-decode-kv-weighted-engine-lb/014-steplog_summary.txt](../glm-vllm-decode-kv-weighted-engine-lb/content/items/artifacts/014-steplog_summary.txt)
- [glm-vllm-activation-cap-2048/007-window_tput.txt](../glm-vllm-activation-cap-2048/content/items/artifacts/007-window_tput.txt)
- [glm-vllm-decode-kv-weighted-engine-lb/002-p4d4-a5-dplbkv.sh](../glm-vllm-decode-kv-weighted-engine-lb/content/items/artifacts/002-p4d4-a5-dplbkv.sh)
- [008-overlay-build-test.txt](content/items/artifacts/008-overlay-build-test.txt)
- [009-config.txt](content/items/artifacts/009-config.txt)
- [010-score.txt](content/items/artifacts/010-score.txt)
- [012-health.txt](content/items/artifacts/012-health.txt)
- [glm-vllm-decode-kv-weighted-engine-lb/016-gate.txt](../glm-vllm-decode-kv-weighted-engine-lb/content/items/artifacts/016-gate.txt)
- [glm-vllm-concurrency-sweep-a49/006-probe-stats.out](../glm-vllm-concurrency-sweep-a49/content/items/artifacts/006-probe-stats.out)
- [015-smoke.out](content/items/artifacts/015-smoke.out)
- [016-steplog_summary.txt](content/items/artifacts/016-steplog_summary.txt)
- [017-kernel-dist-dp1.txt](content/items/artifacts/017-kernel-dist-dp1.txt)
- [018-window_tput.txt](content/items/artifacts/018-window_tput.txt)

## Reproduction

Compare a5 and a7 for the same-node score. Use the a3 trace as the all-gather control for a7. Verify the draft stayed BF16 and count hidden and scale bytes together before comparing matched FULL steps.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [glm-vllm-activation-cap-2048/001-config.txt](../glm-vllm-activation-cap-2048/content/items/artifacts/001-config.txt)
- [glm-vllm-decode-kv-weighted-engine-lb/002-p4d4-a5-dplbkv.sh](../glm-vllm-decode-kv-weighted-engine-lb/content/items/artifacts/002-p4d4-a5-dplbkv.sh)
- [009-config.txt](content/items/artifacts/009-config.txt)
- [019-once.sh](content/items/artifacts/019-once.sh)
- [022-make_fp4dispatch_overlay.py](content/items/artifacts/022-make_fp4dispatch_overlay.py)
- [023-test_fp4dispatch.py](content/items/artifacts/023-test_fp4dispatch.py)
- [027-engine-config.env](content/items/artifacts/027-engine-config.env)
- [039-engine-config.env](content/items/artifacts/039-engine-config.env)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `R=${R:-${WIKI_PATH_001}} # run_once.sbatch does not export R` | [glm-vllm-decode-kv-weighted-engine-lb/002-p4d4-a5-dplbkv.sh](../glm-vllm-decode-kv-weighted-engine-lb/content/items/artifacts/002-p4d4-a5-dplbkv.sh) (line 6) |
| `WIKI_PATH_002` | `B=${WIKI_PATH_002}` | [glm-vllm-decode-kv-weighted-engine-lb/002-p4d4-a5-dplbkv.sh](../glm-vllm-decode-kv-weighted-engine-lb/content/items/artifacts/002-p4d4-a5-dplbkv.sh) (line 8) |
| `WIKI_PATH_003` | `wrote ${WIKI_PATH_003}` | [008-overlay-build-test.txt](content/items/artifacts/008-overlay-build-test.txt) (line 4) |
| `WIKI_PATH_004` | `wrote ${WIKI_PATH_004}` | [020-overlay-build-test.txt](content/items/artifacts/020-overlay-build-test.txt) (line 6) |
| `WIKI_PATH_005` | `wrote ${WIKI_PATH_005}` | [020-overlay-build-test.txt](content/items/artifacts/020-overlay-build-test.txt) (line 11) |
| `WIKI_PATH_006` | `wrote ${WIKI_PATH_006}` | [020-overlay-build-test.txt](content/items/artifacts/020-overlay-build-test.txt) (line 12) |
| `WIKI_PATH_007` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_007} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0` | [027-engine-config.env](content/items/artifacts/027-engine-config.env) (line 8) |
| `WIKI_PATH_009` | `4-dprefix-syncskip-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_009} IP=192.0.2.1 P_GEM=1 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [027-engine-config.env](content/items/artifacts/027-engine-config.env) (line 1); engine image and INFERA_SRC: [rebuild notes](../glm-vllm-gem-vmm-device-copy/content/items/code/README.md) |

## Limitations

The small score difference is not a clean-nightly measurement. Use the historical overlay and its measured payload size as the comparison boundary.

The clean-nightly follow-up has incomplete paired records. This execution covers only a7 on the historical stack.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [glm-vllm-activation-cap-2048/001-config.txt](../glm-vllm-activation-cap-2048/content/items/artifacts/001-config.txt)
- [glm-vllm-decode-kv-weighted-engine-lb/011-score.txt](../glm-vllm-decode-kv-weighted-engine-lb/content/items/artifacts/011-score.txt)
- [glm-vllm-activation-cap-2048/004-health.txt](../glm-vllm-activation-cap-2048/content/items/artifacts/004-health.txt)
- [glm-vllm-decode-kv-weighted-engine-lb/014-steplog_summary.txt](../glm-vllm-decode-kv-weighted-engine-lb/content/items/artifacts/014-steplog_summary.txt)
- [glm-vllm-activation-cap-2048/007-window_tput.txt](../glm-vllm-activation-cap-2048/content/items/artifacts/007-window_tput.txt)
- [glm-vllm-decode-kv-weighted-engine-lb/002-p4d4-a5-dplbkv.sh](../glm-vllm-decode-kv-weighted-engine-lb/content/items/artifacts/002-p4d4-a5-dplbkv.sh)
- [008-overlay-build-test.txt](content/items/artifacts/008-overlay-build-test.txt)
- [009-config.txt](content/items/artifacts/009-config.txt)
- [010-score.txt](content/items/artifacts/010-score.txt)
- [012-health.txt](content/items/artifacts/012-health.txt)
- [glm-vllm-decode-kv-weighted-engine-lb/016-gate.txt](../glm-vllm-decode-kv-weighted-engine-lb/content/items/artifacts/016-gate.txt)
- [glm-vllm-concurrency-sweep-a49/006-probe-stats.out](../glm-vllm-concurrency-sweep-a49/content/items/artifacts/006-probe-stats.out)
- [015-smoke.out](content/items/artifacts/015-smoke.out)
- [016-steplog_summary.txt](content/items/artifacts/016-steplog_summary.txt)
- [017-kernel-dist-dp1.txt](content/items/artifacts/017-kernel-dist-dp1.txt)
- [018-window_tput.txt](content/items/artifacts/018-window_tput.txt)
- [019-once.sh](content/items/artifacts/019-once.sh)
- [020-overlay-build-test.txt](content/items/artifacts/020-overlay-build-test.txt)
- [021-gate-decode-errors.txt](content/items/artifacts/021-gate-decode-errors.txt)
- [022-make_fp4dispatch_overlay.py](content/items/artifacts/022-make_fp4dispatch_overlay.py)
- [023-test_fp4dispatch.py](content/items/artifacts/023-test_fp4dispatch.py)
- [025-agentx_conc104.json](content/items/artifacts/025-agentx_conc104.json)
- [027-engine-config.env](content/items/artifacts/027-engine-config.env)
- [029-hit_timeline.txt](content/items/artifacts/029-hit_timeline.txt)
- [030-ideal_hit.txt](content/items/artifacts/030-ideal_hit.txt)
- [glm-vllm-decode-kv-weighted-engine-lb/013-samples_summary.txt](../glm-vllm-decode-kv-weighted-engine-lb/content/items/artifacts/013-samples_summary.txt)
- [035-decode_pressure.txt](content/items/artifacts/035-decode_pressure.txt)
- [glm-vllm-activation-cap-2048/035-dp_balance.txt](../glm-vllm-activation-cap-2048/content/items/artifacts/035-dp_balance.txt)
- [037-agentx_conc104.json](content/items/artifacts/037-agentx_conc104.json)
- [039-engine-config.env](content/items/artifacts/039-engine-config.env)
- [041-hit_timeline.txt](content/items/artifacts/041-hit_timeline.txt)
- [042-ideal_hit.txt](content/items/artifacts/042-ideal_hit.txt)
- [047-decode_pressure.txt](content/items/artifacts/047-decode_pressure.txt)
