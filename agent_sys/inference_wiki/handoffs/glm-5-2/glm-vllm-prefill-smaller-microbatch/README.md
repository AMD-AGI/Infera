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

- [glm-vllm-prefill-long-token-threshold/001-config.txt](../glm-vllm-prefill-long-token-threshold/content/items/artifacts/001-config.txt)
- [glm-vllm-prefill-long-token-threshold/002-score.txt](../glm-vllm-prefill-long-token-threshold/content/items/artifacts/002-score.txt)
- [glm-vllm-prefill-long-token-threshold/004-health.txt](../glm-vllm-prefill-long-token-threshold/content/items/artifacts/004-health.txt)
- [glm-vllm-prefill-long-token-threshold/005-ttft_analyze.txt](../glm-vllm-prefill-long-token-threshold/content/items/artifacts/005-ttft_analyze.txt)
- [glm-vllm-prefill-long-token-threshold/030-ttft_breakdown.txt](../glm-vllm-prefill-long-token-threshold/content/items/artifacts/030-ttft_breakdown.txt)
- [glm-vllm-prefill-long-token-threshold/006-steplog_summary.txt](../glm-vllm-prefill-long-token-threshold/content/items/artifacts/006-steplog_summary.txt)
- [008-config.txt](content/items/artifacts/008-config.txt)
- [009-score.txt](content/items/artifacts/009-score.txt)
- [011-health.txt](content/items/artifacts/011-health.txt)
- [012-ttft_analyze.txt](content/items/artifacts/012-ttft_analyze.txt)
- [013-ttft_breakdown.txt](content/items/artifacts/013-ttft_breakdown.txt)
- [014-steplog_summary.txt](content/items/artifacts/014-steplog_summary.txt)
- [015-score-a20-B.env](content/items/artifacts/015-score-a20-B.env)
- [016-config.txt](content/items/artifacts/016-config.txt)
- [glm-vllm-decode-kv-budget-097/003-score.txt](../glm-vllm-decode-kv-budget-097/content/items/artifacts/003-score.txt)

## Reproduction

Compare a19-A with a20 on the same node. Change the P cap from 8,192 to 4,096. Check the latency decomposition. Verify the retained 4,096 setting separately in a25 and a37.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [glm-vllm-prefill-long-token-threshold/001-config.txt](../glm-vllm-prefill-long-token-threshold/content/items/artifacts/001-config.txt)
- [008-config.txt](content/items/artifacts/008-config.txt)
- [015-score-a20-B.env](content/items/artifacts/015-score-a20-B.env)
- [016-config.txt](content/items/artifacts/016-config.txt)
- [023-score-a25-B.env](content/items/artifacts/023-score-a25-B.env)
- [glm-vllm-activation-cap-2048/017-config.txt](../glm-vllm-activation-cap-2048/content/items/artifacts/017-config.txt)
- [glm-vllm-prefill-long-token-threshold/021-ttft_analyze.py](../glm-vllm-prefill-long-token-threshold/content/items/artifacts/021-ttft_analyze.py)
- [glm-vllm-prefill-long-token-threshold/024-engine-config.env](../glm-vllm-prefill-long-token-threshold/content/items/artifacts/024-engine-config.env)
- [045-engine-config.env](content/items/artifacts/045-engine-config.env)
- [057-engine-config.env](content/items/artifacts/057-engine-config.env)
- [glm-vllm-activation-cap-2048/050-gate_ok.py](../glm-vllm-activation-cap-2048/content/items/artifacts/050-gate_ok.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_001} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0` | [glm-vllm-prefill-long-token-threshold/024-engine-config.env](../glm-vllm-prefill-long-token-threshold/content/items/artifacts/024-engine-config.env) (line 8) |
| `WIKI_PATH_002` | `2048-dplbkv14-gemm-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_002} IP=192.0.2.1 P_GEM=1 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [glm-vllm-prefill-long-token-threshold/024-engine-config.env](../glm-vllm-prefill-long-token-threshold/content/items/artifacts/024-engine-config.env) (line 1); engine image and INFERA_SRC: [rebuild notes](../glm-vllm-gem-vmm-device-copy/content/items/code/README.md) |

## Limitations

The later stacks also changed the threshold. A small aggregate score difference cannot isolate the pipeline change.

a20 direct independent quality gate missing; subsequent exact P4096 cap in combined a37/A1 validated. Actual run data, parameter and measured latency decomposition retained.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [glm-vllm-prefill-long-token-threshold/001-config.txt](../glm-vllm-prefill-long-token-threshold/content/items/artifacts/001-config.txt)
- [glm-vllm-prefill-long-token-threshold/002-score.txt](../glm-vllm-prefill-long-token-threshold/content/items/artifacts/002-score.txt)
- [glm-vllm-prefill-long-token-threshold/004-health.txt](../glm-vllm-prefill-long-token-threshold/content/items/artifacts/004-health.txt)
- [glm-vllm-prefill-long-token-threshold/005-ttft_analyze.txt](../glm-vllm-prefill-long-token-threshold/content/items/artifacts/005-ttft_analyze.txt)
- [glm-vllm-prefill-long-token-threshold/030-ttft_breakdown.txt](../glm-vllm-prefill-long-token-threshold/content/items/artifacts/030-ttft_breakdown.txt)
- [glm-vllm-prefill-long-token-threshold/006-steplog_summary.txt](../glm-vllm-prefill-long-token-threshold/content/items/artifacts/006-steplog_summary.txt)
- [008-config.txt](content/items/artifacts/008-config.txt)
- [009-score.txt](content/items/artifacts/009-score.txt)
- [011-health.txt](content/items/artifacts/011-health.txt)
- [012-ttft_analyze.txt](content/items/artifacts/012-ttft_analyze.txt)
- [013-ttft_breakdown.txt](content/items/artifacts/013-ttft_breakdown.txt)
- [014-steplog_summary.txt](content/items/artifacts/014-steplog_summary.txt)
- [015-score-a20-B.env](content/items/artifacts/015-score-a20-B.env)
- [016-config.txt](content/items/artifacts/016-config.txt)
- [glm-vllm-decode-kv-budget-097/003-score.txt](../glm-vllm-decode-kv-budget-097/content/items/artifacts/003-score.txt)
- [glm-vllm-composed-threshold-topk-deployment/020-health.txt](../glm-vllm-composed-threshold-topk-deployment/content/items/artifacts/020-health.txt)
- [020-ttft_analyze.txt](content/items/artifacts/020-ttft_analyze.txt)
- [glm-vllm-decode-kv-budget-097/025-ttft_breakdown.txt](../glm-vllm-decode-kv-budget-097/content/items/artifacts/025-ttft_breakdown.txt)
- [glm-vllm-composed-threshold-topk-deployment/022-steplog_summary.txt](../glm-vllm-composed-threshold-topk-deployment/content/items/artifacts/022-steplog_summary.txt)
- [023-score-a25-B.env](content/items/artifacts/023-score-a25-B.env)
- [glm-vllm-activation-cap-2048/017-config.txt](../glm-vllm-activation-cap-2048/content/items/artifacts/017-config.txt)
- [glm-vllm-activation-cap-2048/018-gate.txt](../glm-vllm-activation-cap-2048/content/items/artifacts/018-gate.txt)
- [glm-vllm-activation-cap-2048/019-probe-stats.out](../glm-vllm-activation-cap-2048/content/items/artifacts/019-probe-stats.out)
- [glm-vllm-activation-cap-2048/020-longctx.out](../glm-vllm-activation-cap-2048/content/items/artifacts/020-longctx.out)
- [glm-vllm-prefill-long-token-threshold/021-ttft_analyze.py](../glm-vllm-prefill-long-token-threshold/content/items/artifacts/021-ttft_analyze.py)
- [glm-vllm-prefill-long-token-threshold/022-agentx_conc104.json](../glm-vllm-prefill-long-token-threshold/content/items/artifacts/022-agentx_conc104.json)
- [glm-vllm-prefill-long-token-threshold/024-engine-config.env](../glm-vllm-prefill-long-token-threshold/content/items/artifacts/024-engine-config.env)
- [glm-vllm-prefill-long-token-threshold/026-hit_timeline.txt](../glm-vllm-prefill-long-token-threshold/content/items/artifacts/026-hit_timeline.txt)
- [glm-vllm-composed-threshold-topk-deployment/042-ideal_hit.txt](../glm-vllm-composed-threshold-topk-deployment/content/items/artifacts/042-ideal_hit.txt)
- [037-render_and_stages.txt](content/items/artifacts/037-render_and_stages.txt)
- [glm-vllm-prefill-long-token-threshold/007-samples_summary.txt](../glm-vllm-prefill-long-token-threshold/content/items/artifacts/007-samples_summary.txt)
- [glm-vllm-composed-threshold-topk-deployment/046-window_tput.txt](../glm-vllm-composed-threshold-topk-deployment/content/items/artifacts/046-window_tput.txt)
- [glm-vllm-prefill-long-token-threshold/032-decode_pressure.txt](../glm-vllm-prefill-long-token-threshold/content/items/artifacts/032-decode_pressure.txt)
- [glm-vllm-prefill-long-token-threshold/033-dp_balance.txt](../glm-vllm-prefill-long-token-threshold/content/items/artifacts/033-dp_balance.txt)
- [043-agentx_conc104.json](content/items/artifacts/043-agentx_conc104.json)
- [045-engine-config.env](content/items/artifacts/045-engine-config.env)
- [047-hit_timeline.txt](content/items/artifacts/047-hit_timeline.txt)
- [049-render_and_stages.txt](content/items/artifacts/049-render_and_stages.txt)
- [053-decode_pressure.txt](content/items/artifacts/053-decode_pressure.txt)
- [055-agentx_conc104.json](content/items/artifacts/055-agentx_conc104.json)
- [057-engine-config.env](content/items/artifacts/057-engine-config.env)
- [059-hit_timeline.txt](content/items/artifacts/059-hit_timeline.txt)
- [glm-vllm-composed-threshold-topk-deployment/066-ideal_hit.txt](../glm-vllm-composed-threshold-topk-deployment/content/items/artifacts/066-ideal_hit.txt)
- [061-render_and_stages.txt](content/items/artifacts/061-render_and_stages.txt)
- [glm-vllm-composed-threshold-topk-deployment/070-window_tput.txt](../glm-vllm-composed-threshold-topk-deployment/content/items/artifacts/070-window_tput.txt)
- [065-decode_pressure.txt](content/items/artifacts/065-decode_pressure.txt)
- [glm-vllm-activation-cap-2048/050-gate_ok.py](../glm-vllm-activation-cap-2048/content/items/artifacts/050-gate_ok.py)
