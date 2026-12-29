# GLM-5.2 vLLM target-only MXFP4 indexer K-cache capacity

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:dsa-indexer` `main-kernel:kv-cache` `main_propose:e2e` `method:mxfp4` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Measure indexer storage under target-only MXFP4.

## Run and environment

GLM-5.2 vLLM v0.34 ROCm MI355X P4D4, target DSA indexer K-cache MXFP4, MTP draft cache FP8; a25 base, Nov 25. Operator/capacity and validated 86k-context scope only; independent extreme-context correctness not established. The AgentX timing used simulated acceptance 2.99. The base m10/a-series stack ran a 1.9 TB (1.73 TiB) prefill CPU KV tier, above the later-identified InferenceX per-role cap of about 1.47 TiB for the 4-GPU prefill; absolute scores and prefill-side deltas are not validated under that cap.

Original run identities: `a32-A`, `a35-B`, `a37-A1`, `a37-C1`.

## Results

Target-only MXFP4 indexer K-cache reduced storage from 132 to 68 bytes/token and measured usable KV capacity increased approximately 2.9%. Independent a37 A/C gates preserved the documented tested target/draft scope. The measured single-run score difference remains uncertain; scope: verified capacity and tested precision boundary.

Comparison: Same source a35 on prior a32 control node, no stalls or send failures, different run time; base a37-A vs target-only MXFP4 C across independent quality gates. Later a37-C exact precision mapping and source fork#12 (#61985 target only).

Validation: Actual a37 A/C full GSM8K 1273 vs 1282/1319 (96.5% vs 97.2%), needle 32/32 both, long filler 31/32 vs 30/32, adjusted real AL 3.414 vs 3.406 (−0.2% within noise), zero garble. Source explicitly notes >86k independent precision risk; do not transfer SGLang FP4 synthetic-failing result to this vLLM route. Both retained a37 gate files end with `gate clean: no` because the source `scripts/gate_ok.py` reads only a 200-question probe count (`correct=N/200`, at least 190); these full 1319-question gates meet its other criteria: smoke 6/6, garbled 0, bad_start 1 and 0 (at most 1), acceptance 3.513 and 3.481 (at least 3.0).

### Retained output and validation examples

- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-summary.txt](content/items/artifacts/003-summary.txt)
- [004-health.txt](content/items/artifacts/004-health.txt)
- [005-decode-kv-size.txt](content/items/artifacts/005-decode-kv-size.txt)
- [006-kernel-dist-dp1.txt](content/items/artifacts/006-kernel-dist-dp1.txt)
- [007-score-a32-A.env](content/items/artifacts/007-score-a32-A.env)
- [008-config.txt](content/items/artifacts/008-config.txt)
- [009-score.txt](content/items/artifacts/009-score.txt)
- [010-summary.txt](content/items/artifacts/010-summary.txt)
- [011-health.txt](content/items/artifacts/011-health.txt)
- [012-decode-kv-size.txt](content/items/artifacts/012-decode-kv-size.txt)
- [013-kernel-dist-dp1.txt](content/items/artifacts/013-kernel-dist-dp1.txt)
- [014-score-a35-B.env](content/items/artifacts/014-score-a35-B.env)
- [015-config.txt](content/items/artifacts/015-config.txt)
- [016-gate.txt](content/items/artifacts/016-gate.txt)
- [017-probe-stats.out](content/items/artifacts/017-probe-stats.out)
- [018-longctx.out](content/items/artifacts/018-longctx.out)

## Reproduction

Verify the target cache uses 68 bytes per token and the draft retains FP8. Compare startup capacity and the a37 A/C output gates at the tested prompt lengths.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-config.txt](content/items/artifacts/001-config.txt)
- [007-score-a32-A.env](content/items/artifacts/007-score-a32-A.env)
- [008-config.txt](content/items/artifacts/008-config.txt)
- [014-score-a35-B.env](content/items/artifacts/014-score-a35-B.env)
- [015-config.txt](content/items/artifacts/015-config.txt)
- [019-score-a37-A.env](content/items/artifacts/019-score-a37-A.env)
- [020-config.txt](content/items/artifacts/020-config.txt)
- [024-score-a37-C.env](content/items/artifacts/024-score-a37-C.env)
- [025-score-a35-B.env](content/items/artifacts/025-score-a35-B.env)
- [026-score-a37-C.env](content/items/artifacts/026-score-a37-C.env)
- [029-engine-config.env](content/items/artifacts/029-engine-config.env)
- [041-engine-config.env](content/items/artifacts/041-engine-config.env)
- [051-gate_ok.py](content/items/artifacts/051-gate_ok.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_001} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0` | [029-engine-config.env](content/items/artifacts/029-engine-config.env) (line 8) |
| `WIKI_PATH_002` | `r2048-topkv3-a8cfg-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_002} IP=192.0.2.1 P_GEM=1 D_GEM=1 MC_PROTO=rdma SIM_ACCEPT_LEN=2.99` | [029-engine-config.env](content/items/artifacts/029-engine-config.env) (line 1) |

## Limitations

The long sessions in a35 do not validate output correctness above the dedicated 86k probe range.

No dedicated correctness tests above 86k; source a35 serving measured long sessions but cannot prove extreme-context quality. Actual gate and capacity/config results retained.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-summary.txt](content/items/artifacts/003-summary.txt)
- [004-health.txt](content/items/artifacts/004-health.txt)
- [005-decode-kv-size.txt](content/items/artifacts/005-decode-kv-size.txt)
- [006-kernel-dist-dp1.txt](content/items/artifacts/006-kernel-dist-dp1.txt)
- [007-score-a32-A.env](content/items/artifacts/007-score-a32-A.env)
- [008-config.txt](content/items/artifacts/008-config.txt)
- [009-score.txt](content/items/artifacts/009-score.txt)
- [010-summary.txt](content/items/artifacts/010-summary.txt)
- [011-health.txt](content/items/artifacts/011-health.txt)
- [012-decode-kv-size.txt](content/items/artifacts/012-decode-kv-size.txt)
- [013-kernel-dist-dp1.txt](content/items/artifacts/013-kernel-dist-dp1.txt)
- [014-score-a35-B.env](content/items/artifacts/014-score-a35-B.env)
- [015-config.txt](content/items/artifacts/015-config.txt)
- [016-gate.txt](content/items/artifacts/016-gate.txt)
- [017-probe-stats.out](content/items/artifacts/017-probe-stats.out)
- [018-longctx.out](content/items/artifacts/018-longctx.out)
- [019-score-a37-A.env](content/items/artifacts/019-score-a37-A.env)
- [020-config.txt](content/items/artifacts/020-config.txt)
- [021-gate.txt](content/items/artifacts/021-gate.txt)
- [022-probe-stats.out](content/items/artifacts/022-probe-stats.out)
- [023-longctx.out](content/items/artifacts/023-longctx.out)
- [024-score-a37-C.env](content/items/artifacts/024-score-a37-C.env)
- [025-score-a35-B.env](content/items/artifacts/025-score-a35-B.env)
- [026-score-a37-C.env](content/items/artifacts/026-score-a37-C.env)
- [027-agentx_conc104.json](content/items/artifacts/027-agentx_conc104.json)
- [028-score.txt](content/items/artifacts/028-score.txt)
- [029-engine-config.env](content/items/artifacts/029-engine-config.env)
- [030-prefill_usage.txt](content/items/artifacts/030-prefill_usage.txt)
- [031-hit_timeline.txt](content/items/artifacts/031-hit_timeline.txt)
- [032-ideal_hit.txt](content/items/artifacts/032-ideal_hit.txt)
- [033-render_and_stages.txt](content/items/artifacts/033-render_and_stages.txt)
- [034-samples_summary.txt](content/items/artifacts/034-samples_summary.txt)
- [035-ttft_breakdown.txt](content/items/artifacts/035-ttft_breakdown.txt)
- [036-window_tput.txt](content/items/artifacts/036-window_tput.txt)
- [037-decode_pressure.txt](content/items/artifacts/037-decode_pressure.txt)
- [038-dp_balance.txt](content/items/artifacts/038-dp_balance.txt)
- [039-agentx_conc104.json](content/items/artifacts/039-agentx_conc104.json)
- [040-score.txt](content/items/artifacts/040-score.txt)
- [041-engine-config.env](content/items/artifacts/041-engine-config.env)
- [042-prefill_usage.txt](content/items/artifacts/042-prefill_usage.txt)
- [043-hit_timeline.txt](content/items/artifacts/043-hit_timeline.txt)
- [044-ideal_hit.txt](content/items/artifacts/044-ideal_hit.txt)
- [045-render_and_stages.txt](content/items/artifacts/045-render_and_stages.txt)
- [046-samples_summary.txt](content/items/artifacts/046-samples_summary.txt)
- [047-ttft_breakdown.txt](content/items/artifacts/047-ttft_breakdown.txt)
- [048-window_tput.txt](content/items/artifacts/048-window_tput.txt)
- [049-decode_pressure.txt](content/items/artifacts/049-decode_pressure.txt)
- [050-dp_balance.txt](content/items/artifacts/050-dp_balance.txt)
- [051-gate_ok.py](content/items/artifacts/051-gate_ok.py)
