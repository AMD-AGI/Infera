# GLM-5.2 vLLM target indexer mxFP4

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:dsa-indexer` `main-kernel:kv-cache` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 vLLM v0.34 ROCm MI355X P4D4, target DSA indexer K-cache MXFP4, MTP draft cache FP8; a25 base, Nov25. Operator/capacity and validated 86k-context scope only; independent extreme-context correctness not established.

Original run identities: `a32-A`, `a35-B`, `a37-A1`, `a37-C1`.

## Results

Target-only MXFP4 indexer K-cache reduced storage from 132 to 68 bytes/token and measured usable KV capacity increased approximately 2.9%. Independent a37 A/C gates preserved the documented tested target/draft scope. The measured single-run score difference remains uncertain; scope: verified capacity and tested precision boundary.

Comparison: Same source a35 on prior a32 control node, no stalls or send failures, different run time; base a37-A vs target-only MXFP4 C across independent quality gates. Later a37-C exact precision mapping and source fork#12 (#61985 target only).

Validation: Actual a37 A/C full GSM8K1273 vs1282/1319 (96.5% vs97.2%), needle32/32 both, long filler31/32 vs30/32, adjusted real AL3.414 vs3.406 (−0.2% within noise), zero garble. Source explicitly notes >86k independent precision risk; do not transfer SGLang FP4 synthetic-failing result to this vLLM route.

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

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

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

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_001} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0 --` | [029-engine-config.env](content/items/artifacts/029-engine-config.env) (line 8) |
| `WIKI_PATH_002` | `r2048-topkv3-a8cfg-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_002} IP=192.0.2.1 P_GEM=1 D_GEM=1 MC_PROTO=rdma SIM_ACCEPT_LEN=2.99` | [029-engine-config.env](content/items/artifacts/029-engine-config.env) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- No dedicated correctness tests above86k; source a35 serving measured long sessions but cannot prove extreme-context quality. Actual gate and capacity/config results retained.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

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
