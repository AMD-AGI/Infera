# GLM-5.2 vLLM sorted exact decode topk

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:dsa-indexer` `main-kernel:top-k` `main_propose:analysis` `method:kernel-forge` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/kf_kernel_optimization/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 vLLM v0.34 ROCm MI355X P4D4 C104, target/draft tested exact top-k; Nov24. Actual long-tail rows can extend to 500–800k.

Original run identities: `a18-A`, `a18-B`, `a21-gate`, `a25-S-shadow`, `topk-prod3`.

## Results

Sorted-output v3 Triton exact top-k a18 matched same-node 53,730→54,484 tok/s/GPU (+1.40%); production-shape long-tail ~70 us/call. Earlier v1 slow whole-row path and v2 unordered indices worsened downstream sparse MLA; valid v3 sorts indices.

Comparison: a18 matched same node vLLM native top-k vs v3 sorted top-k. a25/S shadow compare uses production actual logits and separate gate; same selected values up to ties. Synthetic and current later-nightly throughput scope remains separate.

Validation: a18 initially AL3.407 appeared lower; a21 repeated gates and fit showed runaway max-length answers distort AL; all-layer Triton3.356 vs stock3.352 excluding runaway tokens. a25/S production shadow exact values, only tie-set differences; gate real AL3.481. Source actual shadow and probe logs retained.

### Retained output and validation examples

- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-summary.txt](content/items/artifacts/003-summary.txt)
- [004-health.txt](content/items/artifacts/004-health.txt)
- [005-window_tput.txt](content/items/artifacts/005-window_tput.txt)
- [006-kernel-dist-dp1.txt](content/items/artifacts/006-kernel-dist-dp1.txt)
- [007-score-a18-A.env](content/items/artifacts/007-score-a18-A.env)
- [008-config.txt](content/items/artifacts/008-config.txt)
- [009-score.txt](content/items/artifacts/009-score.txt)
- [010-summary.txt](content/items/artifacts/010-summary.txt)
- [011-health.txt](content/items/artifacts/011-health.txt)
- [012-gate.txt](content/items/artifacts/012-gate.txt)
- [013-probe-stats.out](content/items/artifacts/013-probe-stats.out)
- [014-longctx.out](content/items/artifacts/014-longctx.out)
- [015-window_tput.txt](content/items/artifacts/015-window_tput.txt)
- [016-kernel-dist-dp1.txt](content/items/artifacts/016-kernel-dist-dp1.txt)
- [017-score-a18-B.env](content/items/artifacts/017-score-a18-B.env)
- [018-config.txt](content/items/artifacts/018-config.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-config.txt](content/items/artifacts/001-config.txt)
- [007-score-a18-A.env](content/items/artifacts/007-score-a18-A.env)
- [008-config.txt](content/items/artifacts/008-config.txt)
- [017-score-a18-B.env](content/items/artifacts/017-score-a18-B.env)
- [018-config.txt](content/items/artifacts/018-config.txt)
- [023-score-a25-S.env](content/items/artifacts/023-score-a25-S.env)
- [024-gate_accept_fit.py](content/items/artifacts/024-gate_accept_fit.py)
- [025-gate_mix.py](content/items/artifacts/025-gate_mix.py)
- [026-test_topk_shadow.py](content/items/artifacts/026-test_topk_shadow.py)
- [027-bench_topk_prod.py](content/items/artifacts/027-bench_topk_prod.py)
- [028-score-a18-A.env](content/items/artifacts/028-score-a18-A.env)
- [029-score-a18-B.env](content/items/artifacts/029-score-a18-B.env)
- [030-score-a25-S.env](content/items/artifacts/030-score-a25-S.env)
- [034-engine-config.env](content/items/artifacts/034-engine-config.env)
- [046-engine-config.env](content/items/artifacts/046-engine-config.env)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `R = os.environ["WIKI_PATH_001"]` | [024-gate_accept_fit.py](content/items/artifacts/024-gate_accept_fit.py) (line 15) |
| `WIKI_PATH_002` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_002} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0 --` | [034-engine-config.env](content/items/artifacts/034-engine-config.env) (line 8) |
| `WIKI_PATH_003` | `2048-dplbkv14-gemm-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_003} IP=192.0.2.1 P_GEM=1 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [034-engine-config.env](content/items/artifacts/034-engine-config.env) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- Full per-request logits and trace raw not retained; actual shadow aggregates, gate and scored configs/results are committed.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-score.txt](content/items/artifacts/002-score.txt)
- [003-summary.txt](content/items/artifacts/003-summary.txt)
- [004-health.txt](content/items/artifacts/004-health.txt)
- [005-window_tput.txt](content/items/artifacts/005-window_tput.txt)
- [006-kernel-dist-dp1.txt](content/items/artifacts/006-kernel-dist-dp1.txt)
- [007-score-a18-A.env](content/items/artifacts/007-score-a18-A.env)
- [008-config.txt](content/items/artifacts/008-config.txt)
- [009-score.txt](content/items/artifacts/009-score.txt)
- [010-summary.txt](content/items/artifacts/010-summary.txt)
- [011-health.txt](content/items/artifacts/011-health.txt)
- [012-gate.txt](content/items/artifacts/012-gate.txt)
- [013-probe-stats.out](content/items/artifacts/013-probe-stats.out)
- [014-longctx.out](content/items/artifacts/014-longctx.out)
- [015-window_tput.txt](content/items/artifacts/015-window_tput.txt)
- [016-kernel-dist-dp1.txt](content/items/artifacts/016-kernel-dist-dp1.txt)
- [017-score-a18-B.env](content/items/artifacts/017-score-a18-B.env)
- [018-config.txt](content/items/artifacts/018-config.txt)
- [019-gate.txt](content/items/artifacts/019-gate.txt)
- [020-probe-stats.out](content/items/artifacts/020-probe-stats.out)
- [021-longctx.out](content/items/artifacts/021-longctx.out)
- [022-shadow-lines.txt](content/items/artifacts/022-shadow-lines.txt)
- [023-score-a25-S.env](content/items/artifacts/023-score-a25-S.env)
- [024-gate_accept_fit.py](content/items/artifacts/024-gate_accept_fit.py)
- [025-gate_mix.py](content/items/artifacts/025-gate_mix.py)
- [026-test_topk_shadow.py](content/items/artifacts/026-test_topk_shadow.py)
- [027-bench_topk_prod.py](content/items/artifacts/027-bench_topk_prod.py)
- [028-score-a18-A.env](content/items/artifacts/028-score-a18-A.env)
- [029-score-a18-B.env](content/items/artifacts/029-score-a18-B.env)
- [030-score-a25-S.env](content/items/artifacts/030-score-a25-S.env)
- [031-fit-1124-1915.txt](content/items/artifacts/031-fit-1124-1915.txt)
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
