# GLM-5.2 mooncake same node rdma loopback

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:kv-transfer` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:e2e` `model:glm-5-2` `moe:routed` `precision:mxfp4` `scope:di` `stage:kv`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

November 5 SGLang GLM-5.2 v0.5.22, single-node MI355X 4P4D GPUs0–3→4–7, C104 K3 SIM2.99 for measured score with independent true gates. Affected Mooncake faae8dd4 transfer route.

Original run identities: `HIP same-node C104`, `nohip 1500s screen`, `arm-C-prod-ptpcfix-nohip-1105T0750`, `nohip full3600`, `nohip n0433 repeat`.

## Results

Loaded single-node HIP KV transfer yielded C104 40,807 tok/s/GPU, P full-chunk beat 572 ms, KV transfer 3.14s at0.99 GB/s, D alloc 6.93s. Setting the actually supported MC_DISABLE_HIP=1 made RDMA same-NIC loopback active. Preliminary 1500s observation had beat322ms, transfer1.86s/1.52GB/s, alloc2.75s. Final 3600s gated run 53,209 tok/s/GPU, versus two-node53,666; second no-HIP node53,057. Independent actual gate 0.970, real accept3.62, lm-eval strict0.9682/flexible0.9689. Idle microbench HIP 62.7 GB/s, RDMA30–34 GB/s, so live workload evidence drives choice.

Comparison: Same-node HIP-priority reproduction versus configured actual RDMA loopback; verify transport with rail flow and same node/rank layout. Compare equal 3600s no-HIP run to HIP baseline and separate 1500s mechanism probe; confirm independent other node no-HIP repeat and two-node reference. Source reports node swaps and alternative kit not solving.

Validation: Surviving raw 200-question no-HIP gate and 16K/100K files plus effective arm config, score text from baseline/1500s/full run/second node. Exact output count from gate can be recounted. User agreed original gate and independent true acceptance exists. Raw detailed transfer trace may be external; final bounded run record survives.

### Retained output and validation examples

- [001-score-Cptpcfix-1node.txt](content/items/artifacts/001-score-Cptpcfix-1node.txt)
- [002-score-nohip-1node.txt](content/items/artifacts/002-score-nohip-1node.txt)
- [003-score-nohip-1node-full.txt](content/items/artifacts/003-score-nohip-1node-full.txt)
- [004-score-nohip-n0433-c104.txt](content/items/artifacts/004-score-nohip-n0433-c104.txt)
- [006-arm-C-prod-ptpcfix-nohip-1105T0750.probe.jsonl.gz](content/items/artifacts/006-arm-C-prod-ptpcfix-nohip-1105T0750.probe.jsonl.gz)
- [007-arm-C-prod-ptpcfix-nohip-1105T0750.longctx-1-16000.jsonl.gz](content/items/artifacts/007-arm-C-prod-ptpcfix-nohip-1105T0750.longctx-1-16000.jsonl.gz)
- [008-arm-C-prod-ptpcfix-nohip-1105T0750.longctx-2-100000.jsonl.gz](content/items/artifacts/008-arm-C-prod-ptpcfix-nohip-1105T0750.longctx-2-100000.jsonl.gz)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [005-arm-C-prod-ptpcfix-nohip.env](content/items/artifacts/005-arm-C-prod-ptpcfix-nohip.env)
- [010-mc_stream_repro.py](content/items/artifacts/010-mc_stream_repro.py)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `== run=${WIKI_PATH_001} window 2026-11-05 03:13:43 .. 2026-11-05 04:13:43` | [001-score-Cptpcfix-1node.txt](content/items/artifacts/001-score-Cptpcfix-1node.txt) (line 1) |
| `WIKI_PATH_002` | `== run=${WIKI_PATH_002} window 2026-11-05 06:35:48 .. 2026-11-05 07:00:48` | [002-score-nohip-1node.txt](content/items/artifacts/002-score-nohip-1node.txt) (line 1) |
| `WIKI_PATH_003` | `== run=${WIKI_PATH_003} window 2026-11-05 08:30:35 .. 2026-11-05 09:30:35` | [003-score-nohip-1node-full.txt](content/items/artifacts/003-score-nohip-1node-full.txt) (line 1) |
| `WIKI_PATH_004` | `== run=${WIKI_PATH_004} window 2026-11-05 14:23:07 .. 2026-11-05 15:23:07` | [004-score-nohip-n0433-c104.txt](content/items/artifacts/004-score-nohip-n0433-c104.txt) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-score-Cptpcfix-1node.txt](content/items/artifacts/001-score-Cptpcfix-1node.txt)
- [002-score-nohip-1node.txt](content/items/artifacts/002-score-nohip-1node.txt)
- [003-score-nohip-1node-full.txt](content/items/artifacts/003-score-nohip-1node-full.txt)
- [004-score-nohip-n0433-c104.txt](content/items/artifacts/004-score-nohip-n0433-c104.txt)
- [005-arm-C-prod-ptpcfix-nohip.env](content/items/artifacts/005-arm-C-prod-ptpcfix-nohip.env)
- [006-arm-C-prod-ptpcfix-nohip-1105T0750.probe.jsonl.gz](content/items/artifacts/006-arm-C-prod-ptpcfix-nohip-1105T0750.probe.jsonl.gz)
- [007-arm-C-prod-ptpcfix-nohip-1105T0750.longctx-1-16000.jsonl.gz](content/items/artifacts/007-arm-C-prod-ptpcfix-nohip-1105T0750.longctx-1-16000.jsonl.gz)
- [008-arm-C-prod-ptpcfix-nohip-1105T0750.longctx-2-100000.jsonl.gz](content/items/artifacts/008-arm-C-prod-ptpcfix-nohip-1105T0750.longctx-2-100000.jsonl.gz)
- [010-mc_stream_repro.py](content/items/artifacts/010-mc_stream_repro.py)
