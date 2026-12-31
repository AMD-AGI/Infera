# GLM-5.2 SGLang same-node KV transfer over RDMA loopback versus HIP

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:kv-transfer` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:kv`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Compare loaded HIP and same-node RDMA loopback for KV transfer.

## Run and environment

November 5 SGLang GLM-5.2 v0.5.22, single-node MI355X 4P4D GPUs 0–3→4–7, C104 K3 SIM 2.99 for measured score with independent true gates. Affected Mooncake faae8dd4 transfer route.

Original run identities: `HIP same-node C104`, `nohip 1500s screen`, `arm-C-prod-ptpcfix-nohip-1105T0750`, `nohip full3600`, `nohip n0433 repeat`.

## Results

Loaded single-node HIP KV transfer yielded C104 40,807 tok/s/GPU, P full-chunk beat 572 ms, KV transfer 3.14s at 0.99 GB/s, D alloc 6.93s. Setting the actually supported MC_DISABLE_HIP=1 made RDMA same-NIC loopback active. Preliminary 1500s observation had beat 322ms, transfer 1.86s/1.52GB/s, alloc 2.75s. Final 3600s gated run 53,209 tok/s/GPU, versus two-node 53,666; second no-HIP node 53,057. Independent actual gate 0.970, real accept 3.62, lm-eval strict 0.9682/flexible 0.9689. Idle microbench HIP 62.7 GB/s, RDMA 30–34 GB/s, so live workload evidence drives choice.

Comparison: Same-node HIP-priority reproduction versus configured actual RDMA loopback; verify transport with rail flow and same node/rank layout. Compare equal 3600s no-HIP run to HIP baseline and separate 1500s mechanism probe; confirm independent other node no-HIP repeat and two-node reference. Source reports node swaps and alternative kit not solving.

Validation: Surviving raw 1,319-question no-HIP production gate (1,279 correct, 0.970; 0 garbled; 17 length caps) and 16K×128/100K×32 long-context files (127/128 and 31/32 correct, 0 garbled), plus effective arm config, score text from baseline/1500s/full run/second node. The source records this production correctness suite as passed (0.970, lm-eval 0.9682/0.9689, real acceptance length 3.62). Raw detailed transfer trace may be external; final bounded run record survives.

### Retained output and validation examples

- [001-score-Cptpcfix-1node.txt](content/items/artifacts/001-score-Cptpcfix-1node.txt)
- [002-score-nohip-1node.txt](content/items/artifacts/002-score-nohip-1node.txt)
- [003-score-nohip-1node-full.txt](content/items/artifacts/003-score-nohip-1node-full.txt)
- [004-score-nohip-n0433-c104.txt](content/items/artifacts/004-score-nohip-n0433-c104.txt)
- [006-arm-C-prod-ptpcfix-nohip-1105T0750.probe.jsonl.gz](content/items/artifacts/006-arm-C-prod-ptpcfix-nohip-1105T0750.probe.jsonl.gz)
- [007-arm-C-prod-ptpcfix-nohip-1105T0750.longctx-1-16000.jsonl.gz](content/items/artifacts/007-arm-C-prod-ptpcfix-nohip-1105T0750.longctx-1-16000.jsonl.gz)
- [008-arm-C-prod-ptpcfix-nohip-1105T0750.longctx-2-100000.jsonl.gz](content/items/artifacts/008-arm-C-prod-ptpcfix-nohip-1105T0750.longctx-2-100000.jsonl.gz)

## Reproduction

Verify the Mooncake revision reads MC_DISABLE_HIP. Confirm the selected NIC pair in both workers. Compare transfer rate and P beat during load, keeping the 1,500-second screen separate from full scores.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [005-arm-C-prod-ptpcfix-nohip.env](content/items/artifacts/005-arm-C-prod-ptpcfix-nohip.env)
- [010-mc_stream_repro.py](content/items/artifacts/010-mc_stream_repro.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `== run=${WIKI_PATH_001} window 2026-11-05 03:13:43 .. 2026-11-05 04:13:43` | [001-score-Cptpcfix-1node.txt](content/items/artifacts/001-score-Cptpcfix-1node.txt) (line 1) |
| `WIKI_PATH_002` | `== run=${WIKI_PATH_002} window 2026-11-05 06:35:48 .. 2026-11-05 07:00:48` | [002-score-nohip-1node.txt](content/items/artifacts/002-score-nohip-1node.txt) (line 1) |
| `WIKI_PATH_003` | `== run=${WIKI_PATH_003} window 2026-11-05 08:30:35 .. 2026-11-05 09:30:35` | [003-score-nohip-1node-full.txt](content/items/artifacts/003-score-nohip-1node-full.txt) (line 1) |
| `WIKI_PATH_004` | `== run=${WIKI_PATH_004} window 2026-11-05 14:23:07 .. 2026-11-05 15:23:07` | [004-score-nohip-n0433-c104.txt](content/items/artifacts/004-score-nohip-n0433-c104.txt) (line 1) |

## Limitations

Idle HIP copies were faster on this node. The loaded result depended on the actual same-NIC route.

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
