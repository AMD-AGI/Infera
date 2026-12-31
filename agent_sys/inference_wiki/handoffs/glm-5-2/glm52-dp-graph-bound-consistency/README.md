# GLM-5.2 SGLang DP graph-bound synchronization and output correctness

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:communication` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:allreduce` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:d`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Verify that DP ranks agree on graph variant bounds.

## Run and environment

November 3 SGLang v0.5.22 GLM-5.2 MXFP4 DI, two-node 1P(TP1×PP4)+1D(TP4/DP4), native AMD MI355X and RDMA. Deployment has audited six-file fix and differing ROCM700A communication choice in B versus C.

Original run identities: `A/B gates 1103T1331,1359,1416,1432,1449`, `C0/C gates 1103T1503,1519,1532`, `N0/N1/N1a gates 1103`, `B/C production 1103T1612,1703`, `scoreB`, `scoreC`, `E10 baseline`.

## Results

DP graph bound-sync removed garbled/bad-start outputs: E10 gate controls had 26 corrupt outputs in two 200-question rounds, while fix had 0/600; E11 original 53 garbled versus 0/400 with fix; no-MTP original 33 garbled versus 0/800 with fix/audit. Production E10+fix GSM8K 0.966, zero garbles/bad starts; E11+fix 0.969. Same-pair C104 3600 s scores: E10 50,797, E10+fix 51,477, E11+fix 53,609 tok/s/GPU (+4.1% versus prior fix arm). At matched busiest-rank 17 requests, decode step 45 to 42 ms. Both B and C used simulated acceptance 2.99 for scoring. Their native mean acceptance lengths were only 1.22 and 1.23 because the PTPC draft MoE was broken despite correct target outputs. The later #45800 backport restored native acceptance to 3.60. The timing comparison cannot predict native throughput.

Comparison: Alternating A/B capped-pool correctness gates; C0/C E11 positive control and fix; N0/N1/N1a no-MTP mechanism control; uncapped B/C production gates and same-node score B/C with E10 baseline. Only the B/C difference attributes E11 gain; baseline-to-C bundles changes.

Validation: Persisted results/judge.txt checks active file hashes, actual environment, no dual graph in TARGET_VERIFY, smoke, long context and all test criteria. Raw probe JSONL GZ and per-arm review files survive. Original script and patch of graph consistency are present. The experimental report states real-acceptance gates, 1,319-question native gate and lm-eval.

### Retained output and validation examples

- [006-judge.txt](content/items/artifacts/006-judge.txt)
- [007-verify.out](content/items/artifacts/007-verify.out)
- [008-arm-A-gate-1103T1359.probe.jsonl.gz](content/items/artifacts/008-arm-A-gate-1103T1359.probe.jsonl.gz)
- [009-arm-A-gate-1103T1432.probe.jsonl.gz](content/items/artifacts/009-arm-A-gate-1103T1432.probe.jsonl.gz)
- [010-arm-B-gate-1103T1331.probe.jsonl.gz](content/items/artifacts/010-arm-B-gate-1103T1331.probe.jsonl.gz)
- [011-arm-B-gate-1103T1416.probe.jsonl.gz](content/items/artifacts/011-arm-B-gate-1103T1416.probe.jsonl.gz)
- [012-arm-B-gate-1103T1449.probe.jsonl.gz](content/items/artifacts/012-arm-B-gate-1103T1449.probe.jsonl.gz)
- [013-arm-C0-e11-1103T1503.probe.jsonl.gz](content/items/artifacts/013-arm-C0-e11-1103T1503.probe.jsonl.gz)
- [014-arm-C-gate-1103T1519.probe.jsonl.gz](content/items/artifacts/014-arm-C-gate-1103T1519.probe.jsonl.gz)
- [015-arm-C-gate-1103T1532.probe.jsonl.gz](content/items/artifacts/015-arm-C-gate-1103T1532.probe.jsonl.gz)
- [016-arm-B-prod-1103T1612.probe.jsonl.gz](content/items/artifacts/016-arm-B-prod-1103T1612.probe.jsonl.gz)
- [017-arm-C-prod-1103T1703.probe.jsonl.gz](content/items/artifacts/017-arm-C-prod-1103T1703.probe.jsonl.gz)
- [018-score-vfix-B.txt](content/items/artifacts/018-score-vfix-B.txt)
- [019-score-vfix-C.txt](content/items/artifacts/019-score-vfix-C.txt)
- [020-score-E10.txt](content/items/artifacts/020-score-E10.txt)

## Reproduction

Compare the E10, E11 and no-MTP native probe families with and without bound synchronization. Recount garbles and bad starts. Check the active communication choice before comparing C104 scores.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

The verification package's configuration that `004-run_verify.sh` reads is in `content/items/code/`: the nine arms, the E10 recipe, the capped-pool gate and the fix mounts under `config/`, the base-file MD5s under `patches/`, and the criteria its judge applied. The files they mount are rebuilt from shipped patches: `003-fix.diff` on the six decode base files, and the four prefill files with [pp-chunk-wait.patch](../pp-chunk-wait-native-gate/content/items/code/pp-chunk-wait.patch), [evict-headroom.patch](../prefill-evict-headroom-c104/content/items/code/evict-headroom.patch) and [hicache-backup-quota.patch](../hicache-backup-quota-c104/content/items/code/hicache-backup-quota.patch); each reproduces the package's mounted file byte for byte from a base that matches `BASE_MD5SUMS`. The package's probes are identical to [010-gsm8k_probe.py](../glm52-topk-v2-stock-path/content/items/artifacts/010-gsm8k_probe.py) and [011-longctx_probe.py](../glm52-topk-v2-stock-path/content/items/artifacts/011-longctx_probe.py). This is enough to read what each arm ran and how it was judged, and to rebuild its engine settings and mounted files. It is not enough to re-run the suite: the runner scripts (`verify_suite.sh`, `run_unit.sh`, `judge.py`, `pd_perf_chain.sh`, `score_summary.sh` and their helpers), the site template, the deployment kit, the two tuned GEMM tables, the N1a audit runner and the KernelForge decode overlay of the KF-on arms (all except N0, N1 and N1a, which switch it off) are not shipped.

### Retained execution inputs

- [003-fix.diff](content/items/artifacts/003-fix.diff)
- [004-run_verify.sh](content/items/artifacts/004-run_verify.sh)
- [005-audit_stats.py](content/items/artifacts/005-audit_stats.py)
- [021-0001-sglang-main-1ea5f8c6-dsa-graph-variant-dp-consistency.patch](content/items/artifacts/021-0001-sglang-main-1ea5f8c6-dsa-graph-variant-dp-consistency.patch)
- [Verification arms, recipes and fix mounts](content/items/code/config/)
- [Base-file MD5s](content/items/code/patches/BASE_MD5SUMS)
- [Verification criteria](content/items/code/verification-criteria.md)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `== run=${WIKI_PATH_001} window 2026-11-03 18:02:36 .. 2026-11-03 19:02:36` | [018-score-vfix-B.txt](content/items/artifacts/018-score-vfix-B.txt) (line 1) |
| `WIKI_PATH_002` | `== run=${WIKI_PATH_002} window 2026-11-03 19:31:19 .. 2026-11-03 20:31:19` | [019-score-vfix-C.txt](content/items/artifacts/019-score-vfix-C.txt) (line 1) |
| `WIKI_PATH_003` | `== run=${WIKI_PATH_003} window 2026-11-03 21:00:20 .. 2026-11-03 22:00:20` | [020-score-E10.txt](content/items/artifacts/020-score-E10.txt) (line 1) |

## Limitations

The E10 and E11 production arms also differ in communication settings. The strongest direct comparison is output integrity within each family.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [003-fix.diff](content/items/artifacts/003-fix.diff)
- [004-run_verify.sh](content/items/artifacts/004-run_verify.sh)
- [005-audit_stats.py](content/items/artifacts/005-audit_stats.py)
- [006-judge.txt](content/items/artifacts/006-judge.txt)
- [007-verify.out](content/items/artifacts/007-verify.out)
- [008-arm-A-gate-1103T1359.probe.jsonl.gz](content/items/artifacts/008-arm-A-gate-1103T1359.probe.jsonl.gz)
- [009-arm-A-gate-1103T1432.probe.jsonl.gz](content/items/artifacts/009-arm-A-gate-1103T1432.probe.jsonl.gz)
- [010-arm-B-gate-1103T1331.probe.jsonl.gz](content/items/artifacts/010-arm-B-gate-1103T1331.probe.jsonl.gz)
- [011-arm-B-gate-1103T1416.probe.jsonl.gz](content/items/artifacts/011-arm-B-gate-1103T1416.probe.jsonl.gz)
- [012-arm-B-gate-1103T1449.probe.jsonl.gz](content/items/artifacts/012-arm-B-gate-1103T1449.probe.jsonl.gz)
- [013-arm-C0-e11-1103T1503.probe.jsonl.gz](content/items/artifacts/013-arm-C0-e11-1103T1503.probe.jsonl.gz)
- [014-arm-C-gate-1103T1519.probe.jsonl.gz](content/items/artifacts/014-arm-C-gate-1103T1519.probe.jsonl.gz)
- [015-arm-C-gate-1103T1532.probe.jsonl.gz](content/items/artifacts/015-arm-C-gate-1103T1532.probe.jsonl.gz)
- [016-arm-B-prod-1103T1612.probe.jsonl.gz](content/items/artifacts/016-arm-B-prod-1103T1612.probe.jsonl.gz)
- [017-arm-C-prod-1103T1703.probe.jsonl.gz](content/items/artifacts/017-arm-C-prod-1103T1703.probe.jsonl.gz)
- [018-score-vfix-B.txt](content/items/artifacts/018-score-vfix-B.txt)
- [019-score-vfix-C.txt](content/items/artifacts/019-score-vfix-C.txt)
- [020-score-E10.txt](content/items/artifacts/020-score-E10.txt)
- [021-0001-sglang-main-1ea5f8c6-dsa-graph-variant-dp-consistency.patch](content/items/artifacts/021-0001-sglang-main-1ea5f8c6-dsa-graph-variant-dp-consistency.patch)
- [PTPC acceptance and independent correction](content/items/artifacts/022-acceptance-scope.txt)
