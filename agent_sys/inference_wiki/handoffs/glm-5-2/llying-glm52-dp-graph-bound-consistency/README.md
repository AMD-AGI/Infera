# GLM-5.2 dp graph bound consistency

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:communication` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:allreduce` `main_propose:e2e` `model:glm-5-2` `moe:routed` `precision:mxfp4` `scope:di` `stage:d`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

November 3 SGLang v0.5.22 GLM-5.2 MXFP4 DI, two-node 1P(TP1×PP4)+1D(TP4/DP4), native AMD MI355X and RDMA. Deployment has audited six-file fix and differing ROCM700A communication choice in B versus C.

Original run identities: `A/B gates 1103T1331,1359,1416,1432,1449`, `C0/C gates 1103T1503,1519,1532`, `N0/N1/N1a gates 1103`, `B/C production 1103T1612,1703`, `scoreB`, `scoreC`, `E10 baseline`.

## Results

DP graph bound-sync removed garbled/bad-start outputs: E10 gate controls had 26 corrupt outputs in two 200-question rounds, while fix had 0/600; E11 original 53 garbled versus 0/400 with fix; no-MTP original 33 garbled versus 0/800 with fix/audit. Production E10+fix GSM8K 0.966, zero garbles/bad starts; E11+fix 0.969. Same-pair C104 3600 s scores: E10 50,797, E10+fix 51,477, E11+fix 53,609 tok/s/GPU (+4.1% versus prior fix arm). At matched busiest-rank 17 requests, decode step 45 to 42 ms. The score used simulated acceptance 2.99 and the independent real-acceptance gates.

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

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [003-fix.diff](content/items/artifacts/003-fix.diff)
- [004-run_verify.sh](content/items/artifacts/004-run_verify.sh)
- [005-audit_stats.py](content/items/artifacts/005-audit_stats.py)
- [021-0001-sglang-main-1ea5f8c6-dsa-graph-variant-dp-consistency.patch](content/items/artifacts/021-0001-sglang-main-1ea5f8c6-dsa-graph-variant-dp-consistency.patch)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `== run=${WIKI_PATH_001} window 2026-11-03 18:02:36 .. 2026-11-03 19:02:36` | [018-score-vfix-B.txt](content/items/artifacts/018-score-vfix-B.txt) (line 1) |
| `WIKI_PATH_002` | `== run=${WIKI_PATH_002} window 2026-11-03 19:31:19 .. 2026-11-03 20:31:19` | [019-score-vfix-C.txt](content/items/artifacts/019-score-vfix-C.txt) (line 1) |
| `WIKI_PATH_003` | `== run=${WIKI_PATH_003} window 2026-11-03 21:00:20 .. 2026-11-03 22:00:20` | [020-score-E10.txt](content/items/artifacts/020-score-E10.txt) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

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
