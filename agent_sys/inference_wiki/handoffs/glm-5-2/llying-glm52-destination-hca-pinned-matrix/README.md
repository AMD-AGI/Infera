# GLM-5.2 destination hca pinned matrix

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:kv-transfer` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `model:glm-5-2` `moe:routed` `precision:mxfp4` `scope:di` `stage:kv`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/rdma-mooncake/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

October 6 historical SGLang/Mooncake GLM-5.2 MI355X topology with receiver NUMA crossing and multi-rail fan-in. Exact per-case GPU ordering, pattern, destination affinity and wave counters in matrix data.

Original run identities: `cert-v3 all-pairs 64`, `fanin8-v3 32 concurrent cases`, `fanin4-v2 control`.

## Results

Raw transport matrix cert-v3 independently checked all 64/64 cases passed with verified data, zero CQE12 and zero wave ACK timeouts; fanin8-v3 32/32 passed/verified and zero wave ACK timeouts. Compared with fanin4-v2 only 16/32 cases passed because wave ACK counters were 34,509 and 16,774 in the offending waves. Specific dest-pinned HCA intervention qualifies the tested transport microbench. Production fix-02 had 0 paired transfer failures but only 21/22 certification gates (residual ACK counter), so no full serving certification or isolated throughput rating.

Comparison: Compare v2 unrestricted fan-in and v3 destination-pinned HCA transport under measured matrix geometry. cert-v3 covers all 64 rank pairs; fanin8-v3 stresses concurrent larger fan-in. Counter scope is per-wave; do not multiply wave counters by each repeated case row.

Validation: Read matrix/cert-v3 and fanin8-v3 raw summary JSON: passed=true, verified=true for all 64 and 32; zero CQE12 and wave counters actual. Baseline v2 16/32 passed, all verified data but residual errors. Qualify demonstrated transport path only. Original implementation patch, scripts and per-case outputs in committed source.

### Retained output and validation examples

- [002-summary.json](content/items/artifacts/002-summary.json)
- [003-summary.json](content/items/artifacts/003-summary.json)
- [004-summary.json](content/items/artifacts/004-summary.json)
- [005-result.json](content/items/artifacts/005-result.json)
- [009-certify_results.py](content/items/artifacts/009-certify_results.py)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [007-run_concurrent_matrix.py](content/items/artifacts/007-run_concurrent_matrix.py)
- [008-run_pair_matrix.py](content/items/artifacts/008-run_pair_matrix.py)
- [009-certify_results.py](content/items/artifacts/009-certify_results.py)
- [010-mooncake-dest-pinned-hca.diff](content/items/artifacts/010-mooncake-dest-pinned-hca.diff)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `"agentx_run": "${WIKI_PATH_001}",` | [011-certification.json](content/items/artifacts/011-certification.json) (line 2) |
| `WIKI_PATH_002` | `"matrix": "${WIKI_PATH_002}",` | [011-certification.json](content/items/artifacts/011-certification.json) (line 158) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-contract.json](content/items/artifacts/001-contract.json)
- [002-summary.json](content/items/artifacts/002-summary.json)
- [003-summary.json](content/items/artifacts/003-summary.json)
- [004-summary.json](content/items/artifacts/004-summary.json)
- [005-result.json](content/items/artifacts/005-result.json)
- [006-verify.json](content/items/artifacts/006-verify.json)
- [007-run_concurrent_matrix.py](content/items/artifacts/007-run_concurrent_matrix.py)
- [008-run_pair_matrix.py](content/items/artifacts/008-run_pair_matrix.py)
- [009-certify_results.py](content/items/artifacts/009-certify_results.py)
- [010-mooncake-dest-pinned-hca.diff](content/items/artifacts/010-mooncake-dest-pinned-hca.diff)
- [011-certification.json](content/items/artifacts/011-certification.json)
