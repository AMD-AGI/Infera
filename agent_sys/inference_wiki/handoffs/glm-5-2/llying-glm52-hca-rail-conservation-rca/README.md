# GLM-5.2 hca rail conservation rca

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:kv-transfer` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `model:glm-5-2` `moe:routed` `precision:mxfp4` `role:diagnostic` `scope:di` `stage:kv`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/rdma-mooncake/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

September 21–October 8 GLM-5.2 SGLang P8D8 MI355X, actual NUMA and per-rail RDMA diagnostic/matrix plus production transport reproduction. This source bundle has eight original run IDs and extensive raw matrices, including valid controls.

Original run identities: `repro-01`, `repro-02`, `fix-02`, `matrix gpu-numa-mechanism`, `cert-v3`.

## Results

Cross-NUMA P/D pair failure rate 56/1350 (4.148%), same NUMA 0/1438 in initial run. Host-memory multi-rail A/B showed receiver cross-socket case 197–221 Gb/s/rail with loss and ACK timeouts; single rail was clean. Later same-pair repro-02→fix-02 paired transfer failures 51→0. Raw certification still failed hard-counter-zero due residual ACK timeouts; no all-gates-pass or E2E optimization acceptance is claimed. Per-rail accounting and actual device/NIC mapping are the validated diagnostic outputs.

Comparison: Match P/D rank pairs by router/bootstrap room; compare observed failures and physical sender TX / receiver MAC RX / RDMA accepted counters; hold topology constant and isolate receiver host-memory NUMA, rail fan-in, device affinity. Retain comparable case-level matrix outputs and declared counter scope.

Validation: Actual repro-02 summary has 51 paired transfer failures and reproduced=true; fix-02 has 0 and reproduced=false. Fix-02 certification has passed=false and only agentx-hca-hard-counters-zero failed (21/22 gates); source supports specific transfer fault fix and diagnostic, not complete pass. Raw matrix summary, counter delta and rail-conservation output persist; source includes original chosen patch and exact diagnostic scripts.

### Retained output and validation examples

- [004-certify_results.py](content/items/artifacts/004-certify_results.py)
- [006-summary.json](content/items/artifacts/006-summary.json)
- [007-summary.csv](content/items/artifacts/007-summary.csv)
- [008-summary.json](content/items/artifacts/008-summary.json)
- [009-summary.json](content/items/artifacts/009-summary.json)
- [012-summary.json](content/items/artifacts/012-summary.json)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-rail_conservation.py](content/items/artifacts/001-rail_conservation.py)
- [002-hca_mechanism.py](content/items/artifacts/002-hca_mechanism.py)
- [003-analyze_reproduction.py](content/items/artifacts/003-analyze_reproduction.py)
- [004-certify_results.py](content/items/artifacts/004-certify_results.py)
- [005-run_hostmem_numa_ab.py](content/items/artifacts/005-run_hostmem_numa_ab.py)
- [016-mooncake-dest-pinned-hca.diff](content/items/artifacts/016-mooncake-dest-pinned-hca.diff)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_002` | `"run": "${WIKI_PATH_002}",` | [009-summary.json](content/items/artifacts/009-summary.json) (line 170) |
| `WIKI_PATH_003` | `"run": "${WIKI_PATH_003}",` | [012-summary.json](content/items/artifacts/012-summary.json) (line 60) |
| `WIKI_PATH_004` | `"matrix": "${WIKI_PATH_004}",` | [013-certification.json](content/items/artifacts/013-certification.json) (line 158) |
| `WIKI_RUNTIME_DIR` | `runtime_dir = os.environ["WIKI_RUNTIME_DIR"]` | [005-run_hostmem_numa_ab.py](content/items/artifacts/005-run_hostmem_numa_ab.py) (line 68) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-rail_conservation.py](content/items/artifacts/001-rail_conservation.py)
- [002-hca_mechanism.py](content/items/artifacts/002-hca_mechanism.py)
- [003-analyze_reproduction.py](content/items/artifacts/003-analyze_reproduction.py)
- [004-certify_results.py](content/items/artifacts/004-certify_results.py)
- [005-run_hostmem_numa_ab.py](content/items/artifacts/005-run_hostmem_numa_ab.py)
- [006-summary.json](content/items/artifacts/006-summary.json)
- [007-summary.csv](content/items/artifacts/007-summary.csv)
- [008-summary.json](content/items/artifacts/008-summary.json)
- [009-summary.json](content/items/artifacts/009-summary.json)
- [010-failure-rank-pairs.csv](content/items/artifacts/010-failure-rank-pairs.csv)
- [011-hca-counter-deltas.csv](content/items/artifacts/011-hca-counter-deltas.csv)
- [012-summary.json](content/items/artifacts/012-summary.json)
- [013-certification.json](content/items/artifacts/013-certification.json)
- [014-rail-conservation.txt](content/items/artifacts/014-rail-conservation.txt)
- [015-hca-counter-deltas.csv](content/items/artifacts/015-hca-counter-deltas.csv)
- [016-mooncake-dest-pinned-hca.diff](content/items/artifacts/016-mooncake-dest-pinned-hca.diff)
- [017-REPORT.zh-CN.md](content/items/artifacts/017-REPORT.zh-CN.md)
- [018-PROGRESS-20261111.zh-CN.md](content/items/artifacts/018-PROGRESS-20261111.zh-CN.md)
