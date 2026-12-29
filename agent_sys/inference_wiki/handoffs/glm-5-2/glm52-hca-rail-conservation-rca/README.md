# GLM-5.2 SGLang HCA rail conservation root-cause analysis of KV transfer loss

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:kv-transfer` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:analysis` `model:glm-5-2` `moe:routed` `scope:di` `stage:kv`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/rdma-mooncake/README.md).

## Purpose

Localize transport loss by socket crossing and rail.

## Run and environment

September 21–October 8 GLM-5.2 SGLang P8D8 MI355X, actual NUMA and per-rail RDMA diagnostic/matrix plus production transport reproduction. This source bundle has eight original run IDs and extensive raw matrices, including valid controls.

Original run identities: `repro-01`, `repro-02`, `fix-02`, `matrix gpu-numa-mechanism`, `cert-v3`.

## Results

Cross-NUMA P/D pair failure rate 56/1350 (4.148%), same NUMA 0/1438 in initial run. Host-memory multi-rail A/B showed receiver cross-socket case 197–221 Gb/s/rail with loss and ACK timeouts; single rail was clean. Later same-pair repro-02→fix-02 paired transfer failures 51→0. Raw certification still failed hard-counter-zero due residual ACK timeouts; no all-gates-pass or E2E optimization acceptance is claimed. Per-rail accounting and actual device/NIC mapping are the validated diagnostic outputs. The separate dedicated-NIC case fell from 38.59 to 28.25 GB/s with destination locality enabled (about −27%).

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

Recount failures by source and destination NUMA locality. Compare one rail with multi-rail fan-in. Match worker transfer errors to per-rail counters in repro-02 and fix-02.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-rail_conservation.py](content/items/artifacts/001-rail_conservation.py)
- [002-hca_mechanism.py](content/items/artifacts/002-hca_mechanism.py)
- [003-analyze_reproduction.py](content/items/artifacts/003-analyze_reproduction.py)
- [004-certify_results.py](content/items/artifacts/004-certify_results.py)
- [005-run_hostmem_numa_ab.py](content/items/artifacts/005-run_hostmem_numa_ab.py)
- [016-mooncake-dest-pinned-hca.diff](content/items/artifacts/016-mooncake-dest-pinned-hca.diff)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_002` | `"run": "${WIKI_PATH_002}",` | [009-summary.json](content/items/artifacts/009-summary.json) (line 170) |
| `WIKI_PATH_003` | `"run": "${WIKI_PATH_003}",` | [012-summary.json](content/items/artifacts/012-summary.json) (line 60) |
| `WIKI_PATH_004` | `"matrix": "${WIKI_PATH_004}",` | [013-certification.json](content/items/artifacts/013-certification.json) (line 158) |

## Limitations

Zero worker failures did not clear every hard counter. On dedicated NICs destination locality can reduce single-stream throughput.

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
- [017-REPORT.md](content/items/artifacts/017-REPORT.md)
- [018-PROGRESS-20261111.md](content/items/artifacts/018-PROGRESS-20261111.md)
