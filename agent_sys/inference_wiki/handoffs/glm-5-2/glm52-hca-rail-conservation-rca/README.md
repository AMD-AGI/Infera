# GLM-5.2 SGLang HCA rail conservation root-cause analysis of KV transfer loss and destination-pinned HCA fan-in matrices

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:kv-transfer` `engine:sglang` `evidence:e2e-unverified` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:analysis` `model:glm-5-2` `moe:routed` `scope:di` `stage:kv`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/rdma-mooncake/README.md).

## Purpose

Localize transport loss by socket crossing and rail. Check destination-pinned HCA routing across fan-in patterns.

## Run and environment

September 21–October 8 GLM-5.2 SGLang P8D8 MI355X, actual NUMA and per-rail RDMA diagnostic/matrix plus production transport reproduction. This source bundle has eight original run IDs and extensive raw matrices, including valid controls.

Destination-pinned HCA matrices: October 6 historical SGLang/Mooncake GLM-5.2 MI355X topology with receiver NUMA crossing and multi-rail fan-in. Exact per-case GPU ordering, pattern, destination affinity and wave counters in matrix data.

Original run identities: `repro-01`, `repro-02`, `fix-02`, `matrix gpu-numa-mechanism`, `cert-v3`.

Destination-pinned HCA matrix run identities: `cert-v3 all-pairs 64`, `fanin4-v3 16 cases`, `fanin8-v3 32 concurrent cases`, `fanin4-v2 control`, `repro-02 C80 control`, `fix-02 C80`.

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
- [020-summary.json](content/items/artifacts/020-summary.json)
- [021-summary.json](content/items/artifacts/021-summary.json)
- [022-result.json](content/items/artifacts/022-result.json)
- [026-summary.json](content/items/artifacts/026-summary.json)

### Additional measured scope

Destination-pinned HCA (v3 image) transport matrices on cluster A: cert-v3 passed all 64 rank pairs with verified data, zero CQE12 and zero wave ACK timeouts; fanin4-v3 (four senders into one destination GPU) passed 16/16 and fanin8-v3 (eight senders) passed 32/32, both with zero wave ACK timeouts. In the matched fanin4-v2 control on the v2 image, auto HCA selection over the destination NUMA node's four NICs passed 0/16 (wave ACK timeouts 34,509 and 16,774, with receive-NIC drops), while destination-local selection through one NIC per GPU passed 16/16. Pinning lowered per-destination-GPU ingress from 51–55 GB/s to about 41 GB/s from a same-socket sender and 33 GB/s cross-socket. In production on the same node pair, fix-02 had 0 paired transfer failures against 51 in repro-02 (P8D8 C80, 1,200 s, one run each) and passed 21 of 22 certification gates; the failed gate counted 20 residual sender ACK timeouts.

Comparison: Fan-in-4 matrices with the same geometry and node pair: fanin4-v2 auto HCA selection (control) and destination-local on the v2 image versus fanin4-v3 destination-pinned auto on the v3 image. cert-v3 covers all 64 rank pairs in eight permutation waves; fanin8-v3 drives eight senders into one destination GPU per wave. Production repro-02 (base image) versus fix-02 (v3) used the same P8D8 C80 1,200 s contract and node pair, one run each. Counter scope is per wave; do not multiply wave counters by each repeated case row.

Validation: Raw matrix summary JSON: cert-v3 64/64, fanin4-v3 16/16 and fanin8-v3 32/32 have passed=true and verified=true with zero CQE12 and zero wave ACK timeouts. The fanin4-v2 auto arm verified its data but failed the wave hard-counter gate in all 16 cases; the destination-local arm passed 16/16. certification.json combines cert-v3 with fix-02 and fails only agentx-hca-hard-counters-zero (tx_rdma_ack_timeout 20), so neither full serving certification nor a throughput rating is claimed. The rated experience is mooncake-destination-affinity-kv-transfer-02 (canonical Handoff cross-rank-fix); Handoff glm52-hca-rail-conservation-rca retains these first-hand matrices, certification and scripts and links the patch published with cross-rank-fix.

## Reproduction

Recount failures by source and destination NUMA locality. Compare one rail with multi-rail fan-in. Match worker transfer errors to per-rail counters in repro-02 and fix-02.

Replay the matrix by GPU order and NUMA crossing. Compare verified contents, CQE12 and wave ACK deltas on cert-v3, fanin4-v3 and fanin8-v3, and compare fanin4-v3 with the fanin4-v2 control of the same geometry. Inspect production counters separately.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-rail_conservation.py](content/items/artifacts/001-rail_conservation.py)
- [002-hca_mechanism.py](content/items/artifacts/002-hca_mechanism.py)
- [003-analyze_reproduction.py](content/items/artifacts/003-analyze_reproduction.py)
- [004-certify_results.py](content/items/artifacts/004-certify_results.py)
- [005-run_hostmem_numa_ab.py](content/items/artifacts/005-run_hostmem_numa_ab.py)
- [024-run_concurrent_matrix.py](content/items/artifacts/024-run_concurrent_matrix.py)
- [025-run_pair_matrix.py](content/items/artifacts/025-run_pair_matrix.py)
- [03-mooncake-dest-pinned-hca.patch](../../_pd-archive/assets/handbook/handoffs/cross-rank-fix/items/code/03-mooncake-dest-pinned-hca.patch): the destination-pinned HCA patch, byte-identical to the original that SOURCE.json records, published with [cross-rank-fix](../cross-rank-fix/README.md)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_002` | `"run": "${WIKI_PATH_002}",` | [009-summary.json](content/items/artifacts/009-summary.json) (line 24) |
| `WIKI_PATH_003` | `"run": "${WIKI_PATH_003}",` | [012-summary.json](content/items/artifacts/012-summary.json) (line 24) |
| `WIKI_PATH_004` | `"matrix": "${WIKI_PATH_004}",` | [013-certification.json](content/items/artifacts/013-certification.json) (line 28) |

## Limitations

Zero worker failures did not clear every hard counter. On dedicated NICs destination locality can reduce single-stream throughput.

Production fix-02 still failed the ACK-timeout certification gate (20 residual sender ACK timeouts with no transfer errors). Pinning capped per-destination-GPU ingress at about 41 GB/s from a same-socket sender and 33 GB/s cross-socket on this topology; the source reports that the C80 KV rate stayed far below the cap. A dedicated-NIC topology can trade transfer bandwidth for the destination-local mapping.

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
- [03-mooncake-dest-pinned-hca.patch](../../_pd-archive/assets/handbook/handoffs/cross-rank-fix/items/code/03-mooncake-dest-pinned-hca.patch): the destination-pinned HCA patch, byte-identical to the original that SOURCE.json records, published with [cross-rank-fix](../cross-rank-fix/README.md)
- [017-REPORT.md](content/items/artifacts/017-REPORT.md)
- [018-PROGRESS-20261111.md](content/items/artifacts/018-PROGRESS-20261111.md)
- [019-contract.json](content/items/artifacts/019-contract.json)
- [020-summary.json](content/items/artifacts/020-summary.json)
- [021-summary.json](content/items/artifacts/021-summary.json)
- [022-result.json](content/items/artifacts/022-result.json)
- [023-verify.json](content/items/artifacts/023-verify.json)
- [024-run_concurrent_matrix.py](content/items/artifacts/024-run_concurrent_matrix.py)
- [025-run_pair_matrix.py](content/items/artifacts/025-run_pair_matrix.py)
- [026-summary.json](content/items/artifacts/026-summary.json)
- Rated experience `mooncake-destination-affinity-kv-transfer-02` in the [destination-affinity relationship](../../../graph/routes/mooncake-destination-affinity.json); its canonical Handoff is [cross-rank-fix](../cross-rank-fix/README.md). This Handoff retains the first-hand matrices and certification of the same October 6 repair and carries no separate rating.
