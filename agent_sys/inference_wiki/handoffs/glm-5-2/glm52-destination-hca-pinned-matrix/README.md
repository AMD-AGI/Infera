# GLM-5.2 SGLang destination-pinned HCA transport matrix across fan-in patterns

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:kv-transfer` `engine:sglang` `evidence:e2e-unverified` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `model:glm-5-2` `moe:routed` `scope:di` `stage:kv`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/rdma-mooncake/README.md).

## Purpose

Check destination-pinned HCA routing across fan-in patterns.

## Run and environment

October 6 historical SGLang/Mooncake GLM-5.2 MI355X topology with receiver NUMA crossing and multi-rail fan-in. Exact per-case GPU ordering, pattern, destination affinity and wave counters in matrix data.

Original run identities: `cert-v3 all-pairs 64`, `fanin4-v3 16 cases`, `fanin8-v3 32 concurrent cases`, `fanin4-v2 control`, `repro-02 C80 control`, `fix-02 C80`.

## Results

Destination-pinned HCA (v3 image) transport matrices on cluster A: cert-v3 passed all 64 rank pairs with verified data, zero CQE12 and zero wave ACK timeouts; fanin4-v3 (four senders into one destination GPU) passed 16/16 and fanin8-v3 (eight senders) passed 32/32, both with zero wave ACK timeouts. In the matched fanin4-v2 control on the v2 image, auto HCA selection over the destination NUMA node's four NICs passed 0/16 (wave ACK timeouts 34,509 and 16,774, with receive-NIC drops), while destination-local selection through one NIC per GPU passed 16/16. Pinning lowered per-destination-GPU ingress from 51–55 GB/s to about 41 GB/s from a same-socket sender and 33 GB/s cross-socket. In production on the same node pair, fix-02 had 0 paired transfer failures against 51 in repro-02 (P8D8 C80, 1,200 s, one run each) and passed 21 of 22 certification gates; the failed gate counted 20 residual sender ACK timeouts.

Comparison: Fan-in-4 matrices with the same geometry and node pair: fanin4-v2 auto HCA selection (control) and destination-local on the v2 image versus fanin4-v3 destination-pinned auto on the v3 image. cert-v3 covers all 64 rank pairs in eight permutation waves; fanin8-v3 drives eight senders into one destination GPU per wave. Production repro-02 (base image) versus fix-02 (v3) used the same P8D8 C80 1,200 s contract and node pair, one run each. Counter scope is per wave; do not multiply wave counters by each repeated case row.

Validation: Raw matrix summary JSON: cert-v3 64/64, fanin4-v3 16/16 and fanin8-v3 32/32 have passed=true and verified=true with zero CQE12 and zero wave ACK timeouts. The fanin4-v2 auto arm verified its data but failed the wave hard-counter gate in all 16 cases; the destination-local arm passed 16/16. certification.json combines cert-v3 with fix-02 and fails only agentx-hca-hard-counters-zero (tx_rdma_ack_timeout 20), so neither full serving certification nor a throughput rating is claimed. The rated experience is mooncake-destination-affinity-kv-transfer-02 (canonical Handoff cross-rank-fix); Handoff glm52-destination-hca-pinned-matrix retains these first-hand matrices, certification, scripts and patch.

### Retained output and validation examples

- [002-summary.json](content/items/artifacts/002-summary.json)
- [003-summary.json](content/items/artifacts/003-summary.json)
- [004-summary.json](content/items/artifacts/004-summary.json)
- [005-result.json](content/items/artifacts/005-result.json)
- [012-summary.json](content/items/artifacts/012-summary.json)
- [009-certify_results.py](content/items/artifacts/009-certify_results.py)

## Reproduction

Replay the matrix by GPU order and NUMA crossing. Compare verified contents, CQE12 and wave ACK deltas on cert-v3, fanin4-v3 and fanin8-v3, and compare fanin4-v3 with the fanin4-v2 control of the same geometry. Inspect production counters separately.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [007-run_concurrent_matrix.py](content/items/artifacts/007-run_concurrent_matrix.py)
- [008-run_pair_matrix.py](content/items/artifacts/008-run_pair_matrix.py)
- [009-certify_results.py](content/items/artifacts/009-certify_results.py)
- [010-mooncake-dest-pinned-hca.diff](content/items/artifacts/010-mooncake-dest-pinned-hca.diff)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `"agentx_run": "${WIKI_PATH_001}",` | [011-certification.json](content/items/artifacts/011-certification.json) (line 2) |
| `WIKI_PATH_002` | `"matrix": "${WIKI_PATH_002}",` | [011-certification.json](content/items/artifacts/011-certification.json) (line 158) |

## Limitations

Production fix-02 still failed the ACK-timeout certification gate (20 residual sender ACK timeouts with no transfer errors). Pinning capped per-destination-GPU ingress at about 41 GB/s from a same-socket sender and 33 GB/s cross-socket on this topology; the source reports that the C80 KV rate stayed far below the cap. A dedicated-NIC topology can trade transfer bandwidth for the destination-local mapping.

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
- [012-summary.json](content/items/artifacts/012-summary.json)
- Rated experience `mooncake-destination-affinity-kv-transfer-02` in the [destination-affinity relationship](../../../graph/routes/mooncake-destination-affinity.json); its canonical Handoff is [cross-rank-fix](../cross-rank-fix/README.md). This projection retains the first-hand matrices and certification of the same October 6 repair and carries no separate rating.
