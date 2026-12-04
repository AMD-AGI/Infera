# Inputs of the round-3 tool3 A/B (`kit_r3/round3/r3_t3ab.sh`), copied 2026-12-04 ~16:01Z by the verify pass

| file | copied from | sha256 (equal at copy time) |
|---|---|---|
| `ab_table.py` | `forge/t3_abc_20261203/ab_table.py` (workspace); byte-identical to crusoe NFS `/shared_nfs/yihou/dsv41_decode_kf/round3/ab_table.py` | `485d3ac5ca3c1366024fddb6bded73c041280f5b33b9e7afc5bf373d87f8021b` |
| `kit_t3.tgz` (239,816 B) | crusoe NFS `/shared_nfs/yihou/dsv41_decode_kf/round2/kit_t3.tgz` | `cacdbdea962f3dd10a636f92cac4cb4e991c4b0bff27211d8058efe95a0a1085` |
| `aiter_main_826369e9a_topk.tar` (2,785,280 B) | crusoe NFS `/shared_nfs/yihou/dsv41_decode_kf/round3/aiter_main_826369e9a_topk.tar` | `8f6cc01c2bd916ddfa8930f9ded284251462be223dbeca1e2e02a4a6773276e2` |

`ab_seq_v2.sh` is in `../kit_r3/round2/ab_seq_v2.sh` (sha256 `2dae652d...8568d`, equal to NFS `round3/ab_seq_v2.sh`).
`r3_t3ab.sh` reads these from NFS (`$N/round3/...`, `$N/round2/kit_t3.tgz`); to run without NFS, place them at those paths.
