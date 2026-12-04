# patches - Forge round 3

- `kit_r2_to_kit_r3.diff` - `diff -ruN forge/kit forge/kit_r3` (no local_test/__pycache__): NFS dirs `forge_kit_r3` /
  `forge_status_r3`, NODE_ROLE consolidated, BEST_FROM = round-2 final pack, ROUND=3, ANCHOR_RELAX_OPS, `round3/` scripts,
  `tests/test_r3_best_from.sh`.
- Forge kernel patches (live snapshot 15:48Z, NOT final): `../results/nfs_forge_status_r3/live/<op>/patches/*.patch`
  + `LOG.txt` and the git bundle `../results/nfs_forge_status_r3/live/<op>/<op>.bundle`; base/head in `BASE.txt`.
  0001 is the round-3 start commit (= round-2 best applied on the baseline). mHC 15 patches (head 2870e64), GEMM 4
  (ddd1583), smla 4 (442c518). MoE/indexer: none (no iteration).
