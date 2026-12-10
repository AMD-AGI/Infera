# Reproduce part 27

**rid 18.** Run the gap pass from the kit in `../25_smla_audit_phase0_rid18/scripts/kit_force_v3b` (NFS `gap_20261210d`):
```bash
GAP_ARMS="on ovl2 ovl4 ovl3" ROUNDS=2 bash $K/launch.sh <job> gap_pass.sh <job> 18
STALL_MIN=100 bash $K/wait_gap.sh <job> 18
```

**smla coverage.** The kit is `scripts/run_smla_cov.sh` (NFS `/shared_nfs/yihou/aklr_node_20261204/smla_cov_20261210b/`, with SHA256SUMS). Run it from a node-local copy of the whole kit dir:
```bash
cp -r /shared_nfs/yihou/aklr_node_20261204/smla_cov_20261210b /mnt/m2m_nobackup/yihou/aklr_node/smla_cov_kitb_<ts>
cd /mnt/m2m_nobackup/yihou/aklr_node/smla_cov_kitb_<ts>
RES=<new dir> GPUS=0,1 bash ./run_smla_cov.sh     # SCHEMA_GLOB='dsv4_sparse_decode_*' for all 4 schemas
```

**Trees.** Apply `patches/0001-*` on AKLR fork branch dsv41-smla-cov at 109aabc52 (= cov 76f023c26). Then apply `patches/lean/0001-*` on top (= lean ce422ead8).

**Schema generators.** In `scripts/smla_cov_tools/`: `gen_page256.py` (BENCH n_extra_pages 60000) and `gen_lean.py`.
