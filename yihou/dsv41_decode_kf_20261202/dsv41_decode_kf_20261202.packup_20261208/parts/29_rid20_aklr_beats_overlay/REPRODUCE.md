# Reproduce part 29

The kit is `../25_smla_audit_phase0_rid18/scripts/kit_force_v3b` (NFS `gap_20261210d`). The onfix inputs are on NFS at `/shared_nfs/yihou/aklr_node_20261204/onfix_20261210/`; see part 28.

```bash
bash $K/launch.sh <job> node_prep.sh
spur exec <job> -- bash /shared_nfs/yihou/aklr_node_20261204/onfix_20261210/prep_onfix.sh      # PREP_ONFIX_OK
ONFIX_SRC=/mnt/m2m_nobackup/yihou/aklr_node/onfix_20261210/AKLR_onfix ONFIX_MDIR=/mnt/m2m_nobackup/yihou/aklr_node/onfix_20261210/measured \
  MOE_REC=0 GAP_ARMS="onfix ovl4 on" ROUNDS=1 bash $K/launch.sh <job> gap_pass.sh <job> 20
STALL_MIN=100 bash $K/wait_gap.sh <job> 20
```

To rebuild the checkout (equal to `AKLR_onfix`), merge with --no-ff onto AMD-AGI/AKLR main a50c68485, in this order:
- fork heads #510 171ed19e7, #511 721f845af, #513 c16771dce, #514 ba7f49093
- #512 525a59b55, whose tree equals the onfix smla part ce422ead8
