# Reproduce part 28

rid 19 (kit `../25_smla_audit_phase0_rid18/scripts/kit_force_v3b`, NFS gap_20261210d):
```bash
MOE_REC=0 GAP_ARMS="ovl4 on" ROUNDS=1 bash $K/launch.sh <job> gap_pass.sh <job> 19
STALL_MIN=100 bash $K/wait_gap.sh <job> 19
```

rid 20 (planned): see `results/onfix_20261210/README.md`. In short:
```bash
spur exec <job> -- bash /shared_nfs/yihou/aklr_node_20261204/onfix_20261210/prep_onfix.sh   # PREP_ONFIX_OK
ONFIX_SRC=/mnt/m2m_nobackup/yihou/aklr_node/onfix_20261210/AKLR_onfix \
ONFIX_MDIR=/mnt/m2m_nobackup/yihou/aklr_node/onfix_20261210/measured \
MOE_REC=0 GAP_ARMS="onfix on ovl4" ROUNDS=1 bash $K/launch.sh <job> gap_pass.sh <job> 20
```
