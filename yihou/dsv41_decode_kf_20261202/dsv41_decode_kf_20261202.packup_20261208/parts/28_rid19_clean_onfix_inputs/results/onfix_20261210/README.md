# onfix_20261210: inputs of the gap kit's "onfix" arm (AKLR-on, merged PRs + lean smla)

1. On the node:  spur exec <job> -- bash /shared_nfs/yihou/aklr_node_20261204/onfix_20261210/prep_onfix.sh
   -> copies to NEW node-local /mnt/m2m_nobackup/yihou/aklr_node/onfix_20261210/{AKLR_onfix,measured}, checks hashes,
      head 07e5737c9 / origin/main a50c68485, and that every measured schema exists in the checkout; prints PREP_ONFIX_OK.
2. ONFIX_SRC=/mnt/m2m_nobackup/yihou/aklr_node/onfix_20261210/AKLR_onfix \
   ONFIX_MDIR=/mnt/m2m_nobackup/yihou/aklr_node/onfix_20261210/measured \
   MOE_REC=0 GAP_ARMS="onfix" ROUNDS=1 launch.sh <job> gap_pass.sh <job> <rid>

Checkout: AMD-AGI/AKLR main a50c68485 merged (--no-ff, in order, no conflicts) with #510 171ed19e7, #511 721f845af,
#513 c16771dce, #514 ba7f49093, lean ce422ead8 (#512 109aabc52 + page-256 schemas 76f023c26 + fewer-launches kernel.py).
Measured dir: measured_rid6 (gap_20261210d, sha256 ok) minus its 2 smla files (9312457f/7052455b, not in this tree),
plus the lean tree's measured smla schemas: page 128 0372613d/a49a554b (results_smla_cov_20261210b), page 256
9a6be1d7/113dd8a9 (results_smla_cov_20261210c). All 14 match a schema path in the checkout (kernel + workloads equal);
ContractRegistry.read_schemas with this measured dir: 14 used, 0 errors (CPU).
