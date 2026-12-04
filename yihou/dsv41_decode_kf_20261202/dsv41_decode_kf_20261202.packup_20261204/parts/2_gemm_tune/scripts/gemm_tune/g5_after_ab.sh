# chained after the A/B: one profiled point per arm (B8 L128k) to show which Triton tiles run. Deletes nothing.
source /shared_nfs/yihou/dsv41_decode_kf/node/t3_env.sh
until grep -q AB_DONE $B/logs/ab.log; do sleep 20; done
cd $B; for arm in A B; do c=yihou-dsv41-inproc-nt; [ $arm = B ] && c=yihou-dsv41-inproc-tuned
  PROF=1 CONTAINER=$c bash $KIT_DIR/measure_scripts/run_grid_t3.sh "8 32" "131072" abP${arm}; done
echo CHAIN_DONE
