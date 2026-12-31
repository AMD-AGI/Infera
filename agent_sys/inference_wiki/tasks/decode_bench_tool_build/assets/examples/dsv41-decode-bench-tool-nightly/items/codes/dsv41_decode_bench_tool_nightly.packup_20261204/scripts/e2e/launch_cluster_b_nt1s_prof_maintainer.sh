#!/bin/bash
# launch_cluster_b_nt1s_prof_maintainer.sh <node_tag(<=8)> [conc=320] (2026-12-02, dsv41 decode measure):
# the cluster A v226nq config (launch_nt1s_maintainer.sh: nightly v1.0.0-rocm10-mi35x-20261201, GEMD gem_main_r10, router sticky on
# x-smg-routing-key + round_robin fallback, decode power_of_two, MRD 1024, MEM 0.85/0.84, HiCache 1.5) on cluster B via the
# unchanged go_cluster_b_nightly.sh (md5 6b2c9ebc). Only addition: D env SGLANG_TORCH_PROFILER_DIR=/tmp/prof (container /tmp =
# node-local $LBASE/d0/tmp) so /start_profile can be posted to D :6200 in the steady window. Inert unless /start_profile is called.
C=${NFS_ROOT_B:?}/dsv41_vllm_pd_20261119/runs/chain; K=${2:-320}
E="HSA_NO_SCRATCH_RECLAIM=1 HSA_ENABLE_QUEUE_FAULT_MESSAGE=1 SGLANG_ENGRAM_HOST_GTT=1 HSA_USERPTR_FOR_PAGED_MEM=0 SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank"
X="--routing-key-header x-smg-routing-key --sticky-fallback-policy round_robin --sticky-idle-secs 3600"
cd $C && IMG=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201 GEMD=gem_main_r10 PD_RT_EXTRA="$X" P_ENV_ADD="$E" D_ENV_ADD="$E SGLANG_TORCH_PROFILER_DIR=/tmp/prof" \
  DPOL=power_of_two MRD=1024 MEM=0.85 MEM_D=0.84 PPOL=sticky POINTS="$K" setsid nohup bash $C/go_cluster_b_nightly.sh "$1" $K > $C/nt1sprof_$1.log 2>&1 < /dev/null &
sleep 3; echo "launched $1 $(date -u +%T)"
