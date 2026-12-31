#!/bin/bash
# launch_nt1s_prof_maintainer.sh <job> <node_tag(<=6)> [conc=320] (cluster A, 2026-12-02 dsv41 decode measure) = packup
# scripts/nightly/launch_nt1s_maintainer.sh (the v226nq launcher) + D env SGLANG_TORCH_PROFILER_DIR=/tmp/prof (container /tmp =
# node-local $LBASE/d0/tmp) so /start_profile can be posted to D :6200 in the steady window. Inert unless /start_profile is called.
C=${NFS_ROOT:?}/dsv41_vllm_pd_20261119/runs/chain; K=${3:-320}
E="HSA_NO_SCRATCH_RECLAIM=1 HSA_ENABLE_QUEUE_FAULT_MESSAGE=1 SGLANG_ENGRAM_HOST_GTT=1 HSA_USERPTR_FOR_PAGED_MEM=0 SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank"
X="--routing-key-header x-smg-routing-key --sticky-fallback-policy round_robin --sticky-idle-secs 3600"
cd $C && IMG=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201 GEMD=gem_main_r10 PD_RT_EXTRA="$X" P_ENV_ADD="$E" D_ENV_ADD="$E SGLANG_TORCH_PROFILER_DIR=/tmp/prof" DPOL=power_of_two MRD=1024 MEM=0.85 MEM_D=0.84 \
  PPOL=sticky POINTS="$K" setsid nohup bash $C/go_cluster_a_nightly.sh "$1" "$2" $K > $C/nt1sprof_$2.log 2>&1 < /dev/null &
sleep 3; echo "launched $2 $(date -u +%T)"
