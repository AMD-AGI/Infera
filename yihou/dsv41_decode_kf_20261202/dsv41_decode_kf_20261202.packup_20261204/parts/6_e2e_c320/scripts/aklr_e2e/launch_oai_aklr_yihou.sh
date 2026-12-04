#!/bin/bash
# launch_oai_aklr_yihou.sh <node_tag(<=6)> <aklr 0|1> [conc=320] (2026-12-02, aklr-e2e): the native-nightly c320 control of
# REPRODUCE.md Part C3 (launch_nt1s_yihou.sh: image v1.0.0-rocm10-mi35x-20261201, GEMD gem_main_r10, router sticky
# (x-smg-routing-key) + round_robin fallback, decode power_of_two, MRD 1024, MEM 0.85/0.84, HiCache 1.5) ported to openai
# (go_oai_nightly -> go_oai_aklr). aklr=1 installs the AKLR wheel (main 7ce3f94 + admit-targets overlay) in every engine and
# turns its sglang plugin on with the three routes whose call sites were checked unchanged on sglang 5d521f0d2a (PLAN.md).
A=/perf_apps/yihou/dsv41_aklr_e2e_20261202; C=/perf_apps/yihou/dsv41_vllm_pd_20261119/runs/chain; K=${3:-320}
E="HSA_NO_SCRATCH_RECLAIM=1 HSA_ENABLE_QUEUE_FAULT_MESSAGE=1 SGLANG_ENGRAM_HOST_GTT=1 HSA_USERPTR_FOR_PAGED_MEM=0 SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank"
T3="sglang.kernels.ops.attention.dsv4.metadata_kernel.init_compression_metadata,sglang.kernels.ops.layernorm.mhc_boundary_hip._hc_boundary_partials,sglang.srt.models.deepseek_common.amd.deepseek_v4_hip.wo_a_fp8_grid_matmul"
[ "$2" = 1 ] && E="$E AKLR_SGLANG_PLUGIN=1 AKLR_TRACE=${AKLR_TRACE:-all} AKLR_KERNEL_CACHE_DIR=/cache/aklr AKLR_SGLANG_ADMIT_TARGETS=${ADMIT:-$T3} ${AKLR_EXTRA:-}"
X="--routing-key-header x-smg-routing-key --sticky-fallback-policy round_robin --sticky-idle-secs 3600"
cd $C && AKLR=$2 CHECK=$A/scripts/aklr_check.sh IMG=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201 GEMD=gem_main_r10 PD_RT_EXTRA="$X" P_ENV_ADD="$E" D_ENV_ADD="$E" \
  DPOL=power_of_two MRD=1024 MEM=0.85 MEM_D=0.84 PPOL=sticky POINTS="$K" setsid nohup bash $A/scripts/go_oai_aklr.sh "$1" $K > $A/logs/go_$1.log 2>&1 < /dev/null &
sleep 3; echo "launched $1 aklr=$2 $(date -u +%T)"
