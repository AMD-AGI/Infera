# EXA 020 (12-25): EXA 005 again after the warm-up, against 010 on the same node.
QL_PIPELINE=pipeline_ex.sh EXPECT_IMAGE=infera-vllm-dsv41:265a27ab5f87-n44d15cc4-m44d15cc4-p44d1ff7c
ARM=arms/ex-265a-aux.sh CONC=1152 GATE=0 UMBP_GB=800 SESSION_AFFINITY=off EST_MIN=95 DURATION=1200 WARMUP_PER_LANE=1
EXTRA_INSTR="" AUX_PRIO=0 PROFILE_AT=0 STEPLOG=1 ROUTER_BACKLOG_SHIM=0
THP_OFF=0 UVA_VMM=0 DP_NEVER_PAUSE=0 HOSTALLOC_LOG=0
EXTRA_MOUNTS="/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/aux72381-ex/tree/vllm/envs.py:/opt/vllm/vllm/envs.py:ro /shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/aux72381-ex/tree/vllm/utils/torch_utils.py:/opt/vllm/vllm/utils/torch_utils.py:ro"
export QL_PIPELINE EXPECT_IMAGE ARM CONC GATE UMBP_GB SESSION_AFFINITY EST_MIN DURATION WARMUP_PER_LANE EXTRA_INSTR AUX_PRIO PROFILE_AT STEPLOG \
    ROUTER_BACKLOG_SHIM THP_OFF UVA_VMM DP_NEVER_PAUSE HOSTALLOC_LOG EXTRA_MOUNTS
# rc=1 node=crsuse2-m2m-v3-264 job=469073 run=cr-EXA-020-ex-aux-1225T1930 start=2026-12-25T19:30:43Z min=1
