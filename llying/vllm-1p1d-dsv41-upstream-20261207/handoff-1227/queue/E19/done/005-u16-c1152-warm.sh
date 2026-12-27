# E19 round 0 (12-15 16:3x): node warm-up, not a scored point (rule: the first round of a job on a node runs slow and
# is never scored). Default u16, same deployment as 010 / 030, with a short AgentX (1 warmup request per lane, 1200 s
# scored window), as E18/010. Then the same-node ABA: 010 default, 020 prefill leg on static HIP queues, 030 default.
# Why E19: in E14 / E15 the static round was the first round of its job (v3-217 / v3-190), so that comparison is void.
IMAGE=infera-vllm-dsv41:3e836a927fe5-nc0e35334-m89994346-p2d4969d1
IMAGE_TAR_X=/shared_nfs/liyingli/images/infera-vllm-dsv41_3e836a927fe5-nc0e35334-m89994346-p2d4969d1.tar
SP=/usr/local/lib/python3.14/dist-packages
ARM=arms/u16-dmo.sh CONC=1152 GATE=1 UMBP_GB=800 SESSION_AFFINITY=off EST_MIN=90 DURATION=1200 WARMUP_PER_LANE=1
EXTRA_INSTR="" AUX_PRIO=0 PROFILE_AT=0 STEPLOG=1 FP8_COMBINE=1 ROUTER_BACKLOG_SHIM=0
THP_OFF=0 UVA_VMM=0 DP_NEVER_PAUSE=0 HOSTALLOC_LOG=0
export IMAGE IMAGE_TAR_X SP ARM CONC GATE UMBP_GB SESSION_AFFINITY EST_MIN DURATION WARMUP_PER_LANE EXTRA_INSTR AUX_PRIO PROFILE_AT STEPLOG \
    FP8_COMBINE ROUTER_BACKLOG_SHIM THP_OFF UVA_VMM DP_NEVER_PAUSE HOSTALLOC_LOG
# rc=0 node=crsuse2-m2m-v3-072 job=425771 run=cr-E19-005-u16-c1152-warm-1215T1745 start=2026-12-15T17:45:48Z min=87
