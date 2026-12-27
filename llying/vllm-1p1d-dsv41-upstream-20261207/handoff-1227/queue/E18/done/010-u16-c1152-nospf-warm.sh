# E18 round 1 (user 12-15 09:4x): node warm-up, not a scored point. Same deployment as 020 (arms/u16-nospf.sh: u16
# without shortest-prefill-first and the UMBP lookup prefetch) with a short AgentX: 1 warmup request per lane and a
# 1200 s scored window, because the first round on a node runs slow. 020, the formal round, follows in the same job.
IMAGE=infera-vllm-dsv41:3e836a927fe5-nc0e35334-m89994346-p2d4969d1
IMAGE_TAR_X=/shared_nfs/liyingli/images/infera-vllm-dsv41_3e836a927fe5-nc0e35334-m89994346-p2d4969d1.tar
SP=/usr/local/lib/python3.14/dist-packages
ARM=arms/u16-nospf.sh CONC=1152 GATE=1 UMBP_GB=800 SESSION_AFFINITY=off EST_MIN=90 DURATION=1200 WARMUP_PER_LANE=1
EXTRA_INSTR="" AUX_PRIO=0 PROFILE_AT=0 STEPLOG=1 FP8_COMBINE=1 ROUTER_BACKLOG_SHIM=0
THP_OFF=0 UVA_VMM=0 DP_NEVER_PAUSE=0 HOSTALLOC_LOG=0
export IMAGE IMAGE_TAR_X SP ARM CONC GATE UMBP_GB SESSION_AFFINITY EST_MIN DURATION WARMUP_PER_LANE EXTRA_INSTR AUX_PRIO \
    PROFILE_AT STEPLOG FP8_COMBINE ROUTER_BACKLOG_SHIM THP_OFF UVA_VMM DP_NEVER_PAUSE HOSTALLOC_LOG
# rc=0 node=crsuse2-m2m-v3-186 job=424588 run=cr-E18-010-u16-c1152-nospf-warm-1215T1006 start=2026-12-15T10:06:51Z min=86
