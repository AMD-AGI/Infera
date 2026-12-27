# T4 round 0 (12-15 17:2x): node warm-up, not scored (rule: the first round of a job on a node runs slow). The tier-4 image
# (also its first deployment: the new scheduler code under load), u16 arm, short AgentX (1 warmup request per lane,
# 1200 s scored window), as E19/005. Then the same-node ABA: 010 u16 image, 020 tier-4 image, 030 u16 image.
IMAGE=infera-vllm-dsv41:20b31117e8d0-nc0e35334-m89994346-p95daf6e5
IMAGE_TAR_X=/shared_nfs/liyingli/images/infera-vllm-dsv41_20b31117e8d0-nc0e35334-m89994346-p95daf6e5.tar
SP=/usr/local/lib/python3.14/dist-packages
ARM=arms/u16-dmo.sh CONC=1152 GATE=1 UMBP_GB=800 SESSION_AFFINITY=off EST_MIN=90 DURATION=1200 WARMUP_PER_LANE=1
EXTRA_INSTR="" AUX_PRIO=0 PROFILE_AT=0 STEPLOG=1 FP8_COMBINE=1 ROUTER_BACKLOG_SHIM=0
THP_OFF=0 UVA_VMM=0 DP_NEVER_PAUSE=0 HOSTALLOC_LOG=0
export IMAGE IMAGE_TAR_X SP ARM CONC GATE UMBP_GB SESSION_AFFINITY EST_MIN DURATION WARMUP_PER_LANE EXTRA_INSTR AUX_PRIO PROFILE_AT STEPLOG \
    FP8_COMBINE ROUTER_BACKLOG_SHIM THP_OFF UVA_VMM DP_NEVER_PAUSE HOSTALLOC_LOG
# rc=0 node=crsuse2-m2m-v3-019 job=425798 run=cr-T4-005-t4-c1152-warm-1215T1835 start=2026-12-15T18:35:13Z min=89
