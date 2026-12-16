# T4R 005 (12-16 03:0x): warm-up, NOT SCORED (first round of the job on the node); also the first time the tier-4 scheduler code takes load.
# The image comes from the arm (u16-dmo.sh: env.sh's u16 image; t4-dmo.sh / t4-nospf.sh: the tier-4 image), not from
# this file: pipeline_cr.sh sources env.sh before the arm (queue T4 on 12-15 set IMAGE here and ran the u16 image).
# Everything else is queue/T4/done/010-u16-c1152.sh (c1152, u16 flags and overlays, UMBP 800 GB).
SP=/usr/local/lib/python3.14/dist-packages
ARM=arms/t4-dmo.sh CONC=1152 GATE=1 UMBP_GB=800 SESSION_AFFINITY=off EST_MIN=90 DURATION=1200 WARMUP_PER_LANE=1
EXTRA_INSTR="" AUX_PRIO=0 PROFILE_AT=0 STEPLOG=1 FP8_COMBINE=1 ROUTER_BACKLOG_SHIM=0
THP_OFF=0 UVA_VMM=0 DP_NEVER_PAUSE=0 HOSTALLOC_LOG=0
export IMAGE IMAGE_TAR_X SP ARM CONC GATE UMBP_GB SESSION_AFFINITY EST_MIN DURATION WARMUP_PER_LANE EXTRA_INSTR AUX_PRIO PROFILE_AT STEPLOG \
    FP8_COMBINE ROUTER_BACKLOG_SHIM THP_OFF UVA_VMM DP_NEVER_PAUSE HOSTALLOC_LOG
