# T4R 005 (12-16 03:1x): warm-up, NOT SCORED (first round of the job on the node); shortened (DURATION=1200).
# Only the new implementation runs (the u16 / old-implementation rounds already exist; ABA dropped 12-16 03:1x).
# The arm sets the image (pipeline_cr.sh sources env.sh before the arm); EXPECT_IMAGE makes a wrong image stop the queue
# before any container starts. Everything else is queue/T4/done/010-u16-c1152.sh (c1152, u16 flags, UMBP 800 GB).
SP=/usr/local/lib/python3.14/dist-packages EXPECT_IMAGE=infera-vllm-dsv41:20b31117e8d0-nc0e35334-m89994346-p95daf6e5
ARM=arms/t4-dmo.sh CONC=1152 GATE=1 UMBP_GB=800 SESSION_AFFINITY=off EST_MIN=90 DURATION=1200 WARMUP_PER_LANE=1
EXTRA_INSTR="" AUX_PRIO=0 PROFILE_AT=0 STEPLOG=1 FP8_COMBINE=1 ROUTER_BACKLOG_SHIM=0
THP_OFF=0 UVA_VMM=0 DP_NEVER_PAUSE=0 HOSTALLOC_LOG=0
export EXPECT_IMAGE SP ARM CONC GATE UMBP_GB SESSION_AFFINITY EST_MIN DURATION WARMUP_PER_LANE EXTRA_INSTR AUX_PRIO PROFILE_AT STEPLOG \
    FP8_COMBINE ROUTER_BACKLOG_SHIM THP_OFF UVA_VMM DP_NEVER_PAUSE HOSTALLOC_LOG
# rc=1 node=crsuse2-m2m-v3-020 job=427181 run=cr-T4R-005-t4-c1152-warm-1216T0805 start=2026-12-16T08:05:39Z min=18
