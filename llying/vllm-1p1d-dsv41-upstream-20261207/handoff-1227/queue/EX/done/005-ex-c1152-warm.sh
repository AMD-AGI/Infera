# EX 005 (12-18): warm-up, NOT SCORED (first round of the job on the node); shortened (DURATION=1200).
# The Infera example kit (arms/ex.sh on pipeline_ex.sh: example image, the kit's RECIPE=agentx, the kit's UMBP pool).
# EXPECT_IMAGE: a wrong image stops the queue before any container starts.
QL_PIPELINE=pipeline_ex.sh EXPECT_IMAGE=infera-vllm-dsv41:265a27ab5f87-n44d15cc4-m44d15cc4-p44d1ff7c
ARM=arms/ex-265a.sh CONC=1152 GATE=1 UMBP_GB=800 SESSION_AFFINITY=off EST_MIN=90 DURATION=1200 WARMUP_PER_LANE=1
EXTRA_INSTR="" AUX_PRIO=0 PROFILE_AT=0 STEPLOG=1 ROUTER_BACKLOG_SHIM=0
THP_OFF=0 UVA_VMM=0 DP_NEVER_PAUSE=0 HOSTALLOC_LOG=0
export QL_PIPELINE EXPECT_IMAGE ARM CONC GATE UMBP_GB SESSION_AFFINITY EST_MIN DURATION WARMUP_PER_LANE EXTRA_INSTR AUX_PRIO PROFILE_AT STEPLOG \
    ROUTER_BACKLOG_SHIM THP_OFF UVA_VMM DP_NEVER_PAUSE HOSTALLOC_LOG
# 12-18 08:4x: put back: the first try (job 439788, v3-092) was INVALID (Engram host table fell back to /dev/shm, NUMA 0 short); no round ran.
# 12-18 12:1x: put back again: job 440682 (v3-080) was INVALID the same way; next try pinned to v3-033.
# rc=0 node=crsuse2-m2m-v3-017 job=441077 run=cr-EX-005-ex-c1152-warm-1218T1230 start=2026-12-18T12:30:23Z min=101
