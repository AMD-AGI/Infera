# E18 round 2 (user 12-15 09:4x): FORMAL u16 without shortest-prefill-first (#72396) and the UMBP lookup prefetch (#72397)
# @ c1152, after the short warm-up round 010 on the same node in the same job. arms/u16-nospf.sh = arms/u16-dmo.sh minus
# "--scheduling-policy shortest_prefill_first" (prefill back to fcfs) and UMBP "lookup_prefetch_limit":8 (back to 0, off).
# Same as queue-replaced/E17/010-u16-c1152-nospf.sh (E17 was preempted at 08:09 on v3-190). Compared with the formal u16
# default rounds E14/020 (v3-217), E15/020 (v3-190) and UA/030 r2 (v3-183).
IMAGE=infera-vllm-dsv41:3e836a927fe5-nc0e35334-m89994346-p2d4969d1
IMAGE_TAR_X=/shared_nfs/liyingli/images/infera-vllm-dsv41_3e836a927fe5-nc0e35334-m89994346-p2d4969d1.tar
SP=/usr/local/lib/python3.14/dist-packages
ARM=arms/u16-nospf.sh CONC=1152 GATE=1 UMBP_GB=800 SESSION_AFFINITY=off EST_MIN=200
EXTRA_INSTR="" AUX_PRIO=0 PROFILE_AT=0 STEPLOG=1 FP8_COMBINE=1 ROUTER_BACKLOG_SHIM=0
THP_OFF=0 UVA_VMM=0 DP_NEVER_PAUSE=0 HOSTALLOC_LOG=0
export IMAGE IMAGE_TAR_X SP ARM CONC GATE UMBP_GB SESSION_AFFINITY EST_MIN EXTRA_INSTR AUX_PRIO PROFILE_AT STEPLOG \
    FP8_COMBINE ROUTER_BACKLOG_SHIM THP_OFF UVA_VMM DP_NEVER_PAUSE HOSTALLOC_LOG
# rc=0 node=crsuse2-m2m-v3-186 job=424588 run=cr-E18-020-u16-c1152-nospf-1215T1133 start=2026-12-15T11:33:06Z min=126
