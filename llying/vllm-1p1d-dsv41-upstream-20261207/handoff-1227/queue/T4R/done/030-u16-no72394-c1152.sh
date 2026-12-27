# T4R 030 (12-16 03:3x, ★45, user chose "add"): scored round, u16 without the split AG/RS (#72394) on prefill
# (arms/u16-no72394.sh), compared with the 6 non-first u16 rounds (842,331-853,339). Same settings as those rounds
# (queue/T4/done/010-u16-c1152.sh), full DURATION. EXPECT_IMAGE: a wrong image stops the queue before any container starts.
# 06:4x: a 6 h burst job ends before this entry; the job that then picks it up has run no T4R round, so a shortened
# warm-up (u16-dmo, same image) runs first in that case (scripts/fresh_warm.sh).
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/fresh_warm.sh
FW_WARM=0; fw_need /shared_nfs/liyingli/vllm-pd-dpsk/w-up/queue/T4R/done && FW_WARM=1
SP=/usr/local/lib/python3.14/dist-packages EXPECT_IMAGE=infera-vllm-dsv41:3e836a927fe5-nc0e35334-m89994346-p2d4969d1
ARM=arms/u16-no72394.sh CONC=1152 GATE=1 UMBP_GB=800 SESSION_AFFINITY=off EST_MIN=$(( FW_WARM ? 290 : 200 ))
EXTRA_INSTR="" AUX_PRIO=0 PROFILE_AT=0 STEPLOG=1 FP8_COMBINE=1 ROUTER_BACKLOG_SHIM=0
THP_OFF=0 UVA_VMM=0 DP_NEVER_PAUSE=0 HOSTALLOC_LOG=0
export EXPECT_IMAGE SP ARM CONC GATE UMBP_GB SESSION_AFFINITY EST_MIN EXTRA_INSTR AUX_PRIO PROFILE_AT STEPLOG \
    FP8_COMBINE ROUTER_BACKLOG_SHIM THP_OFF UVA_VMM DP_NEVER_PAUSE HOSTALLOC_LOG
entry_main() { fw_run arms/u16-dmo.sh; }
# rc=0 node=crsuse2-m2m-v3-160 job=428638 run=cr-T4R-030-u16-no72394-c1152-1216T1250 start=2026-12-16T12:50:32Z min=129
