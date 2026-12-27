# T4R 020 (12-16 03:1x): scored round, tier 4 (SPF as an Ordering on #73258 + connector lookahead, image p95daf6e5).
# Same settings as the u16 rounds it is compared with (queue/T4/done/010-u16-c1152.sh: c1152, u16 flags, UMBP 800 GB),
# so the full DURATION is kept. EXPECT_IMAGE: a wrong image stops the queue before any container starts.
# 06:4x: T4R also runs on a 6 h burst job. EST_MIN 160 (these rounds took 116-137 min) so it fits there after the
# warm-up; if the job picking this up ran no T4R round yet, a shortened warm-up runs first (scripts/fresh_warm.sh).
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/fresh_warm.sh
FW_WARM=0; fw_need /shared_nfs/liyingli/vllm-pd-dpsk/w-up/queue/T4R/done && FW_WARM=1
SP=/usr/local/lib/python3.14/dist-packages EXPECT_IMAGE=infera-vllm-dsv41:20b31117e8d0-nc0e35334-m89994346-p95daf6e5
ARM=arms/t4-dmo.sh CONC=1152 GATE=1 UMBP_GB=800 SESSION_AFFINITY=off EST_MIN=$(( FW_WARM ? 250 : 160 ))
EXTRA_INSTR="" AUX_PRIO=0 PROFILE_AT=0 STEPLOG=1 FP8_COMBINE=1 ROUTER_BACKLOG_SHIM=0
THP_OFF=0 UVA_VMM=0 DP_NEVER_PAUSE=0 HOSTALLOC_LOG=0
export EXPECT_IMAGE SP ARM CONC GATE UMBP_GB SESSION_AFFINITY EST_MIN EXTRA_INSTR AUX_PRIO PROFILE_AT STEPLOG \
    FP8_COMBINE ROUTER_BACKLOG_SHIM THP_OFF UVA_VMM DP_NEVER_PAUSE HOSTALLOC_LOG
entry_main() { fw_run arms/t4-dmo.sh; }
# rc=0 node=crsuse2-m2m-v3-160 job=428638 run=cr-T4R-020-t4-c1152-1216T0911 start=2026-12-16T09:11:35Z min=218
