# DIAGNOSTIC (not scored): k95 = k39 + rocprofiler on P and D (decode classic executor), c1024, AgentX 1500 s, torch profile at
# 900 s into the scored window (P 5 s, then D 3 s) -> fresh P / D step breakdowns to rank the next candidates by gain.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k95-k39-prof-diag.sh CONC=1024 GATE=0 PROFILE_AT=900 DURATION=1500 ANALYSIS_SKIP_S=0 EST_MIN=90 AX_RETRY_S=99999
export ARM CONC GATE PROFILE_AT DURATION ANALYSIS_SKIP_S AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-235 job=384040 run=cr-G-030-k95-prof-diag-1204T2058 start=2026-12-04T20:58:45Z min=77
