# DIAGNOSTIC (not scored): k93 = k24 + decode rocprofiler registered + classic graph executor, c960, AgentX 1500 s, torch profile
# at 900 s into the scored window (P 5 s, then D 3 s). Moved here from E/150 (12-04 02:10): A/230 showed decode is saturated
# (k24 c1024: D 13.8k tok/s per rank = same as c960; more concurrency only adds P queue / TTFT), so k29 (more P headroom) cannot
# raise throughput -> the next gains must come from decode per-request cost; this trace feeds the decode step breakdown.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k93-dprof-diag.sh CONC=960 GATE=0 PROFILE_AT=900 DURATION=1500 ANALYSIS_SKIP_S=0 EST_MIN=80 AX_RETRY_S=99999
export ARM CONC GATE PROFILE_AT DURATION ANALYSIS_SKIP_S AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-059 job=377382 run=cr-A-240-k93-dprof-diag-1204T0211 start=2026-12-04T02:11:43Z min=76
