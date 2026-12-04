# DIAGNOSTIC (not scored): k93 = k24 + decode rocprofiler registered + classic graph executor, c960, AgentX 1500 s, torch profile
# at 900 s into the scored window (P 5 s, then D 3 s). Output: logs/<run>/trace-d for a decode step breakdown (agent analysis).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k93-dprof-diag.sh CONC=960 GATE=0 PROFILE_AT=900 DURATION=1500 ANALYSIS_SKIP_S=0 EST_MIN=80 AX_RETRY_S=99999
export ARM CONC GATE PROFILE_AT DURATION ANALYSIS_SKIP_S AX_RETRY_S
