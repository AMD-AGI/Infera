# Screen: k45 (k43 + P shared-expert window via p_moe_chunk3) @ c1216 vs I/025 (k43) on v3-208. Judge on steplog-p full-step time
# (32k) and P queue / TTFT; check prefill.log "[p_moe_chunk3] patched ... shexp window" and window counters (aux-fallback 0).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k45-k43-pshexpwin.sh CONC=1216 GATE=1 EST_MIN=115 AX_RETRY_S=99999; export ARM CONC GATE AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-208 job=385677 run=cr-I-035-k45-c1216-s-1205T1511 start=2026-12-05T15:11:50Z min=100
