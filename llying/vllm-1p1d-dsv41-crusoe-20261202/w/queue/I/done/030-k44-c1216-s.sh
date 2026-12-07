# Screen k44 (k43 + P 48k + P GMU 0.90) @ c1216 vs I/015 (k39) and I/025 (k43): P and D items stacked. (c1216 is past the k39 peak -> P/D relief should show most here.)
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k44-k43-p48k.sh CONC=1216 GATE=1 EST_MIN=115 AX_RETRY_S=99999; export ARM CONC GATE AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-208 job=385677 run=cr-I-030-k44-c1216-s-1205T1322 start=2026-12-05T13:22:11Z min=109
