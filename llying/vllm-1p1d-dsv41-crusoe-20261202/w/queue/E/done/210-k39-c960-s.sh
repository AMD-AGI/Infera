# Screen: k39 (k38 + P 32k steps + P GMU 0.93) @ c960 vs E/200 (k38) on v3-030. After k38 the prefill side limits: P waiting
# 29 -> 42 avg and D running 326 -> 303 at c960 (E/200 vs E/190). k27 gave P -15% time per token (E/130). Gate forced by k38.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k39-k38-k27p.sh CONC=960 GATE=1 EST_MIN=115 AX_RETRY_S=99999; export ARM CONC GATE AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-030 job=379209 run=cr-E-210-k39-c960-s-1204T1133 start=2026-12-04T11:33:13Z min=90
