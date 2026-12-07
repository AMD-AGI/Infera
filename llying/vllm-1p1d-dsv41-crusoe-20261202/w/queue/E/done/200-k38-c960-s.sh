# Screen: k38 (k24 + decode a4w4 experts + fp4 dispatch passthrough + a4w4 table a4map4096to2048s) @ c960 vs E/180 (k33) / E/190 (k24) on v3-030; GATE=1.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k38-k24-da4w4.sh CONC=960 GATE=1 EST_MIN=115 AX_RETRY_S=99999; export ARM CONC GATE AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-030 job=379209 run=cr-E-200-k38-c960-s-1204T1000 start=2026-12-04T10:00:58Z min=92
