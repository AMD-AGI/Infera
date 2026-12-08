# FORMAL k50 @ c1280: k50 cut P queueing / TTFT p90 13 -> 9 s, so the peak may move past c1152 (D KV wall ~395-470 reqs/rank: watch preemptions).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k50-k45-plpt8k.sh CONC=1280 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-119 job=393425 run=cr-L-020-k50-c1280-1208T0431 start=2026-12-08T04:31:02Z min=122
