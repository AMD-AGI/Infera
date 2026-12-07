# FORMAL k39 @ c1088 vs F/040 (k39 @ c1024) on v3-160: concurrency push on the best config (E/220 screen: c1024 +3.1% over
# c960, D running p50 377, D KV p50 0.80, P waiting p50 22 -> headroom left).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k39-k38-k27p.sh CONC=1088 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-160 job=382750 run=cr-F-050-k39-c1088-formal-1204T1643 start=2026-12-04T16:43:24Z min=117
