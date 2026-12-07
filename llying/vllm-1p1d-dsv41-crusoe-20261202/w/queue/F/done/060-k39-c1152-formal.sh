# FORMAL k39 @ c1152 vs F/050 (k39 @ c1088) -- only if c1088 still gains over c1024 (F/040 799,605) and D KV / P queue allow;
# otherwise replace with the best screened candidate from G.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k39-k38-k27p.sh CONC=1152 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-160 job=382750 run=cr-F-060-k39-c1152-formal-1204T1840 start=2026-12-04T18:40:54Z min=119
