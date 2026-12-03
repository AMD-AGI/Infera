# Screen: k10 (k05 + k07 + k08) @ c928 on v3-018 vs D/010 / D/050 (c30); replicates the final combination on a second node.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k10-k09-k08.sh CONC=928 GATE=1; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-018 job=377824 run=cr-D-060-k10-c928-s-1203T0130 start=2026-12-03T01:30:49Z min=91
