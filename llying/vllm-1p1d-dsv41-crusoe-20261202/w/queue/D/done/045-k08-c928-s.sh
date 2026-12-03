# Screen: k08 (decode FULL graph capture 2304 tokens) @ c928 vs 010 / 050; check the share of decode steps without a FULL graph.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k08-dgraph2304.sh CONC=928 GATE=1; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-018 job=377824 run=cr-D-045-k08-c928-s-1202T2232 start=2026-12-02T22:32:54Z min=91
