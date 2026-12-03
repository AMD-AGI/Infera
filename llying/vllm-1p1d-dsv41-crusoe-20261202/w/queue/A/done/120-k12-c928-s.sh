# Screen: k12 (k10 + decode prefill-schedule-interval 1) @ c928 vs A/110 (k10 @ c928 formal, components re-cut to 1200-2400 s).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k12-k10-dpsi1.sh CONC=928; export ARM CONC
# rc=0 node=crsuse2-m2m-v3-059 job=377382 run=cr-A-120-k12-c928-s-1203T0434 start=2026-12-03T04:34:01Z min=86
