# FORMAL k61 @ c768: same-node reference for O/030 k62a.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k61-k60-a4w4ep.sh CONC=768 GATE=1 EST_MIN=240; export ARM CONC GATE
set -a; source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/K/k60_mem.env; set +a
# rc=1 node=crsuse2-m2m-v3-224 job=396629 run=cr-O-040-k61-c768-1208T1914 start=2026-12-08T19:14:49Z min=0
