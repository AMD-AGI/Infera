# FORMAL k61 @ c768 repeat (N/010 was a fresh-node first run).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k61-k60-a4w4ep.sh CONC=768 GATE=1 EST_MIN=240; export ARM CONC GATE
set -a; source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/K/k60_mem.env; set +a
# rc=0 node=crsuse2-m2m-v3-162 job=394635 run=cr-N-040-k61-c768-rep-1208T1216 start=2026-12-08T12:16:37Z min=111
