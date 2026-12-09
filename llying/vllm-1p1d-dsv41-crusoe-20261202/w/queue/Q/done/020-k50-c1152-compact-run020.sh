# FORMAL k50 @ c1152, fresh node second run with compact_memory before launch (run_queue.sbatch 12-09). Q/010 vs Q/020: first-run slowness fixed?
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k50-k45-plpt8k.sh CONC=1152 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-186 job=399865 run=cr-Q-020-k50-c1152-compact-run020-1209T1707 start=2026-12-09T17:07:07Z min=117
