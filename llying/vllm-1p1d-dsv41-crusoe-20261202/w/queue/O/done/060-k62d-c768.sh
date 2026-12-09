# FORMAL k62d (k62c + MoRI AUTO launch config) @ c768 vs O/020 k62c.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k62d-k62c-moriauto.sh CONC=768 GATE=1 EST_MIN=240; export ARM CONC GATE
set -a; source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/K/k60_mem.env; set +a
# rc=0 node=crsuse2-m2m-v3-075 job=398975 run=cr-O-060-k62d-c768-1209T1705 start=2026-12-09T17:05:42Z min=111
