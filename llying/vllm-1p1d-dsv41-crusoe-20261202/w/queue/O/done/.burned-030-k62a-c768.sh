# FORMAL k62a (k61 + MoRI AUTO launch config) @ c768 vs O/040 k61 same node (d_step_bins).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k62a-k61-moriauto.sh CONC=768 GATE=1 EST_MIN=240; export ARM CONC GATE
set -a; source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/K/k60_mem.env; set +a
# rc=1 node=crsuse2-m2m-v3-224 job=396629 run=cr-O-030-k62a-c768-1208T1912 start=2026-12-08T19:12:19Z min=2
