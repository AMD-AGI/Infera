# Screen (placeholder, revisit when E/210 lands ~13:30): k39 @ c1024 vs E/210 (k39 @ c960) on v3-030 -- concurrency headroom
# once P has the 32k-step headroom; F/040 is the formal counterpart.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k39-k38-k27p.sh CONC=1024 GATE=1 EST_MIN=115 AX_RETRY_S=99999; export ARM CONC GATE AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-030 job=379209 run=cr-E-220-k39-c1024-s-1204T1303 start=2026-12-04T13:03:34Z min=92
