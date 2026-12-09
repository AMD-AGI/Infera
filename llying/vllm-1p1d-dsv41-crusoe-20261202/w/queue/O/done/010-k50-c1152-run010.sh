# FORMAL k50 @ c1152, fresh-node first run: first-run slowness check with node_prime keep<=100 + buddyinfo log (analysis/first-run-slowness). Compare 010 vs 020 P full-step time.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k50-k45-plpt8k.sh CONC=1152 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-075 job=398975 run=cr-O-010-k50-c1152-run010-1209T0852 start=2026-12-09T08:52:10Z min=138
