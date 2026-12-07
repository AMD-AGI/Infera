# FORMAL (3600 s) k38 (k24 + decode a4w4 experts + fp4 dispatch passthrough + a4w4 table a4map4096to2048s) @ c960 on v3-160,
# GATE=1, vs F/010 (k24) and F/020 (k33) on the same node. Pulled ahead of the c1024 pushes by expected gain: unit tests
# -76..-161 us/MoE layer (~-4..-6 ms/step, ~6-8%); gate in E/200 passed (gsm8k 0.970, needles 32/32); E/200 screen in flight.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k38-k24-da4w4.sh CONC=960 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-160 job=382750 run=cr-F-025-k38-c960-formal-1204T1103 start=2026-12-04T11:03:11Z min=114
