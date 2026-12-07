# Screen: k43 (k39 + decode MoE combine/GEMM2 overlap, instr/d_moe_overlap) @ c1216 vs I/010 (k39 @ c1216) on the same node,
# GATE=1. Unit test dmo1: -29..-48 us/MoE layer at gathered M 2048-2560 (~-1.3..-2 ms/step). ONLY if dmo2 (zero-row fix +
# one-exchange path) passes; otherwise delete before I/020 ends.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k43-k39-dmoeoverlap.sh CONC=1216 GATE=1 EST_MIN=115 AX_RETRY_S=99999; export ARM CONC GATE AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-208 job=385677 run=cr-I-025-k43-c1216-s-1205T1140 start=2026-12-05T11:40:36Z min=101
