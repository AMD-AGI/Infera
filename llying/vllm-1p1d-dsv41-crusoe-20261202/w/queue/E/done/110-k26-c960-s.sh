# Screen: k26 (k23 + instr/p_moe_chunk3 with the unequal MoE chunk split 27/46/27, shared-expert window OFF) @ c960 vs E/080 (k23
# @ c960) on this node. Unit test PASS (bit-exact); -3.44 ms per 16k P step vs chunk2 in the microbenchmark. Judge on the steplog-p
# full-step fit intercept; check prefill.log "[p_moe_chunk3] patched" and the split / clamped counters. Bit-exact -> no gate.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k26-k23-pmoechunk3.sh CONC=960 AX_RETRY_S=99999; export ARM CONC AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-030 job=379209 run=cr-E-110-k26-c960-s-1203T2044 start=2026-12-03T20:44:49Z min=87
