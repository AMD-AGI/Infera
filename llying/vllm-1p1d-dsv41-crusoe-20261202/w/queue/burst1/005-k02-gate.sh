# k02 = c30 + P sparse MLA fused Q RoPE (vllm#67800 + aiter#7997): comes up, gate passes, patch lines present.
# Only meaningful if 001b printed RESULT PASS; delete this entry otherwise.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k02-psmla-rope.sh GATE=1 STOP_AFTER_GATE=1 EST_MIN=60
export ARM GATE STOP_AFTER_GATE
