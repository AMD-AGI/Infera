# k05 (12-02, crusoe) = c30 + k01 (P shortest-prefill-first with UMBP lookahead) + k02 (P sparse MLA fused Q RoPE):
# k02 on top of k01 through k02's PARENT hook. Compare with k01 / k02 alone on the same node.
PARENT=/shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k01-pspf-la.sh
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k02-psmla-rope.sh
