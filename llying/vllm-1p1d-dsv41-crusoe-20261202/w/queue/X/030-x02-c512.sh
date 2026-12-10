# X/030 (P8D8 M1) FORMAL x02 @ c512: same P and node pair as X/020; D8 = DEP8 with k62c's decode MoE (aiter a4w4 experts
# on MoRI EPv1 + d_mori_fp4 FP4 dispatch + p2p combine) instead of MegaMoE + fused_ep8 + S49. Same c as 020 (see there)
# so the D step bins at equal running requests per rank compare the two EP8 MoE paths on the same nodes.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/x02-p2-d8dep8k62c.sh CONC=512 GATE=1 EST_MIN=250
export ARM CONC GATE
entry_main() { bash "$snap/pipeline_xn.sh"; }
