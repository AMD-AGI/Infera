# k44 (12-05, crusoe) = k43 (k39 + decode MoE combine/GEMM2 overlap) + k42's prefill change (48k steps + P GMU 0.90): the P and D
# items together (analysis/k39-step-breakdown: gains compound only when both sides move). Needs DMOE_A4_TAG; GATE=1.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k43-k39-dmoeoverlap.sh
P_ARGS_X+=(--max-num-batched-tokens 49152)
export PREFILL_GMU=0.90
