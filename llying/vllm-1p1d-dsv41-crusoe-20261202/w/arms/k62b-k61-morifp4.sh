# k62b (12-09, crusoe) = k61 + instr/d_mori_fp4 FP4 dispatch (VPD_D_MORI_FP4_DISPATCH=1): activations quantized to MXFP4
# (aiter per_1x32, same quantizer the experts used after dispatch) before MoRI dispatch; 10240 -> 2720 B per token.
# Unit test (job 398411, 2 GPUs, H 5120, 192 experts/rank, top-6): PASS (within stock's own nondeterminism); MoRI
# dispatch+combine at 1024 tok/rank 410 -> 281 us, MoE layer 1302 -> 1166 us. Not shippable until upstreamed.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k61-k60-a4w4ep.sh
EXTRA_INSTR="${EXTRA_INSTR:+$EXTRA_INSTR }d_mori_fp4"; export EXTRA_INSTR
D_ENV_X+=(VPD_D_MORI_FP4_DISPATCH=1)
