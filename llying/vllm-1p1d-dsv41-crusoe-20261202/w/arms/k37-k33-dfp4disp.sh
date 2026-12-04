# k37 (12-04, crusoe) = k33 (decode aiter MoE table 4096->2048 row) + k35's decode MXFP4 dispatch (instr/d_fp4_dispatch over
# d_fp8_dispatch: all-gather 2,768 instead of 5,328 B/token, expanded to MXFP8 locally for the same a8w4 experts; expected
# ~-2 ms/step at ~350 req/rank). Needs DMOE_TAG. Numerics change -> GATE=1. Judge vs k33 on the same node (E/180).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k33-k24-dmoecsv.sh
D_ENV_X+=(VPD_D_FP4_DISPATCH=1 VPD_D_FP4_DISPATCH_MIN_TOKENS=256 VPD_D_FP4_DISPATCH_QUANT=triton)
for _m in mxfp4_quant_rt d_fp8_dispatch d_fp4_dispatch; do
    [[ " ${EXTRA_INSTR:-} " == *" $_m "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} $_m"
done
