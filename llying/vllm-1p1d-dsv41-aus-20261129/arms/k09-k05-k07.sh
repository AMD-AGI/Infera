# k09 (12-02, crusoe) = k05 (P: k01 SPF + UMBP lookahead, k02 sparse MLA fused Q RoPE) + k07 (D: c32 single-kernel top-k,
# c33 FlyDSL fp8 sparse MLA). P-side and D-side changes touch different legs, so they stack. Screening: k05 +2.0% (v3-059
# c896) / +1.2% (v3-018 c928); k07 +1.0% (v3-018 c928). c32 / c33 lines are repeated here (both read PARENT -> recursion).
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/k05-spf-smla.sh
[[ " ${EXTRA_INSTR:-} " == *" d_topk_single "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} d_topk_single"
D_ENV_X+=(VPD_D_TOPK1=1)
[[ " ${EXTRA_INSTR:-} " == *" d_smla_flydsl "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} d_smla_flydsl"
_V=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/instr/vendor/aiter8366-468965bd/aiter/ops/flydsl
_SPA=/usr/local/lib/python3.12/dist-packages/aiter/ops/flydsl
[[ " ${EXTRA_MOUNTS:-} " == *"sparse_mla_decode_fp8_h64"* ]] || EXTRA_MOUNTS="${EXTRA_MOUNTS:-} $_V/sparse_mla_decode_fp8_h64.py:$_SPA/sparse_mla_decode_fp8_h64.py:ro $_V/kernels/sparse_mla_decode_fp8_h64.py:$_SPA/kernels/sparse_mla_decode_fp8_h64.py:ro"
D_ENV_X+=(VPD_D_SMLA_FLYDSL=1)
