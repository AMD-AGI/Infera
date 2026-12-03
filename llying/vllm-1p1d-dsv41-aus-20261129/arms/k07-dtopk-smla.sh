# k07 (12-02, crusoe) = c30 + c32 (decode routed top-k as the single-launch Triton dsv4_topk, vllm#65742) + c33 (decode
# fp8 sparse MLA on aiter#8366's FlyDSL kernel, vllm#68996). Both decode-only, different kernels -> savings add; each
# alone is near the noise floor, so they are screened together. Unit tests 12-02 (v3-199): c32 PASS, -0.24..-0.26 ms /
# step (HIP 9.4-12.2 us -> 3.4-5.9 us per call x 40); c33 PASS (compiles on the image's FlyDSL 0.4.2; vs fp64 max rel
# 0.0018 vs Triton 0.024), -0.49 ms at 1,300 rows .. -0.81 ms at 2,048 rows per step. Expect the D decode-only fit
# intercept / slope to drop by ~0.75-1.1 ms per step in total. Check decode.log: "[d_topk_single] patched",
# "[d_smla_flydsl] ... FlyDSL fp8 sparse MLA decode: extra list=True, MXFP8 output=True" on both ranks.
# c32 and c33 both read PARENT (default c30); setting PARENT=c32 and sourcing c33 would make c32 source itself, so c32 is
# sourced on its default parent and c33's lines are repeated here.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c32-dtopk1.sh
[[ " ${EXTRA_INSTR:-} " == *" d_smla_flydsl "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} d_smla_flydsl"
_V=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/instr/vendor/aiter8366-468965bd/aiter/ops/flydsl
_SPA=/usr/local/lib/python3.12/dist-packages/aiter/ops/flydsl
[[ " ${EXTRA_MOUNTS:-} " == *"sparse_mla_decode_fp8_h64"* ]] || EXTRA_MOUNTS="${EXTRA_MOUNTS:-} $_V/sparse_mla_decode_fp8_h64.py:$_SPA/sparse_mla_decode_fp8_h64.py:ro $_V/kernels/sparse_mla_decode_fp8_h64.py:$_SPA/kernels/sparse_mla_decode_fp8_h64.py:ro"
D_ENV_X+=(VPD_D_SMLA_FLYDSL=1)
