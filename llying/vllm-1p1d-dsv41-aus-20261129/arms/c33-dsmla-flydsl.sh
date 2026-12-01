# c33 (12-01, AUS) = c30 (or PARENT=.../c32-dtopk1.sh once c32 is adopted) + decode fp8 sparse MLA on aiter's FlyDSL
# kernel instead of the Triton sparse_mla_fwd (instr/d_smla_flydsl.py = vllm#68996, open draft; kernel = ROCm/aiter#8366,
# closed unmerged, vendored in instr/vendor/aiter8366-468965bd and mounted into the image's aiter here).
# analysis/decode-kernel-backports.zh-CN.md #2: sparse MLA ~4 ms per ~82 ms step (94 us x 43); PR 1.15-1.18x at
# 768-2048 rows -> expect ~0.5 ms/step (~0.6%). Numerics: P with 2 e4m3 terms (closer to fp64 than Triton's 1) -> GATE=1.
# PREREQUISITE: scripts/decode_backport_test.sh s1 d_smla_flydsl_test.py must PASS on this image (step 0: aiter#8366's
# base wants FlyDSL >= 0.5.0, the image has 0.4.2; if the kernel does not compile, the module logs one warning and runs
# Triton -- the arm would then measure nothing). Check decode.log for "[d_smla_flydsl] ... FlyDSL fp8 sparse MLA decode:
# extra list=True, MXFP8 output=True" (and extra list=False for SWA-only layers) on both ranks, and no "not compiled
# before capture"; compare the D step fit with the parent's.
PARENT=${PARENT:-/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c30-dmnbt-np.sh}
source "$PARENT"
[[ " ${EXTRA_INSTR:-} " == *" d_smla_flydsl "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} d_smla_flydsl"
_V=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/instr/vendor/aiter8366-468965bd/aiter/ops/flydsl
_SPA=/usr/local/lib/python3.12/dist-packages/aiter/ops/flydsl
[[ " ${EXTRA_MOUNTS:-} " == *"sparse_mla_decode_fp8_h64"* ]] || EXTRA_MOUNTS="${EXTRA_MOUNTS:-} $_V/sparse_mla_decode_fp8_h64.py:$_SPA/sparse_mla_decode_fp8_h64.py:ro $_V/kernels/sparse_mla_decode_fp8_h64.py:$_SPA/kernels/sparse_mla_decode_fp8_h64.py:ro"
D_ENV_X+=(VPD_D_SMLA_FLYDSL=1)
