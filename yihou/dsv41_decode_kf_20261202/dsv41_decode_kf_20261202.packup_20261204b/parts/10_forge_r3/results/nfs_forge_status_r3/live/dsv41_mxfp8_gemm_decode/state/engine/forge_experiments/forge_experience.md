# Forge experience ledger

## Recent iterations
- iter 1: REVERT (correct but not faster): mean case speedup=0.999444x vs best=1.000000x
    files: gemm_decode.py | changed
- iter 2: REVERT (correct but not faster): mean case speedup=0.998593x vs best=1.000000x
    files: aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py | changed; aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py | changed; gemm_decode.py | changed
    + A8: gl.constexpr = 0,
    - a_off = gl.max_contiguous(gl.multiple_of(a_off, [1, 16]), [1, 16])
    + if A8:
    + gl.static_assert((BM == 16) & (BK == 128) & ((NW == 1) | (NW == 2) | (NW == 4)))
    + AV: gl.constexpr = 16 if NW == 1 else 4
    + copy8: gl.constexpr = gl.BlockedLayout([1, AV], [64 * AV // BK, BK // AV], [NW, 1], [1, 0])
    + lr8 = gl.arange(0, 8, gl.SliceLayout(1, copy8))
- iter 3: REVERT (correct but not faster): mean case speedup=1.002272x vs best=1.000000x
    files: aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py | changed; aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py | changed; gemm_decode.py | changed
    + PF: gl.constexpr = 0,
    - if s < STEPS:
    - b_bufs[s]._reinterpret(gl.float8e4nv, [BN, BK], lin), b_ptr, b_off + s * BK, cache_modifier=CM)
    - acc = gl.zeros([BM, BN], gl.float32, mma)
    - acc_t = gl.zeros([BM_T, BN], gl.float32, mma)
    - if STEPS - 1 - s < NBUF - 2:
    + if PF:
- iter 4: REVERT (correct but not faster): mean case speedup=1.000539x vs best=1.000000x
    files: gemm_decode.py | changed
- iter 5: KEPT — new best mean case speedup=1.002057x
    files: aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py | changed; aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py | changed; gemm_decode.py | changed
    + A8: gl.constexpr = 0,
    - a_off = gl.max_contiguous(gl.multiple_of(a_off, [1, 16]), [1, 16])
    + if A8:
    + gl.static_assert((BM == 16) & (BK == 128) & ((NW == 1) | (NW == 2) | (NW == 4)))
    + AV: gl.constexpr = 16 if NW == 1 else 4
    + copy8: gl.constexpr = gl.BlockedLayout([1, AV], [64 * AV // BK, BK // AV], [NW, 1], [1, 0])
    + lr8 = gl.arange(0, 8, gl.SliceLayout(1, copy8))
- iter 6: REVERT (correct but not faster): mean case speedup=1.002256x vs best=1.002057x
    files: gemm_decode.py | changed
- iter 7: REVERT (correct but not faster): mean case speedup=1.002863x vs best=1.002057x
    files: aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py | changed; aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py | changed; gemm_decode.py | changed
    - def _ring_scales(as_ptr, bs_ptr, M, pid_m, pid_n, SOFF, as_l: gl.constexpr, bs_l: gl.constexpr, BM: 
    + def _ring_scales(as_ptr, bs_ptr, M, row0, pid_n, SOFF, as_l: gl.constexpr, bs_l: gl.constexpr, BM: g
    - sm = gl.minimum(pid_m * BM + gl.arange(0, BM, gl.SliceLayout(1, as_l)), M - 1)
    + sm = gl.minimum(row0 + gl.arange(0, BM, gl.SliceLayout(1, as_l)), M - 1)
    + if A8:
    + RB: gl.constexpr = 8
    + RB: gl.constexpr = BM
- iter 8: REVERT (correct but not faster): mean case speedup=1.003449x vs best=1.002057x
    files: aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py | changed; aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py | changed; gemm_decode.py | changed
    - def _ring_scales(as_ptr, bs_ptr, M, pid_m, pid_n, SOFF, as_l: gl.constexpr, bs_l: gl.constexpr, BM: 
    + def _ring_scales(as_ptr, bs_ptr, M, row0, pid_n, SOFF, as_l: gl.constexpr, bs_l: gl.constexpr, BM: g
    - sm = gl.minimum(pid_m * BM + gl.arange(0, BM, gl.SliceLayout(1, as_l)), M - 1)
    + sm = gl.minimum(row0 + gl.arange(0, BM, gl.SliceLayout(1, as_l)), M - 1)
    + if A8:
    + RB: gl.constexpr = 8
    + RB: gl.constexpr = BM
- iter 9: REVERT (correct but not faster): mean case speedup=1.001005x vs best=1.002057x
    files: aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py | changed; aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py | changed; gemm_decode.py | changed
    - def _ring_scales(as_ptr, bs_ptr, M, pid_m, pid_n, SOFF, as_l: gl.constexpr, bs_l: gl.constexpr, BM: 
    + def _ring_scales(as_ptr, bs_ptr, M, row0, pid_n, SOFF, as_l: gl.constexpr, bs_l: gl.constexpr, BM: g
    - sm = gl.minimum(pid_m * BM + gl.arange(0, BM, gl.SliceLayout(1, as_l)), M - 1)
    + sm = gl.minimum(row0 + gl.arange(0, BM, gl.SliceLayout(1, as_l)), M - 1)
    + if A8:
    + RB: gl.constexpr = 8
    + RB: gl.constexpr = BM
- iter 10: REVERT (correct but not faster): mean case speedup=1.001396x vs best=1.002057x
    files: aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py | changed; aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py | changed; gemm_decode.py | changed
    - def _ring_scales(as_ptr, bs_ptr, M, pid_m, pid_n, SOFF, as_l: gl.constexpr, bs_l: gl.constexpr, BM: 
    + def _ring_scales(as_ptr, bs_ptr, M, row0, pid_n, SOFF, as_l: gl.constexpr, bs_l: gl.constexpr, BM: g
    - sm = gl.minimum(pid_m * BM + gl.arange(0, BM, gl.SliceLayout(1, as_l)), M - 1)
    + sm = gl.minimum(row0 + gl.arange(0, BM, gl.SliceLayout(1, as_l)), M - 1)
    + if A8:
    + RB: gl.constexpr = 8
    + RB: gl.constexpr = BM
- iter 11: REVERT (correct but not faster): mean case speedup=1.001291x vs best=1.002057x
    files: aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py | changed; aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py | changed; gemm_decode.py | changed
    - def _ring_scales(as_ptr, bs_ptr, M, pid_m, pid_n, SOFF, as_l: gl.constexpr, bs_l: gl.constexpr, BM: 
    + def _ring_scales(as_ptr, bs_ptr, M, row0, pid_n, SOFF, as_l: gl.constexpr, bs_l: gl.constexpr, BM: g
    - sm = gl.minimum(pid_m * BM + gl.arange(0, BM, gl.SliceLayout(1, as_l)), M - 1)
    + sm = gl.minimum(row0 + gl.arange(0, BM, gl.SliceLayout(1, as_l)), M - 1)
    + if A8:
    + RB: gl.constexpr = 8
    + RB: gl.constexpr = BM
- iter 12: REVERT (correct but not faster): mean case speedup=1.000680x vs best=1.002057x
    files: aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py | changed; aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py | changed; gemm_decode.py | changed
    + SPLITS: gl.constexpr = 1,
    - STEPS: gl.constexpr = K // BK
    + STEPS_ALL: gl.constexpr = K // BK
    + STEPS: gl.constexpr = (STEPS_ALL + SPLITS - 1) // SPLITS
    + DUP: gl.constexpr = STEPS * SPLITS - STEPS_ALL
    + gl.static_assert((SPLITS == 1) | (PF == 0))
    - pid_m = pid // GRID_N
- iter 13: KEPT — new best mean case speedup=1.004970x
    files: aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py | changed; aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py | changed; gemm_decode.py | changed
    - def _ring_scales(as_ptr, bs_ptr, M, pid_m, pid_n, SOFF, as_l: gl.constexpr, bs_l: gl.constexpr, BM: 
    + def _ring_scales(as_ptr, bs_ptr, M, row0, pid_n, SOFF, as_l: gl.constexpr, bs_l: gl.constexpr, BM: g
    - sm = gl.minimum(pid_m * BM + gl.arange(0, BM, gl.SliceLayout(1, as_l)), M - 1)
    + sm = gl.minimum(row0 + gl.arange(0, BM, gl.SliceLayout(1, as_l)), M - 1)
    + if A8:
    + RB: gl.constexpr = 8
    + RB: gl.constexpr = BM
- iter 14: REVERT (correct but not faster): mean case speedup=1.005183x vs best=1.004970x
    files: aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py | changed; aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py | changed
    - gl.static_assert(K % (BK * SPLITS) == 0)
    - STEPS: gl.constexpr = K // BK // SPLITS
    + gl.static_assert(K % BK == 0)
    + KS: gl.constexpr = K // BK
    + STEPS: gl.constexpr = (KS + SPLITS - 1) // SPLITS
    + RAG: gl.constexpr = STEPS * SPLITS - KS
    + gl.static_assert((RAG == 0) | (AS_PAIR == 0))
- iter 15: REVERT (correct but not faster): mean case speedup=1.005094x vs best=1.004970x
    files: gemm_decode.py | changed
- iter 16: REVERT (correct but not faster): mean case speedup=1.004289x vs best=1.004970x
    files: aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py | changed; aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py | changed; gemm_decode.py | changed
    + RAG: gl.constexpr = 0,
    - gl.static_assert(K % (BK * SPLITS) == 0)
    - STEPS: gl.constexpr = K // BK // SPLITS
    + if RAG > 0:
    + STEPS: gl.constexpr = (K // BK + SPLITS - 1) // SPLITS
    + gl.static_assert(SPLITS * STEPS - K // BK == RAG)
    + gl.static_assert((not AS_PAIR) or ((STEPS % 2 == 0) and ((K // BK - STEPS) % 2 == 0)))
- iter 17: REVERT (correct but not faster): mean case speedup=1.005099x vs best=1.004970x
    files: aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py | changed; aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py | changed; gemm_decode.py | changed
    + def _acc_pin(acc):
    + return gl.inline_asm_elementwise("", "=v,0", [acc], dtype=gl.float32, is_pure=False, pack=1)
    + def _gemm_afp8wfp8_ring_pf_kernel(
    + WARPS_M: gl.constexpr,
    + WARPS_N: gl.constexpr,
    + KO_LDS: gl.constexpr = 0,
    + STEPS: gl.constexpr = K // BK
- iter 18: KEPT — new best mean case speedup=1.010836x
    files: aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py | changed; aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py | changed; gemm_decode.py | changed
    + RAG: gl.constexpr = 0,
    - gl.static_assert(K % (BK * SPLITS) == 0)
    - STEPS: gl.constexpr = K // BK // SPLITS
    + if RAG > 0:
    + STEPS: gl.constexpr = (K // BK + SPLITS - 1) // SPLITS
    + gl.static_assert(SPLITS * STEPS - K // BK == RAG)
    + gl.static_assert((not AS_PAIR) or ((STEPS % 2 == 0) and ((K // BK - STEPS) % 2 == 0)))
- iter 19: REVERT (correct but not faster): mean case speedup=1.010814x vs best=1.010836x
    files: aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py | changed; aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py | changed
    + A_REG: gl.constexpr = 0,
    - a_bufs += (gl.allocate_shared_memory(gl.float8e4nv, [BM, BK], sh),)
    - t_bufs += (gl.allocate_shared_memory(gl.float8e4nv, [BM_T, BK], sh),)
    + if not A_REG:
    + a_bufs += (gl.allocate_shared_memory(gl.float8e4nv, [BM, BK], sh),)
    + t_bufs += (gl.allocate_shared_memory(gl.float8e4nv, [BM_T, BK], sh),)
    - if PF:
