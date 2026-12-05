@gluon.jit
def _gemm_afp8wfp8_ragged_ring_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    as_ptr,
    bs_ptr,
    M,
    N: gl.constexpr,
    K: gl.constexpr,
    BM: gl.constexpr,
    BM_T: gl.constexpr,
    BN: gl.constexpr,
    BK: gl.constexpr,
    NBUF: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    B_CG: gl.constexpr,
    T_VEC: gl.constexpr,
    EPI: gl.constexpr = 0,
    BS_UNIFORM: gl.constexpr = 0,
    AS_PAIR: gl.constexpr = 0,
    PF: gl.constexpr = 0,
    A_REG: gl.constexpr = 0,
):
    STEPS: gl.constexpr = K // BK
    KG: gl.constexpr = K // 32
    SG: gl.constexpr = BK // 32
    NW: gl.constexpr = WARPS_M * WARPS_N
    GRID_N: gl.constexpr = N // BN
    ROWS: gl.constexpr = BM + BM_T
    gl.static_assert(not (A_REG and PF))
    gl.static_assert(N % BN == 0)
    gl.static_assert(K % BK == 0)
    gl.static_assert(NBUF >= 2)
    gl.static_assert(BM_T > 0)

    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 128], transposed=True, warps_per_cta=[WARPS_M, WARPS_N],
    )
    a_dot: gl.constexpr = gl.DotOperandLayout(0, mma, 16)
    b_dot: gl.constexpr = gl.DotOperandLayout(1, mma, 16)
    as_l: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(a_dot, [BM, SG])
    at_l: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(a_dot, [BM_T, SG])
    bs_l: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(b_dot, [BN, SG])
    TPR: gl.constexpr = BK // 16
    copy: gl.constexpr = gl.BlockedLayout([1, 16], [64 // TPR, TPR], [NW, 1], [1, 0])
    TPR_T: gl.constexpr = BK // T_VEC
    copy_t: gl.constexpr = gl.BlockedLayout([1, T_VEC], [64 // TPR_T, TPR_T], [NW, 1], [1, 0])
    sh: gl.constexpr = gl.SwizzledSharedLayout(16, 1, 8, [1, 0])
    lin: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    if B_CG:
        CM: gl.constexpr = ".cg"
    else:
        CM: gl.constexpr = ""
    pid = gl.program_id(0)
    pid_m = pid // GRID_N
    pid_n = pid % GRID_N
    row0 = pid_m * ROWS

    sm = gl.minimum(row0 + gl.arange(0, BM, gl.SliceLayout(1, as_l)), M - 1)
    sk = gl.arange(0, SG, gl.SliceLayout(0, as_l))
    smt = gl.minimum(row0 + BM + gl.arange(0, BM_T, gl.SliceLayout(1, at_l)), M - 1)
    skt = gl.arange(0, SG, gl.SliceLayout(0, at_l))
    sn = (pid_n * BN + gl.arange(0, BN, gl.SliceLayout(1, bs_l))) // 32
    sj = gl.arange(0, SG, gl.SliceLayout(0, bs_l))
    a_soff = sm[:, None] * KG + sk[None, :]
    t_soff = smt[:, None] * KG + skt[None, :]
    b_soff = sn[:, None] * KG + sj[None, :]
    sa_t = ()
    st_t = ()
    sb_t = ()
    if BS_UNIFORM:
        gl.static_assert(BK == 128)
        sb_t = _uniform_b_scales(bs_ptr, pid_n, bs_l, BN, KG, STEPS)
    if AS_PAIR:
        gl.static_assert((BK == 128) & (KG % 8 == 0))
        sa_t = _paired_a_scales(as_ptr, a_soff, as_l, BM, KG, STEPS)
        st_t = _paired_a_scales(as_ptr, t_soff, at_l, BM_T, KG, STEPS)
    for s in gl.static_range(STEPS):
        if not AS_PAIR:
            sa_t += (gl.load(as_ptr + a_soff + s * SG),)
            st_t += (gl.load(as_ptr + t_soff + s * SG),)
        if not BS_UNIFORM:
            sb_t += (gl.load(bs_ptr + b_soff + s * SG),)

    lr_a = gl.arange(0, BM, gl.SliceLayout(1, copy))
    lr_b = gl.arange(0, BN, gl.SliceLayout(1, copy))
    cols = gl.arange(0, BK, gl.SliceLayout(0, copy))
    lr_t = gl.arange(0, BM_T, gl.SliceLayout(1, copy_t))
    cols_t = gl.arange(0, BK, gl.SliceLayout(0, copy_t))
    a_col = cols[None, :] ^ ((lr_a[:, None] % 8) * 16)
    b_col = cols[None, :] ^ ((lr_b[:, None] % 8) * 16)
    t_col = cols_t[None, :] ^ ((lr_t[:, None] % 8) * 16)
    rows = gl.minimum(row0 + lr_a, M - 1)
    rows_t = gl.minimum(row0 + BM + lr_t, M - 1)
    nrow = pid_n * BN + lr_b
    a_off = rows[:, None] * K + a_col
    t_off = rows_t[:, None] * K + t_col
    b_off = nrow[:, None] * K + b_col
    a_off = gl.max_contiguous(gl.multiple_of(a_off, [1, 16]), [1, 16])
    t_off = gl.max_contiguous(gl.multiple_of(t_off, [1, T_VEC]), [1, T_VEC])
    b_off = gl.max_contiguous(gl.multiple_of(b_off, [1, 16]), [1, 16])

    a_bufs = ()
    t_bufs = ()
    b_bufs = ()
    for i in gl.static_range(NBUF):
        if not A_REG:
            a_bufs += (gl.allocate_shared_memory(gl.float8e4nv, [BM, BK], sh),)
            t_bufs += (gl.allocate_shared_memory(gl.float8e4nv, [BM_T, BK], sh),)
        b_bufs += (gl.allocate_shared_memory(gl.float8e4nv, [BN, BK], sh),)

    if A_REG:
        # A_REG: each wave reads only its own rows of A, so the main and tail A tiles are loaded straight into the
        # MFMA operand layout (no LDS); only B goes through the ring. A(g) is issued in the same iteration as B's
        # copy for step g, just before it, so the wait that lands B(g) has also retired A(g) (in-order returns).
        ra = gl.minimum(row0 + gl.arange(0, BM, gl.SliceLayout(1, a_dot)), M - 1)
        rt = gl.minimum(row0 + BM + gl.arange(0, BM_T, gl.SliceLayout(1, a_dot)), M - 1)
        ka = gl.arange(0, BK, gl.SliceLayout(0, a_dot))
        a_roff = gl.max_contiguous(gl.multiple_of(ra[:, None] * K + ka[None, :], [1, 16]), [1, 16])
        t_roff = gl.max_contiguous(gl.multiple_of(rt[:, None] * K + ka[None, :], [1, 16]), [1, 16])
        a_t = ()
        at_t = ()
        for s in gl.static_range(NBUF - 1):
            if s < STEPS:
                a_t += (gl.amd.cdna4.buffer_load(a_ptr, a_roff + s * BK),)
                at_t += (gl.amd.cdna4.buffer_load(a_ptr, t_roff + s * BK),)
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    b_bufs[s]._reinterpret(gl.float8e4nv, [BN, BK], lin), b_ptr, b_off + s * BK, cache_modifier=CM)
                gl.amd.cdna4.async_copy.commit_group()
        acc = gl.zeros([BM, BN], gl.float32, mma)
        acc_t = gl.zeros([BM_T, BN], gl.float32, mma)
        for s in gl.static_range(STEPS):
            if STEPS - 1 - s < NBUF - 2:
                gl.amd.cdna4.async_copy.wait_group(STEPS - 1 - s)
            else:
                gl.amd.cdna4.async_copy.wait_group(NBUF - 2)
            b = b_bufs[s % NBUF].permute((1, 0)).load(b_dot)
            if s + NBUF - 1 < STEPS:
                a_t += (gl.amd.cdna4.buffer_load(a_ptr, a_roff + (s + NBUF - 1) * BK),)
                at_t += (gl.amd.cdna4.buffer_load(a_ptr, t_roff + (s + NBUF - 1) * BK),)
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    b_bufs[(s + NBUF - 1) % NBUF]._reinterpret(gl.float8e4nv, [BN, BK], lin), b_ptr,
                    b_off + (s + NBUF - 1) * BK, cache_modifier=CM)
                gl.amd.cdna4.async_copy.commit_group()
            acc = gl.amd.cdna4.mfma_scaled(a_t[s], sa_t[s], "e4m3", b, sb_t[s], "e4m3", acc)
            acc_t = gl.amd.cdna4.mfma_scaled(at_t[s], st_t[s], "e4m3", b, sb_t[s], "e4m3", acc_t)
    elif PF:
        # PF: as in the ring kernel, step s's two MFMA chains run on fragments read during step s-1.
        gl.static_assert(NW >= 2)
        for s in gl.static_range(NBUF):
            if s < STEPS:
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    a_bufs[s]._reinterpret(gl.float8e4nv, [BM, BK], lin), a_ptr, a_off + s * BK)
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    t_bufs[s]._reinterpret(gl.float8e4nv, [BM_T, BK], lin), a_ptr, t_off + s * BK)
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    b_bufs[s]._reinterpret(gl.float8e4nv, [BN, BK], lin), b_ptr, b_off + s * BK, cache_modifier=CM)
                gl.amd.cdna4.async_copy.commit_group()
        if NBUF < STEPS:
            gl.amd.cdna4.async_copy.wait_group(NBUF - 1)
        else:
            gl.amd.cdna4.async_copy.wait_group(STEPS - 1)
        b = b_bufs[0].permute((1, 0)).load(b_dot)
        a = a_bufs[0].load(a_dot)
        at = t_bufs[0].load(a_dot)
        acc = gl.zeros([BM, BN], gl.float32, mma)
        acc_t = gl.zeros([BM_T, BN], gl.float32, mma)
        for s in gl.static_range(STEPS):
            if s + 1 < STEPS:
                if STEPS - 2 - s < NBUF - 2:
                    gl.amd.cdna4.async_copy.wait_group(STEPS - 2 - s)
                else:
                    gl.amd.cdna4.async_copy.wait_group(NBUF - 2)
                if s + NBUF < STEPS:
                    gl.amd.cdna4.async_copy.buffer_load_to_shared(
                        a_bufs[s % NBUF]._reinterpret(gl.float8e4nv, [BM, BK], lin), a_ptr, a_off + (s + NBUF) * BK)
                    gl.amd.cdna4.async_copy.buffer_load_to_shared(
                        t_bufs[s % NBUF]._reinterpret(gl.float8e4nv, [BM_T, BK], lin), a_ptr, t_off + (s + NBUF) * BK)
                    gl.amd.cdna4.async_copy.buffer_load_to_shared(
                        b_bufs[s % NBUF]._reinterpret(gl.float8e4nv, [BN, BK], lin), b_ptr, b_off + (s + NBUF) * BK,
                        cache_modifier=CM)
                    gl.amd.cdna4.async_copy.commit_group()
                bn = b_bufs[(s + 1) % NBUF].permute((1, 0)).load(b_dot)
                an = a_bufs[(s + 1) % NBUF].load(a_dot)
                atn = t_bufs[(s + 1) % NBUF].load(a_dot)
            acc = gl.amd.cdna4.mfma_scaled(a, sa_t[s], "e4m3", b, sb_t[s], "e4m3", acc)
            acc_t = gl.amd.cdna4.mfma_scaled(at, st_t[s], "e4m3", b, sb_t[s], "e4m3", acc_t)
            if s + 1 < STEPS:
                a = an
                at = atn
                b = bn
    else:
        for s in gl.static_range(NBUF - 1):
            if s < STEPS:
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    a_bufs[s]._reinterpret(gl.float8e4nv, [BM, BK], lin), a_ptr, a_off + s * BK)
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    t_bufs[s]._reinterpret(gl.float8e4nv, [BM_T, BK], lin), a_ptr, t_off + s * BK)
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    b_bufs[s]._reinterpret(gl.float8e4nv, [BN, BK], lin), b_ptr, b_off + s * BK, cache_modifier=CM)
                gl.amd.cdna4.async_copy.commit_group()

        acc = gl.zeros([BM, BN], gl.float32, mma)
        acc_t = gl.zeros([BM_T, BN], gl.float32, mma)
        for s in gl.static_range(STEPS):
            if STEPS - 1 - s < NBUF - 2:
                gl.amd.cdna4.async_copy.wait_group(STEPS - 1 - s)
            else:
                gl.amd.cdna4.async_copy.wait_group(NBUF - 2)
            b = b_bufs[s % NBUF].permute((1, 0)).load(b_dot)
            a = a_bufs[s % NBUF].load(a_dot)
            at = t_bufs[s % NBUF].load(a_dot)
            if s + NBUF - 1 < STEPS:
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    a_bufs[(s + NBUF - 1) % NBUF]._reinterpret(gl.float8e4nv, [BM, BK], lin), a_ptr, a_off + (s + NBUF - 1) * BK)
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    t_bufs[(s + NBUF - 1) % NBUF]._reinterpret(gl.float8e4nv, [BM_T, BK], lin), a_ptr, t_off + (s + NBUF - 1) * BK)
                gl.amd.cdna4.async_copy.buffer_load_to_shared(
                    b_bufs[(s + NBUF - 1) % NBUF]._reinterpret(gl.float8e4nv, [BN, BK], lin), b_ptr, b_off + (s + NBUF - 1) * BK,
                    cache_modifier=CM)
                gl.amd.cdna4.async_copy.commit_group()
            acc = gl.amd.cdna4.mfma_scaled(a, sa_t[s], "e4m3", b, sb_t[s], "e4m3", acc)
            acc_t = gl.amd.cdna4.mfma_scaled(at, st_t[s], "e4m3", b, sb_t[s], "e4m3", acc_t)

    if EPI == 1:
        # Round to bf16 first, then exchange through LDS so each lane stores 16 contiguous bytes.
        out_l: gl.constexpr = gl.BlockedLayout([1, 8], [64 // (BN // 8), BN // 8], [NW, 1], [1, 0])
        ce = acc.to(c_ptr.dtype.element_ty)
        ce = gl.convert_layout(ce, out_l)
        on = pid_n * BN + gl.arange(0, BN, gl.SliceLayout(0, out_l))
        om = row0 + gl.arange(0, BM, gl.SliceLayout(1, out_l))
        gl.store(c_ptr + om[:, None] * N + on[None, :], ce, mask=(om[:, None] < M) & (on[None, :] < N))
        cet = acc_t.to(c_ptr.dtype.element_ty)
        cet = gl.convert_layout(cet, out_l)
        omt = row0 + BM + gl.arange(0, BM_T, gl.SliceLayout(1, out_l))
        gl.store(c_ptr + omt[:, None] * N + on[None, :], cet, mask=(omt[:, None] < M) & (on[None, :] < N))
    else:
        on = pid_n * BN + gl.arange(0, BN, gl.SliceLayout(0, mma))
        om = row0 + gl.arange(0, BM, gl.SliceLayout(1, mma))
        gl.store(c_ptr + om[:, None] * N + on[None, :], acc.to(c_ptr.dtype.element_ty),
                 mask=(om[:, None] < M) & (on[None, :] < N))
        omt = row0 + BM + gl.arange(0, BM_T, gl.SliceLayout(1, mma))
        gl.store(c_ptr + omt[:, None] * N + on[None, :], acc_t.to(c_ptr.dtype.element_ty),
                 mask=(omt[:, None] < M) & (on[None, :] < N))
