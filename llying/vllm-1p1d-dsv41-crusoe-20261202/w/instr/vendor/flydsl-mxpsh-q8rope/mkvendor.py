"""Build w/instr/vendor/flydsl-mxpsh-q8rope/mxscale_preshuffle_q8rope.py from aiter 0.1.29's
aiter/ops/flydsl/kernels/gemm/mxscale_preshuffle.py (read as text; anchors must match exactly once)."""
import hashlib, sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
BASE = "22993d47330f5066da430663f73f2a9b3320b454"
d = s.encode()
assert hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest() == BASE, "unexpected base"


def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (n, old[:80])
    s = s.replace(old, new)


HDR = '''# VPD VENDORED COPY (12-05, crusoe, w/instr/p_wqb_fuse.py): aiter 0.1.29 aiter/ops/flydsl/kernels/gemm/mxscale_preshuffle.py
# (git blob 22993d47330f5066da430663f73f2a9b3320b454) + an optional fp8 "q" epilogue (Constexpr epi / epi_pack, kernel
# launcher launch_gemm_epi). Loaded under a private module name; the image's aiter is NOT modified. Built by
# w/instr/vendor/flydsl-mxpsh-q8rope/mkvendor.py; every change is marked "vpd q8".
'''
s = HDR + s

# the copy loads as a top-level private module (no package): its one relative import becomes absolute
rep('''            from ..mfma_preshuffle_pipeline import xcd_remap_bx_by''',
    '''            from aiter.ops.flydsl.kernels.mfma_preshuffle_pipeline import xcd_remap_bx_by  # vpd q8: was relative''')
assert "from ." not in s, "another relative import"

# helpers + constants
rep('''_A_ELEM = {"fp4": Float4E2M1FN, "fp6": Float6E2M3FN, "fp8": Float8E4M3FN}''',
    '''# vpd q8: DeepSeek-V4.1 q geometry (head_dim 512, GPT-J RoPE on columns 448..511, cos | sin rows of 64 fp32).
_Q_HEAD_DIM = 512
_Q_ROPE_START = 448
_Q_ROPE_HALF = 32
_Q_CS_W = 64


def _vpd_pack_fp8(v):
    """vpd q8: saturating round-to-nearest e4m3 of four fp32 (aiter gather_gemm_8wave._pack_fp8), packed in one i32
    (byte i = v[i])."""
    clipped = [
        (v[i] > 448.0).select(
            fx.Float32(448.0), (v[i] < -448.0).select(fx.Float32(-448.0), v[i])
        )
        for i in range_constexpr(4)
    ]
    lo = rocdl.cvt_pk_fp8_f32(T.i32, clipped[0], clipped[1], fx.Int32(0), False)
    return rocdl.cvt_pk_fp8_f32(T.i32, clipped[2], clipped[3], lo, True)


_A_ELEM = {"fp4": Float4E2M1FN, "fp6": Float6E2M3FN, "fp8": Float8E4M3FN}''')

# E1 signature of _launch_gemm_impl (first of the three identical tails is _launch_gemm_impl's)
old_sig = '''    l2_reduce: Constexpr[bool] = False,
):
    BM, BN, BK = tile_m, tile_n, tile_k'''
rep(old_sig, '''    l2_reduce: Constexpr[bool] = False,
    epi: Constexpr[str] = "none",  # vpd q8: "none" | "q8" | "q8rope"
    epi_pack: Constexpr[int] = 0,  # vpd q8: 0 byte stores, 1 dword stores (4x4 lane transpose)
):
    BM, BN, BK = tile_m, tile_n, tile_k''')

# E2 validation
rep('''    num_acc_n = (BN // num_waves) // 16  # 16-col n-subblocks per wave
''', '''    num_acc_n = (BN // num_waves) // 16  # 16-col n-subblocks per wave
    # vpd q8: the fp8 q epilogue replaces the plain multi-row store of a no-split, row-scale, batch-1 launch only.
    _epi = epi != "none"
    if const_expr(_epi):
        assert epi in ("q8", "q8rope"), f"epi {epi}"
        assert epi_pack in (0, 1), f"epi_pack {epi_pack}"
        assert k_batch == 1 and not splitk_fused and not small_m_bf16, "epi: no split-K / small-M path"
        assert batch == 1 and c_row_stride < 0 and c_batch_stride < 0, "epi: plain [M, N] output"
        assert BM % 16 == 0 and not multi_row_tile, "epi: tile_m 16 single-row path not supported"
        if const_expr(epi == "q8rope"):
            # A wave's columns never straddle the RoPE boundary or a head: the RoPE test is wave-uniform.
            assert N % _Q_HEAD_DIM == 0, f"q8rope: N {N}"
            assert _Q_ROPE_START % (BN // num_waves) == 0, f"q8rope: {BN // num_waves} columns a wave"
''')

# E3 kernel name
rep('''    if fused_l2:
        _kname += "_l2"
''', '''    if fused_l2:
        _kname += "_l2"
    if _epi:
        _kname += f"_{epi}p{epi_pack}"  # vpd q8
''')

# E4 store element
rep('''        else:
            store_elem = out_elem
            _ebytes = 2
            c_addr = arg_c
''', '''        else:
            store_elem = out_elem
            _ebytes = 2
            if const_expr(_epi):  # vpd q8: one e4m3 byte per output
                store_elem = Int8
                _ebytes = 1
            c_addr = arg_c
''')

# E5 copy atom
rep('''        else:
            c_copy = fx.make_copy_atom(
                fx.rocdl.BufferCopy16b(_SC1 if splitk_fused else 0), store_elem
            )
        c_rstride = fx.Int32(c_stride)
''', '''        else:
            c_copy = fx.make_copy_atom(
                fx.rocdl.BufferCopy16b(_SC1 if splitk_fused else 0), store_elem
            )
        if const_expr(_epi):  # vpd q8
            c_copy = fx.make_copy_atom(fx.rocdl.BufferCopy8b(), Int8)
        c_rstride = fx.Int32(c_stride)
''')

# E6 the epilogue
EPI = '''        elif const_expr(_epi):
            # vpd q8: per output, exactly the stock chain GEMM(bf16 store) -> fusedDeepseekV4FullCacheKernel Q store:
            # fp32 acc -> bf16 (RNE, the stock store) -> fp32 [-> GPT-J RoPE, fma(x, cos, x_partner * +-sin), on head
            # columns >= 448; cos | sin of the row's position from arg_out = [M, 64] fp32] -> * q_scale_inv (one fp32
            # at arg_semaphore) -> saturate +-448 -> e4m3 (RNE).
            f32_ptr_ty = fx.PointerType.get(
                Float32.ir_type, address_space=fx.AddressSpace.Global, alignment=4
            )
            f32_ld = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), Float32)
            qs_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(
                    fx.Tensor(
                        fx.make_view(
                            fx.inttoptr(f32_ptr_ty, arg_semaphore),
                            fx.make_layout(1 << 28, 1),
                        )
                    ),
                    max_size=False,
                    num_records_bytes=fx.Int64(4),
                ),
                fx.make_layout(1, 1),
            )
            qs_reg = fx.make_rmem_tensor(fx.make_layout(1, 1), Float32)
            fx.copy(f32_ld, fx.slice(qs_div, (None, 0)), qs_reg)
            qsi4 = fx.full(4, Vec(fx.memref_load_vec(qs_reg))[0], Float32)
            reg8 = fx.make_rmem_tensor(fx.make_layout(1, 1), Int8)
            reg32 = fx.make_rmem_tensor(fx.make_layout(1, 1), Int32)
            if const_expr(epi_pack == 1):
                i32_ptr_ty = fx.PointerType.get(
                    Int32.ir_type, address_space=fx.AddressSpace.Global, alignment=4
                )
                c_flat32 = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(
                        fx.Tensor(
                            fx.make_view(
                                fx.inttoptr(i32_ptr_ty, c_tile_addr),
                                fx.make_layout(1 << 28, 1),
                            )
                        ),
                        max_size=False,
                        num_records_bytes=c_nrec,
                    ),
                    fx.make_layout(1, 1),
                )
                c_copy32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), Int32)
                # 4 lanes (adjacent columns) x 4 rows -> lane k of the group stores row k's 4 bytes as one dword.
                q_k = lane_mod_16 % 4
                q_src0 = (lane - q_k) * 4
                q_sh = q_k * 8

            def _q8_store(v4, row_local, col):
                # byte ii of `packed` = row row_local + ii, column col
                packed = fx.Int32(_vpd_pack_fp8(v4 * qsi4))
                if const_expr(epi_pack == 0):
                    vals = fx.full(1, packed, Int32).bitcast(Int8)
                    for ii in range_constexpr(4):
                        fx.memref_store_vec(fx.full(1, vals[ii], Int8), reg8)
                        fx.copy(c_copy, reg8, c_flat[None, (row_local + ii) * c_rstride + col])
                else:
                    word = fx.Int32(0)
                    for t in range_constexpr(4):
                        w = fx.Int32(rocdl.ds_bpermute(T.i32, q_src0 + t * 4, packed))
                        word = word | (((w >> q_sh) & fx.Int32(255)) << fx.Int32(t * 8))
                    fx.memref_store_vec(fx.full(1, word, Int32), reg32)
                    dw = ((row_local + q_k) * c_rstride + col - q_k) // 4
                    fx.copy(c_copy32, reg32, fx.slice(c_flat32, (None, dw)))

            def _plain_q8():
                for mi in range_constexpr(m_chunks):
                    row_local = mi * 16 + lane_div_16 * 4
                    for ni in range_constexpr(num_acc_n):
                        col = col_w + ni * 16
                        x = Vec(accs[mi * num_acc_n + ni]).to(BFloat16).to(Float32)
                        _q8_store(x, row_local, col)

            if const_expr(epi == "q8"):
                _plain_q8()
            else:
                cs_div = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(
                        fx.Tensor(
                            fx.make_view(
                                fx.inttoptr(
                                    f32_ptr_ty,
                                    arg_out + fx.Int64(bx_m) * fx.Int64(_Q_CS_W * 4),
                                ),
                                fx.make_layout(1 << 28, 1),
                            )
                        ),
                        max_size=False,
                        num_records_bytes=fx.Int64(_rows_wg) * fx.Int64(_Q_CS_W * 4),
                    ),
                    fx.make_layout(1, 1),
                )
                # head column of this wave's first column: wave-uniform (BN // num_waves divides 448 and 512)
                hc0 = (by_n + fx.Int32(wave) * fx.Int32(BN // num_waves)) % fx.Int32(_Q_HEAD_DIM)
                q_odd = (lane_mod_16 % 2) == 1
                if hc0 < fx.Int32(_Q_ROPE_START):
                    _plain_q8()

                def _rope_q8():
                    for mi in range_constexpr(m_chunks):
                        row_local = mi * 16 + lane_div_16 * 4
                        for ni in range_constexpr(num_acc_n):
                            col = col_w + ni * 16
                            x = Vec(accs[mi * num_acc_n + ni]).to(BFloat16).to(Float32)
                            j = (hc0 - fx.Int32(_Q_ROPE_START) + lane_mod_16 + ni * 16) // 2
                            cregs = []
                            sregs = []
                            for ii in range_constexpr(4):
                                cr = fx.make_rmem_tensor(fx.make_layout(1, 1), Float32)
                                sr = fx.make_rmem_tensor(fx.make_layout(1, 1), Float32)
                                cbase = (row_local + ii) * _Q_CS_W + j
                                fx.copy(f32_ld, fx.slice(cs_div, (None, cbase)), cr)
                                fx.copy(f32_ld, fx.slice(cs_div, (None, cbase + _Q_ROPE_HALF)), sr)
                                cregs.append(cr)
                                sregs.append(sr)
                            xps = []
                            for ii in range_constexpr(4):
                                pb = rocdl.ds_bpermute(
                                    T.i32, (lane ^ 1) * 4, x[ii].bitcast(fx.Int32)
                                )
                                xps.append(fx.Int32(pb).bitcast(Float32))
                            cosv = []
                            ssin = []
                            for ii in range_constexpr(4):
                                c_v = Vec(fx.memref_load_vec(cregs[ii]))[0]
                                s_v = Vec(fx.memref_load_vec(sregs[ii]))[0]
                                cosv.append(c_v)
                                # even column: x_e cos - x_o sin; odd: x_o cos + x_e sin (exact negation, -0 kept)
                                ssin.append(q_odd.select(s_v, s_v * fx.Float32(-1.0)))
                            xp4 = Vec.from_elements(xps, Float32)
                            c4 = Vec.from_elements(cosv, Float32)
                            s4 = Vec.from_elements(ssin, Float32)
                            y = fx.math.fma(x, c4, xp4 * s4)
                            _q8_store(y, row_local, col)

                if hc0 >= fx.Int32(_Q_ROPE_START):
                    _rope_q8()
        else:
            for mi in range_constexpr(m_chunks):
                row_local = (
                    mi * 16 + lane_div_16 * 4
                )  # relative to this WG (base folded into c_tile_addr)'''
rep('''        else:
            for mi in range_constexpr(m_chunks):
                row_local = (
                    mi * 16 + lane_div_16 * 4
                )  # relative to this WG (base folded into c_tile_addr)''', EPI)

# E7 kernel definitions + launch in _launch_gemm_impl
rep('''    else:

        @flyc.kernel(name=_kname)
        def kernel_gemm(
            arg_c: fx.Int64,
            arg_a: fx.Int64,
            arg_b: fx.Int64,
            arg_scale_a: fx.Int64,
            arg_scale_b: fx.Int64,
            i32_m: fx.Int32,
            i32_n: fx.Int32,
        ):''', '''    elif const_expr(_epi):

        # vpd q8: the established 7-argument ABI plus the cos | sin table (arg_out slot) and q_scale_inv
        # (arg_semaphore slot), which only the split-K fused path reads otherwise.
        @flyc.kernel(name=_kname)
        def kernel_gemm(
            arg_c: fx.Int64,
            arg_a: fx.Int64,
            arg_b: fx.Int64,
            arg_scale_a: fx.Int64,
            arg_scale_b: fx.Int64,
            arg_out: fx.Int64,
            arg_semaphore: fx.Int64,
            i32_m: fx.Int32,
            i32_n: fx.Int32,
        ):
            _kernel_body(
                arg_c,
                arg_a,
                arg_b,
                arg_scale_a,
                arg_scale_b,
                arg_out,
                arg_semaphore,
                i32_m,
                i32_n,
            )

    else:

        @flyc.kernel(name=_kname)
        def kernel_gemm(
            arg_c: fx.Int64,
            arg_a: fx.Int64,
            arg_b: fx.Int64,
            arg_scale_a: fx.Int64,
            arg_scale_b: fx.Int64,
            i32_m: fx.Int32,
            i32_n: fx.Int32,
        ):''')

rep('''    else:
        kernel_gemm(
            c_addr,
            a_addr,
            b_addr,
            sa_addr,
            sb_addr,
            i32_m,
            i32_n,
            value_attrs={"rocdl.waves_per_eu": wpe},
        ).launch(grid=(gx, gy, gz), block=(num_threads, 1, 1), stream=stream)
''', '''    elif const_expr(_epi):  # vpd q8
        kernel_gemm(
            c_addr,
            a_addr,
            b_addr,
            sa_addr,
            sb_addr,
            out_addr,
            semaphore_addr,
            i32_m,
            i32_n,
            value_attrs={"rocdl.waves_per_eu": wpe},
        ).launch(grid=(gx, gy, gz), block=(num_threads, 1, 1), stream=stream)
    else:
        kernel_gemm(
            c_addr,
            a_addr,
            b_addr,
            sa_addr,
            sb_addr,
            i32_m,
            i32_n,
            value_attrs={"rocdl.waves_per_eu": wpe},
        ).launch(grid=(gx, gy, gz), block=(num_threads, 1, 1), stream=stream)
''')

# E8 launcher
LAUNCH = '''

# vpd q8: launcher of the fp8 q epilogue (no split-K, prefetch 1).
@flyc.jit
def launch_gemm_epi(
    arg_c: fx.Pointer,
    arg_a: fx.Pointer,
    arg_b: fx.Pointer,
    arg_scale_a: fx.Pointer,
    arg_scale_b: fx.Pointer,
    arg_cs: fx.Pointer,
    arg_qsi: fx.Pointer,
    i32_m: fx.Int32,
    i32_n: fx.Int32,
    stream: fx.Stream,
    N: Constexpr[int],
    K: Constexpr[int],
    tile_m: Constexpr[int],
    tile_n: Constexpr[int],
    tile_k: Constexpr[int],
    a_dtype: Constexpr[str],
    out_dtype: Constexpr[str],
    b_dtype: Constexpr[str],
    batch: Constexpr[int],
    a_row_stride: Constexpr[int],
    a_batch_stride: Constexpr[int],
    sca_row_stride: Constexpr[int],
    sca_batch_stride: Constexpr[int],
    c_row_stride: Constexpr[int],
    c_batch_stride: Constexpr[int],
    waves_per_eu: Constexpr[int],
    xcd_swizzle: Constexpr[int],
    k_batch: Constexpr[int] = 1,
    a_scale_block: Constexpr[str] = "1x32",
    b_scale_block: Constexpr[str] = "1x32",
    multi_row_tile: Constexpr[bool] = False,
    a_scale_layout: Constexpr[str] = "mfma_tile",
    b_scale_layout: Constexpr[str] = "mfma_tile",
    epi: Constexpr[str] = "q8rope",
    epi_pack: Constexpr[int] = 0,
):
    """vpd q8: launch_gemm with the fp8 q epilogue (arg_c is [M, N] fp8, arg_cs [M, 64] fp32 cos | sin per row,
    arg_qsi one fp32 q_scale_inv)."""
    _launch_gemm_impl(
        arg_c,
        arg_a,
        arg_b,
        arg_scale_a,
        arg_scale_b,
        arg_cs,
        arg_qsi,
        i32_m,
        i32_n,
        stream,
        N,
        K,
        tile_m,
        tile_n,
        tile_k,
        a_dtype,
        out_dtype,
        b_dtype,
        batch,
        a_row_stride,
        a_batch_stride,
        sca_row_stride,
        sca_batch_stride,
        c_row_stride,
        c_batch_stride,
        waves_per_eu,
        xcd_swizzle,
        k_batch,
        a_scale_block,
        b_scale_block,
        multi_row_tile,
        a_scale_layout,
        b_scale_layout,
        False,
        1,
        False,
        False,
        epi,
        epi_pack,
    )
'''
rep('''

# ── split-K reduce ──''', LAUNCH + '''

# ── split-K reduce ──''')
rep('''for _jit in (
    _launch_gemm_impl,
    launch_gemm,
    launch_gemm_fused,
):''', '''for _jit in (
    _launch_gemm_impl,
    launch_gemm,
    launch_gemm_fused,
    launch_gemm_epi,  # vpd q8
):''')
open(dst, "w").write(s)
print("wrote", dst, len(s))
