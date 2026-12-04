# Forge experience ledger

## Recent iterations
- iter 1: KEPT — new best mean case speedup=1.002733x
    files: sglang/kernels/ops/layernorm/mhc_boundary_hip.py | changed
    + def _gl_persist_ld_layout(a_l, load_layout):
    + """One digit of LOAD_LAYOUT. 0: a_l itself. 2: cs_l (below). 1 (a_l of a [64, 64] NW 4 x WN 1 bf16 t
    + if load_layout == 0:
    + return a_l
    + if load_layout == 2:
    + return gl.DistributedLinearLayout(reg_bases=[[0, 1], [0, 2], [0, 4], [8, 0]],
    + lane_bases=[[0, 8], [0, 16], [0, 32], [1, 0], [2, 0], [4, 0]],
- iter 2: KEPT — new best mean case speedup=1.006391x
    files: mhc_decode.py | changed
    + _K2_NH_SKIP = (132, 168)
    - pre = tl.sigmoid(a_pre * rsqrt * s0 + b_pre) + EPS
    - post = 2.0 * tl.sigmoid(a_post * rsqrt * s1 + b_post)
    + pre = tl.sigmoid(a_pre * rsqrt * s0 + b_pre) + EPS
    + post = 2.0 * tl.sigmoid(a_post * rsqrt * s1 + b_post)
    - comb = tl.sum(tl.where(rr == 0, comb, 0.0), axis=0)
    + if RA:
- iter 3: KEPT — new best mean case speedup=1.016937x
    files: sglang/kernels/ops/layernorm/mhc_boundary_hip.py | changed
    + TSW: gl.constexpr = (1, 1),
    + ASW: gl.constexpr = (1, 1),
    - xs_l: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    + ts_l: gl.constexpr = gl.SwizzledSharedLayout(TSW[0], 1, TSW[1], [2, 1, 0])
    + xs_l: gl.constexpr = gl.SwizzledSharedLayout(ASW[0], 1, ASW[1], [2, 1, 0])
    - t_s = gl.allocate_shared_memory(gl.float32, [HC, BLOCK_M, BLOCK_K], xs_l, xt * pp)
    + t_s = gl.allocate_shared_memory(gl.float32, [HC, BLOCK_M, BLOCK_K], ts_l, xt * pp)
- iter 4: KEPT — new best mean case speedup=1.022487x
    files: sglang/kernels/ops/layernorm/mhc_boundary_hip.py | changed
    + APATH: gl.constexpr = 0,
    + CDIR: gl.constexpr = CML and (APATH // 2) % 2 == 1
    + if CDIR:
    + lcm = gl.arange(0, BLOCK_M, gl.SliceLayout(1, cm_l))
    + if ROWS:
    + rla = gl.minimum(lcm, gl.minimum(RB - 1, M - 1 - row0))
    + rla = gl.minimum(lcm, M - 1 - row0)
- iter 5: REVERT (correct but not faster): mean case speedup=1.023003x vs best=1.022487x
    files: mhc_decode.py | changed
    - _NORM_FIRST_ADD = ()
    + _NORM_FIRST_ADD = (240,)
    - _K2_ROW_XCD = (108, 120, 144, 156, 180, 192, 240)
    + _K2_ROW_XCD = (108, 120, 144, 156, 168, 180, 192, 240)
- iter 6: KEPT — new best mean case speedup=1.026575x
    files: sglang/kernels/ops/layernorm/mhc_boundary_hip.py | changed
- iter 7: KEPT — new best mean case speedup=1.027693x
    files: sglang/kernels/ops/layernorm/mhc_boundary_hip.py | changed
    - RO_PCACHE: gl.constexpr = "", Y_PCACHE: gl.constexpr = "", PM_LINE: gl.constexpr = 0):
    + RO_PCACHE: gl.constexpr = "", Y_PCACHE: gl.constexpr = "", PM_LINE: gl.constexpr = 0,
    + TSW: gl.constexpr = (1, 1), ASW: gl.constexpr = (1, 1)):
    - xs_l: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    + ts_l: gl.constexpr = gl.SwizzledSharedLayout(TSW[0], 1, TSW[1], [2, 1, 0])
    + xs_l: gl.constexpr = gl.SwizzledSharedLayout(ASW[0], 1, ASW[1], [2, 1, 0])
    - t_s = gl.allocate_shared_memory(gl.float32, [HC, BLOCK_M, BLOCK_K], xs_l, xt * pp)
- iter 8: KEPT — new best mean case speedup=1.066601x
    files: mhc_decode.py | changed
    + _K2_NORM_RSQ = (60, 72, 84, 96, 108, 120, 132, 156, 168, 180, 192)
    - z = (inv_k < 0.0).to(tl.int32)
    + z = (m < 0).to(tl.int32)
    - YSQ_M1, YSQ_SCALAR: tl.constexpr, OUT_CACHE: tl.constexpr = "", PM_LINE: tl.constexpr = 0,
    + YSQ_SCALAR: tl.constexpr, OUT_CACHE: tl.constexpr = "", PM_LINE: tl.constexpr = 0,
    - NH: tl.constexpr = 0,
    + NH: tl.constexpr = 0, NORM_RSQ: tl.constexpr = 0,
- iter 9: REVERT (correct but not faster): mean case speedup=1.066880x vs best=1.066601x
    files: mhc_decode.py | changed
    - _NORM_FIRST_SKIP = ()
    + _NORM_FIRST_SKIP = (192,)
    - _YSQ_TILED_VECTOR = ()
    + _YSQ_TILED_VECTOR = (192,)
- iter 10: KEPT — new best mean case speedup=1.092053x
    files: sglang/kernels/ops/layernorm/mhc_boundary_hip.py | changed
    + def _gl_sched_fence_z():
    + return gl.inline_asm_elementwise("s_mov_b32 $0, 0", "=s", [], dtype=gl.int32, is_pure=False, pack=1)
    - part_mix_ptr += (r0_64 * gl.num_programs(0) + pid_t) * MIX_PAD
    + part_mix_ptr += (r0_64 * (H // BLOCK_K) + pid_t) * MIX_PAD
    - lstride = gl.num_programs(0) * MIX_PAD
    + lstride = (H // BLOCK_K) * MIX_PAD
    - ysq_ptr += row0 * gl.num_programs(0) + pid_t * 16
- iter 11: KEPT — new best mean case speedup=1.094558x
    files: sglang/kernels/ops/layernorm/mhc_boundary_hip.py | changed
    + def _gl_persist_trim_offs(w_stride_n, H, HC: gl.constexpr, MIX: gl.constexpr, MIX_PAD: gl.constexpr,
    + BLOCK_K: gl.constexpr, NWT: gl.constexpr):
    + [HC, 16 | 8, BLOCK_K] in a [1, 1, 4] / [1, 4, 16] / [NWT, 1, 1] layout, wave k copying copy k (4 row
    + dwordx4), the same chunk swizzle as the full copy (LDS row r = k * MIX_PAD + n, chunk c ^ (r % 16) =
    + gl.static_assert(NWT == HC and MIX_PAD == 32 and MIX == 24 and BLOCK_K == 64)
    + c3_l: gl.constexpr = gl.BlockedLayout([1, 1, 4], [1, 4, 16], [NWT, 1, 1], [2, 1, 0])
    + tk = gl.arange(0, HC, gl.SliceLayout(1, gl.SliceLayout(2, c3_l)))
- iter 12: KEPT — new best mean case speedup=1.095778x
    files: mhc_decode.py | changed
    + _K2_SEG = ((132, 5),)
    + def _k2_seg(M):
    + if M == m:
    + return v
    + return 0
    + def _k2_norm_tile(
    + YSQ_TILED: tl.constexpr, XCD_AFFINE: tl.constexpr, XCD_OFF: tl.constexpr, NORM_RSQ: tl.constexpr,
- iter 13: KEPT — new best mean case speedup=1.102702x
    files: mhc_decode.py | changed; sglang/kernels/ops/layernorm/mhc_boundary_hip.py | changed
    + _FUSED_M = ()
    + _HC_BOUNDARY_GL_WPE = ((6, 0), (12, 1))
    + _HC_BOUNDARY_GL_KSPLIT_WPE = ((84, 1),)
    + _HC_BOUNDARY_GL_PERSIST_WPE = ((120, 1),)
    + def _gl_wpe(table, m: int) -> dict:
    + """waves_per_eu launch option from a ((max_m, wpe), ...) table, first match wins; 0 or past the tabl
    + if m <= max_m:
- iter 14: REVERT (correct but not faster): mean case speedup=1.102863x vs best=1.102702x
    files: mhc_decode.py | changed
    + _K2_LD = (192,)
    + LD: tl.constexpr = 0,
    - if RA:
    + TL3: tl.constexpr = RA or LD
    + if LD:
    + tl.static_assert(PM_LINE == 1)
    + c32 = tl.arange(0, 32)
- iter 15: KEPT — new best mean case speedup=1.104564x
    files: mhc_decode.py | changed; sglang/kernels/ops/layernorm/mhc_boundary_hip.py | changed
    + def _gl_st(base, offs, v, mask, CACHE: gl.constexpr):
    + if CACHE == "":
    + gl.store(base + offs, v, mask=mask)
    + elif CACHE == "b":
    + gl.amd.cdna4.buffer_store(v, base, offs.to(gl.int32), mask=gl.broadcast(mask, offs)[0])
    + elif CACHE == "b.wt":
    + gl.amd.cdna4.buffer_store(v, base, offs.to(gl.int32), mask=gl.broadcast(mask, offs)[0], cache=".wt")
- iter 16: KEPT — new best mean case speedup=1.111336x
    files: mhc_decode.py | changed
    + _K2_SCHED = ((18, "max-ilp"), (24, "max-ilp"), (30, "max-ilp"), (36, "max-ilp"), (42, "max-ilp"), (4
    + def _k2_launch_opts(M):
    + if M == m:
    + return dict(llvm_fn_attrs=[["amdgpu-sched-strategy", v]])
    + return {}
    - SEG=seg, num_warps=_K2_WARPS,
    + SEG=seg, num_warps=_K2_WARPS, **_k2_launch_opts(M),
- iter 17: KEPT — new best mean case speedup=1.113076x
    files: sglang/kernels/ops/layernorm/mhc_boundary_hip.py | changed
    + def _gl_pin_bf16_after(t, dep):
    + """_gl_pin_bf16 that also reads dep (an fp32 tile of t's shape and layout): the arithmetic producing
    + return gl.inline_asm_elementwise("", "=v,0,v,v", [t, dep], dtype=gl.bfloat16, is_pure=False, pack=2)
    + def _gl_persist_half_layout(block_m):
    + """a_l of the [64, 64] NW 4 x WN 1 bf16 tile (k_width 8) without its register basis [0, 32]: one col
    + return gl.DistributedLinearLayout(reg_bases=[[0, 1], [0, 2], [0, 4]],
    + lane_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 8], [0, 16]],
