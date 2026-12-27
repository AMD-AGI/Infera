"""KF overlay5 shim: mHC boundary (Forge dsv41_mhc_boundary_decode, HEAD 9c51a1a; e1e5921 / c790892 still accepted).

Same conventions as ab_overlay4/sitecustomize.py (_patch_mhc there is the source of this file). The sitecustomize loads
the commit's Forge entry module E ($KFOV_ROOT/src/dsv41_mhc_boundary_decode/mhc_decode.py; importing it installs the
checkout meta-path finder, so `hb` below is the commit's sglang.kernels.ops.layernorm.mhc_boundary_hip), then calls

    patch(hb, E, hit)

which replaces hb.hc_boundary_fused_deferred and hb.rmsnorm_with_sinkhorn:
  hc_boundary_fused_deferred  (x / pre_prev present, 1 <= M <= 256, H == 64 * E._NUM_SLICES, sinkhorn 20, hc_eps 1e-6,
        hc_mult 4) runs the commit's launch 1 (_hb._hc_boundary_partials, pm_line + row-block tiled ysq) and returns
        deferred coefficients carrying ysq / layout / pm_line; otherwise the commit's original function.
  rmsnorm_with_sinkhorn  (emit_fp8, fake_quant, on exactly that y) runs the commit's fused K2 launch (E._k2_kernel:
        reduce + sinkhorn rows + norm / MXFP8 tiles) with the same constexprs the entry passes; otherwise the original.

Delta vs overlay4: 9c51a1a's entry adds the ROW_XCD constexpr (row-class XCD grouping of the sinkhorn rows,
M in E._K2_ROW_XCD, M > 8, and (not NORM_FIRST or tile count % 8 == 0)). d472ea3's RA comb tile is kernel-internal
(selected by PM_LINE != 1, which the shim already passes), so it needs no launch change. The launch-flag logic lives in
k2_variant_kwargs() and is feature-detected (hasattr) per entry generation:
  c790892   XCD_REMAP, NORM_FIRST from _NORM_FIRST_LO/HI/SKIP
  e1e5921   + XCD_AFFINE / XCD_OFF, NORM_FIRST = E._k2_norm_first(M)
  9c51a1a   + ROW_XCD
Hit counters: mhc_boundary, mhc_norm, mhc_norm_rowxcd (K2 launches with ROW_XCD=1). Deletes nothing.
"""

RUN = ("dsv41_mhc_boundary_decode", "mhc_decode.py")
MODULE = "sglang.kernels.ops.layernorm.mhc_boundary_hip"


def k2_variant_kwargs(E, M, H, bh, nt):
    """The entry-generation-dependent K2 constexprs, computed exactly as E.entry computes them."""
    if hasattr(E, "_k2_xcd_affine"):   # e1e5921+ (XCD affine tiles, _k2_norm_first)
        xa = E._k2_xcd_affine(M) if H == E._NUM_SLICES * 64 and nt % 8 == 0 and bh in (64, 128) else 0
        nf = E._k2_norm_first(M)
        kx = dict(XCD_REMAP=nt % 8 == 0 and not xa, NORM_FIRST=nf, XCD_AFFINE=xa,
                  XCD_OFF=E._K2_XCD_OFF if xa else 0)
        if hasattr(E, "_K2_ROW_XCD"):   # 9c51a1a+: the row class must start at a multiple of 8
            kx["ROW_XCD"] = int(M > 8 and (not nf or nt % 8 == 0) and M in E._K2_ROW_XCD)
        return kx
    # c790892 entry
    return dict(XCD_REMAP=nt % 8 == 0,
                NORM_FIRST=E._NORM_FIRST_LO < M <= E._NORM_FIRST_HI and M not in E._NORM_FIRST_SKIP)


def patch(hb, E, hit):
    """hb: the commit's sglang.kernels.ops.layernorm.mhc_boundary_hip; E: the loaded Forge entry module;
    hit(key): the sitecustomize's hit counter."""
    import torch
    import triton
    orig_deferred = hb.hc_boundary_fused_deferred
    orig_norm = hb.rmsnorm_with_sinkhorn

    class _Coef(hb.HcCoefficients):
        def __init__(self, **kw):   # no base __init__: part_sq may be a 32-float line layout (pm_line)
            self.__dict__.update(kw)

        def materialize(self):
            if self.materialized:
                return
            if self._kfov_pm:
                raise RuntimeError("kfov overlay5: pm_line coefficients consumed outside the fused K2 norm")
            hb.HcCoefficients.materialize(self)

    def hc_boundary_fused_deferred(x, residual, post_in, comb_in, pre_prev, hc_fn, hc_scale, hc_base, hc_mult,
                                   sinkhorn_iters, rms_eps, hc_eps):
        m_, _, h = residual.shape
        if (x is None or pre_prev is None or not (1 <= m_ <= 256) or h // 64 != E._NUM_SLICES
                or sinkhorn_iters != 20 or hc_eps != 1e-6 or hc_mult != 4):
            return orig_deferred(x, residual, post_in, comb_in, pre_prev, hc_fn, hc_scale, hc_base, hc_mult,
                                 sinkhorn_iters, rms_eps, hc_eps)
        hit("mhc_boundary")
        dev = residual.device
        res_out = torch.empty_like(residual)
        y = torch.empty((m_, h), dtype=residual.dtype, device=dev)
        grid_m = triton.cdiv(m_, E._NORM_BM)
        ysq = torch.empty((grid_m * E._NUM_SLICES * E._NORM_BM,), dtype=torch.float32, device=dev)
        part_mix, part_sq, layout = hb._hc_boundary_partials(
            x, residual, post_in.contiguous().float(), comb_in.contiguous().float(), pre_prev.contiguous(), hc_fn,
            res_out, y, hc_mult=hc_mult, ysq=ysq, pm_line=True, ysq_tiled=True)
        pm = part_sq.dim() if part_mix.dim() == 3 and part_mix.shape[-1] == 32 and part_sq.numel() == 0 else 0
        if pm:
            part_sq = part_mix
        coef = _Coef(part_mix=part_mix, part_sq=part_sq, hc_scale=hc_scale.float().contiguous(),
                     hc_base=hc_base.float().contiguous(), k=hc_mult * h, rms_eps=rms_eps, mix=hc_fn.shape[0],
                     hc_mult=hc_mult, num_slices=E._NUM_SLICES, sinkhorn_iters=sinkhorn_iters, hc_eps=hc_eps,
                     num_rows=m_, materialized=False,
                     _pre=torch.empty(m_, hc_mult, dtype=torch.float32, device=dev),
                     _post=torch.empty(m_, hc_mult, dtype=torch.float32, device=dev),
                     _comb=torch.empty(m_, hc_mult, hc_mult, dtype=torch.float32, device=dev),
                     _kfov_ysq=ysq, _kfov_layout=layout, _kfov_pm=pm, _kfov_y=(y.data_ptr(), tuple(y.shape)))
        return res_out, y, coef

    def rmsnorm_with_sinkhorn(x, weight, eps, coefficients, *, emit_fp8=False, fake_quant=True):
        ysq = getattr(coefficients, "_kfov_ysq", None)
        if (ysq is None or not emit_fp8 or not fake_quant or coefficients.materialized or x.dim() != 2
                or (x.data_ptr(), tuple(x.shape)) != coefficients._kfov_y or not x.is_contiguous()):
            if ysq is not None and coefficients._kfov_pm and not coefficients.materialized:
                raise RuntimeError("kfov overlay5: pm_line boundary not followed by the fused K2 norm on its y")
            return orig_norm(x, weight, eps, coefficients, emit_fp8=emit_fp8, fake_quant=fake_quant)
        hit("mhc_norm")
        M, H = x.shape
        HC = coefficients.hc_mult
        dev = x.device
        xq = torch.empty((M, H), dtype=torch.float8_e4m3fn, device=dev)
        xs = torch.empty((M, H // 32), dtype=torch.uint8, device=dev)
        norm = torch.empty((M, H), dtype=x.dtype, device=dev)
        bm = E._NORM_BM
        bh = E._NORM_BH if M <= E._NORM_BM else 2 * E._NORM_BH
        grid_m = triton.cdiv(M, bm)
        sa, sb = hb._hc_slice_blocks(E._NUM_SLICES)
        coefficients.materialized = True
        nt = grid_m * (H // bh)
        kx = k2_variant_kwargs(E, M, H, bh, nt)
        if kx.get("ROW_XCD"):
            hit("mhc_norm_rowxcd")
        E._k2_kernel[(M + nt,)](
            x, weight.contiguous(), ysq, xq, norm, xs,
            coefficients.part_mix, coefficients.part_sq, coefficients.hc_scale, coefficients.hc_base,
            coefficients._pre, coefficients._post, coefficients._comb,
            M, H, 1.0 / H, eps, 1.0 / coefficients.k, coefficients.rms_eps, grid_m,
            MIX=coefficients.mix, HC=HC, NUM_SLICES=E._NUM_SLICES, SLICES_PAD=triton.next_power_of_2(E._NUM_SLICES),
            SLICES_A=sa, SLICES_B=sb, ITERS=coefficients.sinkhorn_iters, EPS=coefficients.hc_eps,
            REP=hb._hc_sinkhorn_rep(E._K2_WARPS), BM=bm, BH=bh, **kx,
            **E._k2_flags(M, coefficients._kfov_layout), OUT_CACHE=E._k2_out_cache(M), PM_LINE=coefficients._kfov_pm,
            num_warps=E._K2_WARPS,
        )
        return hb.Mxfp8Activation(xq, xs), norm

    hb._kfov_orig = (orig_deferred, orig_norm)
    hb.hc_boundary_fused_deferred = hc_boundary_fused_deferred
    hb.rmsnorm_with_sinkhorn = rmsnorm_with_sinkhorn
    return hb
