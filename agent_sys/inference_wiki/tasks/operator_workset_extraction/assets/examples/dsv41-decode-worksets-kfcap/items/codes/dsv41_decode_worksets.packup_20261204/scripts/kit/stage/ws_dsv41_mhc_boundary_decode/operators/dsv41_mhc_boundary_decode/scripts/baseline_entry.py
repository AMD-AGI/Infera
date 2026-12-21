"""PROTECTED baseline: SGLang 5d521f0d2a mHC full boundary + next norm at decode rows (deepseek_v4_fused_mhc.hc_boundary
-> hc_boundary_fused_deferred, then deepseek_v4_gfx95_dense -> rmsnorm_with_sinkhorn), installed image packages."""
from sglang.kernels.ops.layernorm.mhc_boundary_hip import hc_boundary_fused_deferred, rmsnorm_with_sinkhorn


def entry(x, residual, post, comb, pre_prev, hc_fn, hc_scale, hc_base, norm_weight):
    res_out, y, coef = hc_boundary_fused_deferred(x, residual, post, comb, pre_prev, hc_fn, hc_scale, hc_base,
                                                  4, 20, 1e-20, 1e-6)
    xq, norm = rmsnorm_with_sinkhorn(y, norm_weight, 1e-20, coef, emit_fp8=True)
    return res_out, y, coef._pre, coef._post, coef._comb, xq.q, xq.scale, norm
