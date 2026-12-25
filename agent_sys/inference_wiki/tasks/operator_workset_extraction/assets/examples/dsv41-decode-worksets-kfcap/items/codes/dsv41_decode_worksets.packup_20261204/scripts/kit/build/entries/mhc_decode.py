"""mHC sublayer boundary at decode rows (DSv4.1-Flash, gfx950): apply the pending hc_post of the previous sublayer onto
the 4 hidden-state copies, collapse them with pre_prev, take the mixing statistics, then the coefficient reduce +
sinkhorn + the next RMSNorm with MXFP8 quantization.

entry(x, residual, post, comb, pre_prev, hc_fn, hc_scale, hc_base, norm_weight) -> (residual_out [M,4,5120] bf16,
y [M,5120] bf16, pre [M,4] f32, post [M,4] f32, comb [M,4,4] f32, x_fp8 [M,5120] e4m3, x_scale [M,160] ue8m0 bytes,
norm [M,5120] bf16); x [M,5120] bf16, residual [M,4,5120] bf16, post [M,4] f32, comb [M,4,4] f32, pre_prev [M,4] f32,
hc_fn [24,20480] f32, hc_scale [3], hc_base [24] f32, norm_weight [5120] bf16; hc_mult 4, sinkhorn 20 iters,
rms_eps 1e-20, hc_eps 1e-6, norm eps 1e-20. Today two launches: _hc_boundary_partial_kernel (residual_out, y and
[80 slices, M, 24] partials) and _rmsnorm_sinkhorn_kernel (reduce + sinkhorn hosted in the norm launch). Editable: this
file and, in this checkout, sglang/kernels/ops/layernorm/mhc_boundary_hip.py and
sglang/kernels/ops/layernorm/rmsnorm_fake_quant_amd_gfx95.py. M = 6..240 decode verify rows. A fused single launch is
welcome.
"""
import importlib
import importlib.abc
import importlib.util
import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parent


def _install_checkout_modules(names):
    """Resolve the editable kernel modules from this checkout (not the image's site-packages)."""
    hit = [m for m in names if m in sys.modules]
    if hit:
        raise RuntimeError(f"editable modules imported before the entry: {hit}")

    class _CheckoutModules(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name not in names:
                return None
            return importlib.util.spec_from_file_location(name, _ROOT.joinpath(*name.split(".")).with_suffix(".py"))

    sys.meta_path.insert(0, _CheckoutModules())
    for m in names:
        importlib.import_module(m)
        if not pathlib.Path(sys.modules[m].__file__).resolve().is_relative_to(_ROOT):
            raise RuntimeError(f"{m} resolved to {sys.modules[m].__file__}, not the checkout {_ROOT}")


_install_checkout_modules((
    "sglang.kernels.ops.layernorm.rmsnorm_fake_quant_amd_gfx95",
    "sglang.kernels.ops.layernorm.mhc_boundary_hip",
))

from sglang.kernels.ops.layernorm.mhc_boundary_hip import (  # noqa: E402
    hc_boundary_fused_deferred,
    rmsnorm_with_sinkhorn,
)


def entry(x, residual, post, comb, pre_prev, hc_fn, hc_scale, hc_base, norm_weight):
    res_out, y, coef = hc_boundary_fused_deferred(x, residual, post, comb, pre_prev, hc_fn, hc_scale, hc_base,
                                                  4, 20, 1e-20, 1e-6)
    xq, norm = rmsnorm_with_sinkhorn(y, norm_weight, 1e-20, coef, emit_fp8=True)
    return res_out, y, coef._pre, coef._post, coef._comb, xq.q, xq.scale, norm
