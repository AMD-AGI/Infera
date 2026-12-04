"""Routed MoE experts (DSv4.1-Flash decode, EP4: 96 local of 384 experts, top-6, gfx950), A8W4: MXFP8 activations x
MXFP4 weights, gate/up interleaved, swiglu limit 10.

entry(hidden, w1, w2, topk_weight, topk_ids, expert_mask, w1_scale, w2_scale) -> bf16 [R, 5120]; hidden bf16 [R, 5120]
(R = 24 x bucket global rows), w1 fp4x2 [96, 4608, 2560] + w1_scale e8m0 [96*4608, 160] (a16w4 shuffle, gate_up),
w2 fp4x2 [96, 5120, 1152] + w2_scale e8m0 [96*5120, 72], topk_ids i32 [R, 6] global ids, topk_weight f32 [R, 6],
expert_mask i32 [384] (1 = local). Output = sum over the row's LOCAL experts of weight x expert(row); other rows 0.
Today: aiter fused_moe -> opus_moe_sorting (x2), fused_mx_quant_moe_sort, FlyDSL mfma_moe1_silu_mul_afp8_wfp4
(aiter/ops/flydsl/kernels/mixed_moe_gemm_2stage_common.py, mixed_moe_gemm_2stage.py), mxfp4_moe_sort, FlyDSL
gemm2_a4w4_port (aiter/ops/flydsl/kernels/mxfp4_gemm2.py); host dispatch aiter/fused_moe.py. Editable: this file and
those aiter files in this checkout. Decode rows are weight-bandwidth bound: bytes = experts touched x 18.8 MB.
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
    "aiter.ops.flydsl.kernels.mixed_moe_gemm_2stage_common",
    "aiter.ops.flydsl.kernels.mixed_moe_gemm_2stage",
    "aiter.ops.flydsl.kernels.mxfp4_gemm2",
    "aiter.fused_moe",
))

import aiter  # noqa: E402
from aiter import dtypes  # noqa: E402
from aiter.fused_moe import fused_moe  # noqa: E402


def entry(hidden, w1, w2, topk_weight, topk_ids, expert_mask, w1_scale, w2_scale):
    return fused_moe(hidden, w1, w2, topk_weight, topk_ids, expert_mask=expert_mask,
                     activation=aiter.ActivationType.Silu, quant_type=aiter.QuantType.per_1x32,
                     doweight_stage1=False, w1_scale=w1_scale, w2_scale=w2_scale, moe_sorting_dispatch_policy=2,
                     swiglu_limit=10.0, gate_mode="interleave", quant_dtype_a=dtypes.fp8)
