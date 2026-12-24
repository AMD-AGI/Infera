"""Dense MXFP8 (1x32 activation / 32x32 weight ue8m0 block scales) GEMM for the DSv4.1-Flash decode step on gfx950.

entry(xq, xs, w, ws) -> bf16 [M, N]: xq fp8 e4m3 [M, K], xs ue8m0 bytes [M, K/32], w fp8 e4m3 [N, K] (row-major,
not preshuffled), ws ue8m0 bytes [ceil(N/32), K/32]. Shapes (N x K): 1792x5120, 32768x1280, 5120x8192, 4608x5120,
5120x2304; M = 6..240 (decode verify rows). The kernel is aiter's Triton gemm_afp8wfp8 (_gemm_afp8wfp8_kernel) in
this checkout: aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py (host) and
aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py (kernel). Editable: this file and those two files.
Contract: same inputs, bf16 output of the dequantized product; dispatch by shape belongs here.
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
    "aiter.ops.triton._triton_kernels.gemm.basic.gemm_afp8wfp8",
    "aiter.ops.triton.gemm.basic.gemm_afp8wfp8",
))

import torch  # noqa: E402
from aiter.ops.triton.gemm.basic.gemm_afp8wfp8 import gemm_afp8wfp8  # noqa: E402


def entry(xq, xs, w, ws):
    return gemm_afp8wfp8(xq, w, xs, ws, dtype=torch.bfloat16, y=None, config=None,
                         x_scale_group_size=32, w_scale_group_size=(32, 32), split_k=None)
