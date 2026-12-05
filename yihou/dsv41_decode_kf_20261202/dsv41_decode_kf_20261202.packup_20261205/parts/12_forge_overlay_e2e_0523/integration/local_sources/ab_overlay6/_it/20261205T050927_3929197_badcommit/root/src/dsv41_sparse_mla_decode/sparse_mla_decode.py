"""fake entry for the overlay5 integration test"""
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
    "aiter.ops.triton._gluon_kernels.gfx950.attention.sparse_mla",
    "aiter.ops.triton.attention.pa_decode_sparse",
    "sglang.kernels.ops.attention.sparse_decode_reduce_hip",
))

from aiter.ops.triton.attention.pa_decode_sparse import pa_decode_sparse
from sglang.kernels.ops.attention.sparse_decode_reduce_hip import gfx_sparse_split_reduce
_SPLIT_PLAN = {48: (2, 'aiter', 64, False, False, 0)}
_ROW_CROSS = {}
_UNIFORM_ROWS = ()
