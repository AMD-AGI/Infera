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
    "aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4",
    "aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup",
    "sglang.kernels.ops.attention.dsv4.fp4_indexer_hip",
    "sglang.kernels.ops.attention.dsv4.candidate_blocks_hip",
))

from sglang.kernels.ops.attention.dsv4 import candidate_blocks_hip as _cb
from sglang.kernels.ops.attention.dsv4 import fp4_indexer_hip as _fp4
_FN = {"aiter_fp4_paged_mqa_logits": _fp4.aiter_fp4_paged_mqa_logits}
for _n in ("topk_transform_paged_hip", "select_candidate_blocks_hip", "topk_within_candidate_blocks_hip",
           "topk_within_candidate_blocks_page8"):
    _FN[_n] = getattr(_cb, _n)
def entry(chain):
    return []
