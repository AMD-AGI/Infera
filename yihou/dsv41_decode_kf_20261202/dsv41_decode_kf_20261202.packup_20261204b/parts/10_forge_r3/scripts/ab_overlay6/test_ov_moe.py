"""CPU unit test of _ov_moe (no GPU, no real aiter): fake image + fake checkout packages under _moe_fake_pkg/ (written
here, never deleted), the REAL Forge entry moe_decode.py from src/dsv41_moe_experts_decode copied into the fake
checkout. Checks: image-first load keeps the image as the process default, the entry's finder is removed, the
checkout's guarded fused_moe_ runs its own body (fake torch_compile_guard dispatches to the first registration, as
aiter's does), covered calls run the checkout with its kernel modules resolved lazily (through a shared moe_kernels),
uncovered calls run the image, sys.modules is restored after a call and after an exception, and routing reasons.
Run: python3 test_ov_moe.py"""
import os
import shutil
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
FAKE = os.path.join(HERE, "_moe_fake_pkg")
IMG, CK = os.path.join(FAKE, "img"), os.path.join(FAKE, "ck")

GUARD = '''
_REG = {}
_python_ops_real = False


def torch_compile_guard(gen_fake=None):
    def decorator(func):
        loadName = func.__name__
        python_body = True

        def wrapper_custom(*args, **kwargs):
            if python_body and _python_ops_real:
                return func(*args, **kwargs)
            return _REG[loadName](*args, **kwargs)

        if loadName not in _REG:
            _REG[loadName] = func
        return wrapper_custom
    return decorator
'''
AITER_INIT = '''
import enum
class ActivationType(enum.Enum):
    Silu = 0
    Gelu = 1
class QuantType(enum.Enum):
    No = 0
    per_1x32 = 1
from .utility import dtypes
'''
DTYPES = '''
import torch
fp4x2 = torch.float4_e2m1fn_x2
fp8 = torch.float8_e4m3fn
'''
MOE_COMMON = '''
from enum import Enum
class GateMode(str, Enum):
    SEPARATED = "separated"
    INTERLEAVE = "interleave"
'''
MOE_KERNELS = '''
def stage1_tag():
    from .kernels.mixed_moe_gemm_2stage import compile_tag
    return compile_tag()
def gemm2_tag():
    from .kernels.mxfp4_gemm2 import TAG
    return TAG
'''
COMMON = 'TAG = "{t}"\n'
STAGE = 'from .mixed_moe_gemm_2stage_common import TAG\n\ndef compile_tag():\n    return TAG\n'
FUSED = '''
import functools
from aiter.jit.utils.torch_guard import torch_compile_guard
TAG = "{t}"

def _deco(f):
    @functools.wraps(f)
    def w(*a, **k):
        return f(*a, **k)
    return w

@_deco
def fused_moe(hidden_states, w1, w2, topk_weight, topk_ids, expert_mask=None, activation=None, quant_type=None,
              doweight_stage1=False, w1_scale=None, w2_scale=None, a1_scale=None, a2_scale=None, block_size_M=None,
              num_local_tokens=None, moe_sorting_dispatch_policy=0, dtype=None, hidden_pad=0, intermediate_pad=0,
              bias1=None, bias2=None, swiglu_limit=None, gate_mode="separated", output=None, quant_dtype_a=None):
    if output is not None and output == "raise":
        raise ValueError("boom")
    return fused_moe_(hidden_states)

@torch_compile_guard()
def fused_moe_(hidden_states):
    import aiter.ops.flydsl.moe_kernels as mk
    return (TAG, mk.stage1_tag(), mk.gemm2_tag())
'''


def w(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def build():
    for root, t in ((IMG, "img"), (CK, "ck")):
        w(os.path.join(root, "aiter/fused_moe.py"), FUSED.replace("{t}", t))
        k = os.path.join(root, "aiter/ops/flydsl/kernels")
        w(os.path.join(k, "mixed_moe_gemm_2stage_common.py"), COMMON.replace("{t}", t))
        w(os.path.join(k, "mixed_moe_gemm_2stage.py"), STAGE)
        w(os.path.join(k, "mxfp4_gemm2.py"), COMMON.replace("{t}", t))
    w(os.path.join(IMG, "aiter/__init__.py"), AITER_INIT)
    w(os.path.join(IMG, "aiter/utility/__init__.py"), "")
    w(os.path.join(IMG, "aiter/utility/dtypes.py"), DTYPES)
    for d in ("aiter/jit", "aiter/jit/utils", "aiter/ops", "aiter/ops/flydsl", "aiter/ops/flydsl/kernels"):
        w(os.path.join(IMG, d, "__init__.py"), "")
    w(os.path.join(IMG, "aiter/jit/utils/torch_guard.py"), GUARD)
    w(os.path.join(IMG, "aiter/ops/flydsl/moe_common.py"), MOE_COMMON)
    w(os.path.join(IMG, "aiter/ops/flydsl/moe_kernels.py"), MOE_KERNELS)
    shutil.copyfile(os.path.join(HERE, "src/dsv41_moe_experts_decode/moe_decode.py"), os.path.join(CK, "moe_decode.py"))


def main():
    build()
    sys.path.insert(0, IMG)
    sys.path.insert(0, HERE)
    import _ov_moe as O
    import aiter
    from aiter import ActivationType, QuantType, dtypes

    import aiter.fused_moe as pre   # an earlier import of the image module (as sglang/aiter may do) must be fine
    E = O.load_entry(os.path.join(CK, "moe_decode.py"))
    fm = sys.modules["aiter.fused_moe"]
    assert fm is pre and fm.TAG == "img" and aiter.fused_moe is fm, "image module must stay the default"
    for n in O.EDITABLE:
        assert sys.modules[n].__file__.startswith(IMG), n
    assert not [f for f in sys.meta_path if type(f).__module__ == "_kfov_moe"], "entry finder left in meta_path"
    ckfm = O._STATE["ck"]["aiter.fused_moe"]
    assert ckfm.TAG == "ck" and E.fused_moe is ckfm.fused_moe
    # without the raw-body fix the checkout's guarded op would run the image's body:
    assert ckfm._kfov_guarded_fused_moe_(None)[0] == "img"

    hits = {}

    def hit(key):
        hits[key] = hits.get(key, 0) + 1

    calls = []

    def sglang_like_wrapper(orig):   # functools.wraps wrapper as sglang's apply_aiter_small_moe_sort_patch
        import functools

        @functools.wraps(orig)
        def fused_moe_wrapper(*a, **k):
            calls.append(1)
            return orig(*a, **k)
        return fused_moe_wrapper

    fm.fused_moe = sglang_like_wrapper(fm.fused_moe)   # sglang patched first ...
    O.patch(fm, E, hit)                                 # ... then the overlay
    O.patch(fm, E, hit)                                 # idempotent

    def args(R=192, E_loc=96, **over):
        meta = dict(device="meta")
        w1 = torch.empty((E_loc, 4608, 2560), dtype=dtypes.fp4x2, **meta)
        w2 = torch.empty((E_loc, 5120, 1152), dtype=dtypes.fp4x2, **meta)
        w1.is_shuffled = w2.is_shuffled = True
        kw = dict(quant_type=QuantType.per_1x32, activation=ActivationType.Silu,
                  w1_scale=torch.empty(1), w2_scale=torch.empty(1), a1_scale=None, a2_scale=None, bias1=None,
                  bias2=None, expert_mask=torch.ones(384, dtype=torch.int32), doweight_stage1=False, hidden_pad=0,
                  intermediate_pad=0, swiglu_limit=10.0, gate_mode="interleave", moe_sorting_dispatch_policy=2,
                  quant_dtype_a=dtypes.fp8)
        kw.update(over)
        return (torch.zeros(R, 5120, dtype=torch.bfloat16), w1, w2, torch.zeros(R, 6, dtype=torch.float32),
                torch.zeros(R, 6, dtype=torch.int32)), kw

    from aiter.fused_moe import fused_moe as model_fn   # what AiterRunnerCore.run does at each call
    a, kw = args()
    assert model_fn(*a, **kw) == ("ck", "ck", "ck"), "covered call must run the checkout incl. lazy kernel modules"
    assert sys.modules["aiter.fused_moe"] is fm and aiter.fused_moe is fm, "swap not restored"
    for R in (24, 48, 960):
        a, kw = args(R)
        assert model_fn(*a, **kw)[0] == "ck"
    a, kw = args(200)
    assert model_fn(*a, **kw) == ("img", "img", "img"), "uncovered rows must run the image incl. kernel modules"
    a, kw = args(1152)
    assert model_fn(*a, **kw)[0] == "img"
    a, kw = args(192, E_loc=32)   # draft-like expert count at a covered row count
    assert model_fn(*a, **kw)[0] == "img"
    a, kw = args(192, swiglu_limit=7.0)
    assert model_fn(*a, **kw)[0] == "img"
    a, kw = args(192, hidden_pad=128)
    assert model_fn(*a, **kw)[0] == "img"
    a, kw = args(192, a1_scale=torch.empty(1))
    assert model_fn(*a, **kw)[0] == "img"
    a, kw = args(192)
    a[1].is_shuffled = False
    assert model_fn(*a, **kw)[0] == "img"
    a, kw = args(192, output=torch.empty(192, 5120, dtype=torch.bfloat16))
    assert model_fn(*a, **kw)[0] == "ck"
    a, kw = args(192)
    kw["output"] = "raise"   # classify -> 'output' reason? no: strings have no shape -> make it reach the commit
    try:
        with O._Swap():
            E.fused_moe(*a, **kw)
    except ValueError:
        pass
    assert sys.modules["aiter.fused_moe"] is fm and aiter.fused_moe is fm, "swap not restored after exception"
    a, kw = args(192, foo=1)
    try:   # unknown keyword -> the original, which (like aiter's) rejects it
        model_fn(*a, **kw)
        raise AssertionError("unknown keyword reached no original")
    except TypeError:
        pass
    expect = {"moe_R192": 2, "moe_R24": 1, "moe_R48": 1, "moe_R960": 1, "moe_orig_rows": 2, "moe_orig_w_shape": 1,
              "moe_orig_swiglu_limit": 1, "moe_orig_kw_hidden_pad": 1, "moe_orig_kw_a1_scale": 1,
              "moe_orig_w_unshuffled": 1, "moe_orig_kw_foo": 1}
    assert hits == expect, hits
    assert len(calls) == 8, len(calls)   # overlay patched after sglang: only the 8 fallback calls reach its wrapper
    assert O.COVERED_ROWS == frozenset(24 * b for b in O.MEASURED_B) and max(O.COVERED_ROWS) == 960
    print("PASS", hits, "new_shared_modules:", O.INFO["new_shared_modules"])


if __name__ == "__main__":
    main()
