"""CPU unit test of _ov_topk: routing (covered vs fallback reasons), the exact argument order handed to main's
module (mirrors the image's compile_ops develop wrapper: stream first, then topk_gating with aiter_tensor_t
conversions), load-time ABI / file checks, and the KFOV_TOPK_CHECK comparison. aiter, its core and the .so are
stubbed; no kernel runs. Usage: python3 test_ov_topk.py"""
import os
import sys
import tempfile
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _ov_topk as T  # noqa: E402

LOG = []


def _stub(name, **attrs):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    return mod


class Conv:
    def __init__(self, t):
        self.t = t


def orig_topk_gating(topk_weights, topk_indices, gating_output, correction_bias=None, need_renorm=True,
                     routed_scaling_factor=1.0, score_func="sqrtsoftplus", num_shared_experts=0, num_valid_rows=None):
    LOG.append(("orig", gating_output.shape[1]))
    topk_indices.copy_(torch.arange(topk_indices.shape[1], dtype=torch.int32).expand_as(topk_indices))
    topk_weights.fill_(0.25)


class FakeMain:
    def __init__(self):
        self.stream = None

    def _set_current_hip_stream(self, s):
        LOG.append(("stream", s))

    def topk_gating(self, w, i, g, b, renorm, rsf, sf, ns, nvr):
        LOG.append(("main", tuple(type(x).__name__ for x in (w, i, g, b)), renorm, rsf, sf, ns, nvr))
        assert all(isinstance(x, Conv) for x in (w, i, g, b))
        i.t.copy_(torch.arange(i.t.shape[1] - 1, -1, -1, dtype=torch.int32).expand_as(i.t))   # same set, other order
        w.t.fill_(0.25)


aiter = _stub("aiter", topk_gating=orig_topk_gating)
_stub("aiter.ops")
topk_mod = _stub("aiter.ops.topk", _FLYDSL_USE_HERD=False)
_stub("aiter.utility")
_stub("aiter.utility.dtypes", torch_to_aiter_pybind=Conv)
torch.cuda.current_device = lambda: 0
if not hasattr(torch._C, "_cuda_getCurrentRawStream"):
    torch._C._cuda_getCurrentRawStream = lambda d: 4242
torch.cuda.is_current_stream_capturing = lambda: False
T._ARCH_OK[-1] = True   # CPU tensors: get_device() == -1


def args(E=384, R=12, gdt=torch.bfloat16, bdt=torch.bfloat16, k=6, bias=True):
    g = torch.randn(R, E).to(gdt)
    b = torch.randn(E).to(bdt) if bias else None
    return (torch.empty(R, k, dtype=torch.float32), torch.empty(R, k, dtype=torch.int32), g, b)


def main():
    hits = {}
    E = T._Main("/nonexistent")
    E._mod = FakeMain()
    T.patch(aiter, E, lambda key: hits.__setitem__(key, hits.get(key, 0) + 1))
    assert aiter._kfov_orig_topk is orig_topk_gating and aiter.topk_gating._kfov_main
    assert topk_mod.__dict__.get("topk_gating") is None   # only the package attribute is replaced

    # covered: sglang's exact call form (topk.py:1680)
    w, i, g, b = args()
    aiter.topk_gating(w, i, g, b, True, 1.5, score_func="sqrtsoftplus")
    assert LOG[0][0] == "stream" and LOG[1] == ("main", ("Conv",) * 4, True, 1.5, "sqrtsoftplus", 0, None), LOG
    assert hits == {"topk": 1}, hits
    for R in (1, 6, 240, 960, 4096):   # no row bound: main picks vwave at every T on gfx950
        aiter.topk_gating(*args(R=R), True, 1.5, score_func="sqrtsoftplus")
    assert hits["topk"] == 6

    # fallbacks
    cases = [
        ("e128", dict(a=args(E=128)), {}),
        ("bias", dict(a=args(bdt=torch.float32)), {}),
        ("bias", dict(a=args(bias=False)), {}),
        ("gating", dict(a=args(gdt=torch.float32)), {}),
        ("topk", dict(a=args(k=10)), {}),
        ("score", dict(a=args()), {"score_func": "sigmoid"}),
        ("shared", dict(a=args()), {"num_shared_experts": 1}),
        ("no_renorm", dict(a=args(), renorm=False), {}),
        ("scale", dict(a=args(), scale=None), {}),
    ]
    for why, d, kw in cases:
        LOG.clear()
        aiter.topk_gating(*d["a"], d.get("renorm", True), d.get("scale", 1.5), **{"score_func": "sqrtsoftplus", **kw})
        assert LOG and LOG[0][0] == "orig", (why, LOG)
        assert hits.get(f"topk_orig_{why}"), (why, hits)
    topk_mod._FLYDSL_USE_HERD = True
    aiter.topk_gating(*args(), True, 1.5, score_func="sqrtsoftplus")
    assert hits.get("topk_orig_herd") == 1
    topk_mod._FLYDSL_USE_HERD = False
    T._ARCH_OK[-1] = False
    aiter.topk_gating(*args(), True, 1.5, score_func="sqrtsoftplus")
    assert hits.get("topk_orig_arch") == 1
    T._ARCH_OK[-1] = True
    nonc = torch.randn(12, 768).to(torch.bfloat16)[:, ::2]
    assert T.classify(nonc, torch.zeros(384, dtype=torch.bfloat16), torch.empty(12, 6), True, 1.5, "sqrtsoftplus",
                      0, False, True) == "gating_layout"

    # KFOV_TOPK_CHECK: same id set in another order -> exact fail, set ok, no mismatch hit
    T.CHECK = True
    w, i, g, b = args()
    aiter.topk_gating(w, i, g, b, True, 1.5, score_func="sqrtsoftplus")
    assert T.INFO["check_n"] == 1 and T.INFO["check_ids_exact_fail"] == 1 and T.INFO["check_ids_set_fail"] == 0
    assert "topk_check_mismatch" not in hits and T.INFO["check_max_abs_w"] == 0.0
    T.CHECK = False

    # load_entry: missing file fails loudly
    try:
        T.load_entry("/nonexistent/x.so")
        raise AssertionError("missing .so accepted")
    except FileNotFoundError:
        pass

    # _load_so: ABI key mismatch / wrong arch fail loudly before dlopen
    with tempfile.NamedTemporaryFile(suffix=".so") as f:
        core = types.SimpleNamespace(
            _so_offload_archs=lambda p: {"gfx950"},
            get_module=lambda n: types.SimpleNamespace(__file__="/core.so"),
            _so_pybind11_abi_key=lambda p: "__pybind11_internals_v11_A__" if p == f.name else "__pybind11_internals_v11_B__")
        _stub("aiter.jit")
        sys.modules["aiter.jit.core"] = core
        sys.modules["aiter.jit"].core = core
        aiter.jit = sys.modules["aiter.jit"]
        for bad, exp in ((None, "ABI key"), ({"gfx942"}, "not gfx950")):
            if bad is not None:
                core._so_offload_archs = lambda p, bad=bad: bad
            try:
                T._load_so(f.name)
                raise AssertionError("bad module accepted")
            except RuntimeError as e:
                assert exp in str(e), e
    print("test_ov_topk OK", hits)


if __name__ == "__main__":
    main()
