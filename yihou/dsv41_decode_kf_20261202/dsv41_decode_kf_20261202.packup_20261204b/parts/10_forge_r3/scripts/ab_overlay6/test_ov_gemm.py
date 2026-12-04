"""CPU unit test of _ov_gemm against the reconstructed 950c607 entry (ab_overlay5/src/dsv41_mxfp8_gemm_decode: the
ab_overlay/src edbc087 tree + patches 0002..0015, blob hashes checked). The entry's aiter imports are stubbed with
recorders, so this checks routing / dispatch only (no kernels run). Usage: python3 test_ov_gemm.py"""
import importlib.util
import os
import sys
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _ov_gemm as G  # noqa: E402

CALLS = []


def _stub(name, **attrs):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    return mod


def _rec(tag):
    def f(xq, w, xs, ws, *a, **kw):
        CALLS.append(tag)
        return torch.zeros(xq.shape[0], w.shape[0], dtype=torch.bfloat16)
    return f


def load_entry():
    path = os.path.join(HERE, "src", G.RUN[0], G.RUN[1])
    src = open(path).read()
    # drop the checkout finder install (no aiter on this host); the stubs below stand in for the two modules
    cut = src.index("_install_checkout_modules((")
    end = src.index("))", cut) + 2
    src = src[:cut] + src[end:]
    for p in ("aiter", "aiter.ops", "aiter.ops.triton", "aiter.ops.triton._triton_kernels",
              "aiter.ops.triton._triton_kernels.gemm", "aiter.ops.triton._triton_kernels.gemm.basic",
              "aiter.ops.triton.gemm", "aiter.ops.triton.gemm.basic"):
        _stub(p)
    _stub("aiter.ops.triton._triton_kernels.gemm.basic.gemm_afp8wfp8",
          _get_config=lambda M, N, K, config_name=None: ({"json": (M, N, K, config_name)}, None))
    _stub("aiter.ops.triton.gemm.basic.gemm_afp8wfp8", gemm_afp8wfp8=_rec("json_or_row"),
          gemm_afp8wfp8_ragged_ring=_rec("ragged"), gemm_afp8wfp8_ring=_rec("ring"))
    E = types.ModuleType("_kfov_gemm_test")
    E.__file__ = path
    exec(compile(src, path, "exec"), E.__dict__)
    return E


def main():
    E = load_entry()
    import inspect
    assert list(inspect.signature(E.entry).parameters) == ["xq", "xs", "w", "ws"], "entry signature changed"
    hits = {}
    orig_calls = []
    m = types.SimpleNamespace(
        aiter_mxfp8_blockscaled_linear=lambda *a, **k: orig_calls.append(a) or "orig",
        mxfp8_operand=lambda x2d, s: (x2d, s if s is not None else torch.zeros(x2d.shape[0], x2d.shape[1] // 32,
                                                                                  dtype=torch.uint8)))
    G.patch(m, E, lambda k: hits.__setitem__(k, hits.get(k, 0) + 1))
    f = m.aiter_mxfp8_blockscaled_linear
    fails = []
    for (N, K), name in G.SHAPES.items():
        w = torch.zeros(N, K, dtype=torch.float8_e4m3fn)
        ws = torch.zeros((N + 31) // 32, K // 32, dtype=torch.uint8)
        for B in range(1, 41):
            M = 6 * B
            x = torch.zeros(M, K, dtype=torch.float8_e4m3fn)
            xs = torch.zeros(M, K // 32, dtype=torch.uint8)
            CALLS.clear()
            out = f(x, w, ws, xs)
            path = G.classify(E, M, N, K)
            want = {"ragged": "ragged", "ring": "ring"}.get(path, "json_or_row")
            if CALLS != [want] or tuple(out.shape) != (M, N):
                fails.append((name, M, path, CALLS))
            if B in G.MEASURED_B and path == "json" and name in ("wqkv_a", "wq_b", "down"):
                fails.append(("measured row on json path", name, M))
    # fallbacks to the original
    w = torch.zeros(1792, 5120, dtype=torch.float8_e4m3fn)
    ws = torch.zeros(56, 160, dtype=torch.uint8)
    for kw, M in ((dict(bias=torch.zeros(1792)), 6), (dict(weight_preshuffled=True), 6), ({}, 257), ({}, 0)):
        n0 = len(orig_calls)
        r = f(torch.zeros(M, 5120, dtype=torch.float8_e4m3fn), w, ws, torch.zeros(M, 160, dtype=torch.uint8), **kw)
        if r != "orig" or len(orig_calls) != n0 + 1:
            fails.append(("fallback", kw.keys(), M))
    # 3-D input keeps its leading dims
    out = f(torch.zeros(2, 3, 5120, dtype=torch.float8_e4m3fn), w, ws, torch.zeros(6, 160, dtype=torch.uint8))
    if tuple(out.shape) != (2, 3, 1792):
        fails.append(("3d", tuple(out.shape)))
    print("hits", hits.get("gemm"))
    print("FAIL" if fails else "PASS", fails[:10])
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
