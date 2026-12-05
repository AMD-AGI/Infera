"""ab_overlay6 round-3 variant (test_ov_mhc_r3.py, 12-05): entry = the 3391e7d rebuild (root/src or $MHC_ENTRY), three
recorded kernels (_k2_kernel / _kw / _kw2), mode 0 partials adjacent in one allocation (kw path reachable).
CPU-only equivalence test of _ov_mhc against the Forge mHC entry (no GPU, no triton, no sglang).

The entry's host code (module constants, _k2_* helpers, entry()) is extracted by AST from a reconstructed mhc_decode.py
(_recon_mhc/: the kit base entry + the round-2 patch series, mhc_decode.py hunks only; final blob == 5088464 of
9c51a1a) and run with a fake triton, a fake mhc_boundary_hip and a recording _k2_kernel. For every M in 1..256, every
launch-1 partials layout (pm_line 0/1/2) and ysq layout (0/1), the shim's K2 launch (grid, positional args by
shape/dtype/value, every kwarg) must equal the entry's. Run: python3 test_ov_mhc.py
"""
import ast
import os
import sys
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ---------------------------------------------------------------- fakes
triton = types.ModuleType("triton")
triton.cdiv = lambda a, b: (a + b - 1) // b
triton.next_power_of_2 = lambda n: 1 << (int(n) - 1).bit_length()
sys.modules.setdefault("triton", triton)

import _ov_mhc  # noqa: E402

H, HC, MIX, NS = 5120, 4, 24, 80


CALLS = []


class Recorder:
    def __init__(self, name):
        self.name = name

    def __getitem__(self, grid):
        def launch(*a, **k):
            CALLS.append((self.name, grid, a, {n: norm_arg(v) for n, v in k.items()}))
        return launch


def make_hb(mode, layout):
    hb = types.SimpleNamespace()

    class HcCoefficients:
        def materialize(self):
            raise AssertionError("materialize must not run on the fused path")

    hb.HcCoefficients = HcCoefficients
    hb.Mxfp8Activation = lambda q, s: (q, s)
    hb._hc_slice_blocks = lambda n: (64, n - 64)
    hb._hc_sinkhorn_rep = lambda w: 4 * w

    def partials(x, residual, post, comb, pre_prev, hc_fn, res_out, y, *, hc_mult, ysq, pm_line, ysq_tiled):
        assert pm_line is True and ysq_tiled is True
        M = residual.shape[0]
        if mode == 0:   # one allocation: [NS, M, MIX] partials then [NS, M] sums (the entry's psq_ok / kw condition)
            b = torch.empty(NS * M * MIX + NS * M)
            return b[:NS * M * MIX].view(NS, M, MIX), b[NS * M * MIX:].view(NS, M), layout
        if mode == 1:
            return torch.empty(M, NS, 32), torch.empty(0), layout
        return torch.empty(NS, M, 32), torch.empty(0, 0), layout

    hb._hc_boundary_partials = partials
    hb.hc_boundary_fused_deferred = lambda *a: ("orig_deferred",)
    hb.rmsnorm_with_sinkhorn = lambda *a, **k: ("orig_norm",)
    return hb


def load_entry(path, hb):
    tree = ast.parse(open(path).read())
    keep_fn = {"_k2_norm_first", "_k2_xcd_affine", "_k2_out_cache", "_k2_flags", "entry", "_k2_strip_il",
               "_k2_launch_opts", "_k2_seg"}
    body = []
    for n in tree.body:
        if isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) and t.id.startswith("_") for t in n.targets):
            if not any(isinstance(c, (ast.Call, ast.Attribute)) for c in ast.walk(n.value)):
                body.append(n)
        elif isinstance(n, ast.FunctionDef) and n.name in keep_fn:
            body.append(n)
    mod = ast.Module(body=body, type_ignores=[])
    ns = types.ModuleType("fake_entry")
    ns.__dict__.update(torch=torch, triton=triton, _hb=hb, _k2_kernel=Recorder("k2"), _k2_kernel_kw=Recorder("kw"),
                       _k2_kernel_kw2=Recorder("kw2"))
    exec(compile(mod, path, "exec"), ns.__dict__)
    return ns


def norm_arg(a):
    if isinstance(a, torch.Tensor):
        return ("T", tuple(a.shape), a.dtype)
    return a


def one(path, M, mode, layout, hits):
    hb = make_hb(mode, layout)
    E = load_entry(path, hb)
    g = torch.Generator().manual_seed(M)
    x = torch.empty(M, H, dtype=torch.bfloat16)
    residual = torch.empty(M, HC, H, dtype=torch.bfloat16)
    post = torch.rand(M, HC, generator=g)
    comb = torch.rand(M, HC, HC, generator=g)
    pre_prev = torch.rand(M, HC, generator=g)
    hc_fn = torch.empty(MIX, HC * H)
    hc_scale, hc_base = torch.rand(3, generator=g), torch.rand(MIX, generator=g)
    w = torch.empty(H, dtype=torch.bfloat16)

    CALLS.clear()
    E.entry(x, residual, post, comb, pre_prev, hc_fn, hc_scale, hc_base, w)
    ref = list(CALLS)
    CALLS.clear()

    _ov_mhc.patch(hb, E, lambda k: hits.__setitem__(k, hits.get(k, 0) + 1))
    res_out, y, coef = hb.hc_boundary_fused_deferred(x, residual, post, comb, pre_prev, hc_fn, hc_scale, hc_base, 4, 20,
                                                     1e-20, 1e-6)
    hb.rmsnorm_with_sinkhorn(y, w, 1e-20, coef, emit_fp8=True, fake_quant=True)
    got = list(CALLS)
    assert len(ref) == 1 and len(got) == 1, (len(ref), len(got))
    (rn, rg, ra, rk), (gn, gg, ga, gk) = ref[0], got[0]
    VARIANTS[rn] = VARIANTS.get(rn, 0) + 1
    assert rn == gn, (M, mode, layout, rn, gn)
    assert rg == gg, (M, rg, gg)
    assert [norm_arg(a) for a in ra] == [norm_arg(a) for a in ga], (M, mode, layout)
    assert rk == gk, (M, mode, layout, {k: (rk.get(k), gk.get(k)) for k in set(rk) | set(gk) if rk.get(k) != gk.get(k)})
    return rk


VARIANTS = {}


def main():
    path0 = os.environ.get("MHC_ENTRY", os.path.join(HERE, "root", "src", "dsv41_mhc_boundary_decode", "mhc_decode.py"))
    rec = os.path.dirname(path0)
    for name in (os.path.basename(path0),):
        path = os.path.join(rec, name)
        hits, rows = {}, []
        for M in range(1, 257):
            for mode in (0, 1, 2):
                for layout in (0, 1):
                    k = one(path, M, mode, layout, hits)
                    if k.get("ROW_XCD"):
                        rows.append(M)
        n = 256 * 6
        assert hits["mhc_boundary"] == n and hits["mhc_norm"] == n, hits
        print(f"{name}: {n} launches equal; hits {hits}; ROW_XCD=1 at M {sorted(set(rows))}; variants {VARIANTS}")

    # fallbacks: M 257 and a non-20-iter sinkhorn go to the original functions
    hb = make_hb(0, 0)
    E = load_entry(path0, hb)
    _ov_mhc.patch(hb, E, lambda k: None)
    r = torch.empty(257, HC, H, dtype=torch.bfloat16)
    assert hb.hc_boundary_fused_deferred(r[:, 0], r, None, None, r[:, :, 0], None, None, None, 4, 20, 0, 1e-6) == (
        "orig_deferred",)
    r = torch.empty(6, HC, H, dtype=torch.bfloat16)
    assert hb.hc_boundary_fused_deferred(r[:, 0], r, None, None, r[:, :, 0], None, None, None, 4, 10, 0, 1e-6) == (
        "orig_deferred",)
    print("fallbacks ok")


if __name__ == "__main__":
    main()
