"""CPU unit test of _ov_smla against the reconstructed 7c59eef entry (ab_overlay5/_recon_smla: image files + the 7
round-2 patches applied with git am). The entry's kernel imports are stubbed with recorders, so this checks dispatch and
kwargs only (no kernels run). Usage: python3 test_ov_smla.py"""
import ast
import os
import sys
import types

import torch

torch.cuda.is_current_stream_capturing = lambda: False   # CPU-only torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _ov_smla as S  # noqa: E402

CALLS = []


def fake_pa(q3, cache, idx, indptr, sink, scale, skip_reduce=True, **kw):
    CALLS.append(dict(skip_reduce=skip_reduce, indptr=indptr.tolist(), **{
        k: (v.tolist() if torch.is_tensor(v) and k.endswith("indptr") else v) for k, v in kw.items()
        if k not in ("extra_cache", "extra_indices")}))
    n, h, d = q3.shape
    if skip_reduce:   # pretend 2-split partials
        return torch.zeros(n, 2, h, d), torch.zeros(n, 2, h), torch.zeros(n, 2, h)
    return torch.zeros(n, h, d, dtype=q3.dtype)


def fake_reduce(acc, pm, pl, sink, dtype, inv_rope=None):
    CALLS.append(dict(reduce=True, inv_rope=inv_rope is not None))
    return torch.zeros(acc.shape[0], acc.shape[2], acc.shape[3], dtype=dtype)


def load_entry():
    src = open(os.path.join(HERE, "_recon_smla", "sparse_mla_decode.py")).read()
    tree = ast.parse(src)
    body = []
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and getattr(
                node.value.func, "id", "") == "_install_checkout_modules":
            continue
        if isinstance(node, ast.ImportFrom) and node.module in (
                "aiter.ops.triton.attention.pa_decode_sparse", "sglang.kernels.ops.attention.sparse_decode_reduce_hip"):
            continue
        body.append(node)
    tree.body = body
    E = types.ModuleType("E")
    E.__file__ = os.path.join(HERE, "_recon_smla", "sparse_mla_decode.py")
    E.pa_decode_sparse, E.gfx_sparse_split_reduce = fake_pa, fake_reduce
    exec(compile(tree, "entry", "exec"), E.__dict__)
    return E


class _L:
    def __init__(self, b):
        self.bytes_per_token = b


def fake_m():
    m = types.ModuleType("hip_flash_mla")
    m.KVLayout = types.SimpleNamespace(V41=_L(9991), V41_FP4=_L(9992))
    m._AITER_SPARSE_SINGLE_SPLIT_MIN_TOKENS = 1024
    m.hip_attn_kv_splits = lambda: 0
    m._uniform_indptr = lambda n, w, dev: torch.arange(0, (n + 1) * w, w, dtype=torch.int32)
    m._apply_inverse_rope = lambda out, ir: CALLS.append(dict(inv_rope_launch=True))
    m.ORIG = []

    def orig(q, *a, **kw):
        m.ORIG.append(q.shape[0] * q.shape[1])
        return q, None
    m.aiter_sparse_decode_fwd = orig
    return m


def args(n, h=64, extra=True, sw=128, ew=512, row=584):
    q = torch.zeros(n, 1, h, 8, dtype=torch.bfloat16)
    kc = torch.zeros(4, 4, 1, row, dtype=torch.uint8)
    ind = torch.zeros(n, 1, sw, dtype=torch.int32)
    d = dict(q=q, k_cache=kc, indices=ind, attn_sink=torch.zeros(h), softmax_scale=0.04, head_dim_v=512,
             block_table=None)
    if extra:
        d.update(extra_k_cache=torch.zeros(4, 4, 1, row, dtype=torch.uint8),
                 extra_indices_in_kvcache=torch.zeros(n, 1, ew, dtype=torch.int32))
    return d


def main():
    E = load_entry()
    m = fake_m()
    hits = {}
    S.install(m, E, lambda k: hits.__setitem__(k, hits.get(k, 0) + 1))
    plan, rc, uni, table_rows, gen = S.tables(E)
    print("table rows", sorted(table_rows))
    print("generic rows", sorted(gen))
    assert gen == {180, 192, 240}, gen
    fails = 0
    for n in sorted(S.MEASURED_ROWS):
        a = args(n)
        CALLS.clear()
        E.entry(a["q"], a["k_cache"], a["indices"], a["attn_sink"], a["softmax_scale"], a["extra_k_cache"],
                a["extra_indices_in_kvcache"])
        ref = list(CALLS)
        CALLS.clear()
        m.aiter_sparse_decode_fwd(**a)
        got = list(CALLS)
        ok = ref == got
        fails += not ok
        print(f"n={n:4d} route={'table' if n in table_rows else 'generic'} kwargs==entry: {ok}  {got[0]}")
    # inv_rope: table row with aiter combine (no partials) -> separate launch; generic row -> fused into reduce
    for n, want in ((48, [{"inv_rope_launch": True}]), (192, [{"reduce": True, "inv_rope": True}])):
        CALLS.clear()
        m.aiter_sparse_decode_fwd(**args(n), inv_rope=(torch.zeros(1), torch.zeros(1)))
        assert CALLS[1:] == want, (n, CALLS)
    # declines -> orig
    m.ORIG.clear()
    m.aiter_sparse_decode_fwd(**args(40, extra=False))      # draft rows (SWA only)
    m.aiter_sparse_decode_fwd(**args(40))                   # untuned n
    m.aiter_sparse_decode_fwd(**args(48, h=16))             # 16 heads
    m.aiter_sparse_decode_fwd(**args(48, row=9991))         # V41 compact layout
    m.aiter_sparse_decode_fwd(**args(1200))                 # prefill-size
    assert m.ORIG == [40, 40, 48, 48, 1200], m.ORIG
    print("hits", hits)
    print("FAIL" if fails else "PASS", fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
