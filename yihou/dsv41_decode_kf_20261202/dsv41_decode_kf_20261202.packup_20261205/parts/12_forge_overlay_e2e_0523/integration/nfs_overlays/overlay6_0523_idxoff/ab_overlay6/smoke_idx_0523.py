"""GPU smoke of the 0.5.23 indexer port (forge2 12-05), ONE GPU, inside a one-off container of the AKLR image with the
arm's mounts (/kfov6 overlay, /kfov6_flydsl, the .pth) and cwd /sgl-workspace:
    HIP_VISIBLE_DEVICES=<g> python3 /kfov6/smoke_idx_0523.py
Steps (each prints PASS/FAIL; exit 1 on any FAIL):
  1 flydsl first on sys.path is 0.4.2 (/kfov6_flydsl)
  2 private 1.0 top-k JIT module (kf10_topk._jit_topk_v2_module) compiles with the vendored headers
  3 kf10 paged top-k (plan_topk_v2 + topk_transform_paged_v2, page_tables None) == torch.topk as sets, random fp32
    rows of length 4096 / 16384 / 70000, k = 512
  4 activation: KFOV_OPS (default smla,mhc,gemm,indexer) + KFOV_COMPAT=0523 -> `import sglang.srt.layers.attention.dsv4.
    low_ratio_backend_hip` activates the overlay; entries load, isolation ok (kfov report written to $KFOV_REPORT)
  5 the indexer checkout's patched JIT builds compile: indexer_decode._topk_short_module, _topk_short2tab_module (names
    probed), candidate_blocks_hip's topk2tab / wide / long builders
Deletes nothing; writes the JIT caches under /root, /tmp, /cache of the container."""
import importlib
import os
import sys
import traceback

FAILS = []


def step(name, fn):
    try:
        r = fn()
        print(f"PASS {name}: {r}" if r is not None else f"PASS {name}", flush=True)
    except Exception as e:
        FAILS.append(name)
        print(f"FAIL {name}: {e!r}", flush=True)
        traceback.print_exc()


def s1():
    import importlib.metadata
    import flydsl
    v = importlib.metadata.version("flydsl")
    assert v == "0.4.2" and flydsl.__file__.startswith("/kfov6_flydsl"), (v, flydsl.__file__)
    return (v, flydsl.__file__)


def s2():
    import kf10_topk
    m = kf10_topk._jit_topk_v2_module()
    return type(m).__name__


def s3():
    import torch
    import kf10_topk
    out = []
    for L in (4096, 16384, 70000):
        rows = 6
        scores = torch.randn(rows, L, device="cuda", dtype=torch.float32)
        seq = torch.full((rows,), L, device="cuda", dtype=torch.int32)
        meta = kf10_topk.plan_topk_v2(seq)
        idx = torch.empty(rows, 512, device="cuda", dtype=torch.int32)
        kf10_topk.topk_transform_paged_v2(scores, seq, None, idx, 1, meta)
        ref = torch.topk(scores, 512, dim=-1).indices
        ok = all(set(idx[r].tolist()) == set(ref[r].tolist()) for r in range(rows))
        assert ok, f"L={L} set mismatch"
        out.append(L)
    return f"sets equal at L {out}"


def s4():
    os.environ.setdefault("KFOV_OPS", "smla,mhc,gemm,indexer")
    os.environ.setdefault("KFOV_COMPAT", "0523")
    os.environ.setdefault("KFOV_REPORT", "/tmp/kfov_smoke_idx")
    import sitecustomize as sc
    importlib.import_module("sglang.srt.layers.attention.dsv4.low_ratio_backend_hip")
    assert sc._DONE and sc._READY, (sc._DONE, sc._READY)
    return {"order": sc._INFO.get("order"), "isolation": sc._INFO.get("isolation"), "compat": sc._INFO.get("compat"),
            "patched": sorted(sc._PATCHED)}


def s5():
    E = sys.modules.get("_kfov_indexer")
    cb = importlib.import_module("sglang.kernels.ops.attention.dsv4.candidate_blocks_hip")
    built = []
    for mod in [m for m in (E,) if m is not None] + [cb]:
        for n in sorted(dir(mod)):
            f = getattr(mod, n)
            if callable(f) and n.endswith("_module") and n.startswith("_topk") and getattr(f, "__wrapped__", None) is not None:
                f()
                built.append(f"{mod.__name__.rsplit('.', 1)[-1]}.{n}")
    assert built, "no JIT builders found"
    return built


# order (gate 12-05 07:43Z): activation FIRST. Importing kf10_topk imports sglang.* and so triggers the overlay activation
# itself; when its JIT build then failed, the half-imported namespace package was dropped and step 4 saw KeyError('sglang').
step("1 flydsl 0.4.2 first on sys.path", s1)
step("4 overlay activation on the 0.5.23 image", s4)
step("2 kf10 top-k v2 JIT compile", s2)
step("3 kf10 paged top-k == torch.topk (sets)", s3)
step("5 indexer checkout JIT builds", s5)
print("FAILS:", FAILS if FAILS else "none")
sys.exit(1 if FAILS else 0)
