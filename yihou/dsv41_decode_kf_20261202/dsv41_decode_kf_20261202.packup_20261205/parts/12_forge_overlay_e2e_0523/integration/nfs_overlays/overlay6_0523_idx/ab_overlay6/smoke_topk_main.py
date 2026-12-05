"""GPU smoke for _ov_topk (run inside the image container after build_topk_main.sh; needs one gfx950 GPU).
For DSv4.1 decode router shapes (gating bf16 [R, 384], bias bf16 [384], top-6, renorm, sqrtsoftplus, scale 1.5;
R = 6*B verify rows and 5*B draft rows per rank, B in 1..40, plus 4 DP ranks padded rows 24*B) it runs the image's
aiter.topk_gating and the shim's main path on the same inputs, and records: ids equal exactly / as sets, max |weight
diff| (after sorting per row), the launched kernel names (torch.profiler, one call each), and mean us per call over
ITERS launches (CUDA events). Writes one json. Deletes nothing.
Usage: python3 smoke_topk_main.py --out /out/.../smoke_topk_main.json [--iters 200]"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _ov_topk as T  # noqa: E402


def kernels(fn):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        fn()
        torch.cuda.synchronize()
    return sorted({e.name for e in p.events() if "topk" in e.name})


def timed(fn, iters):
    for _ in range(10):
        fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=200)
    a = ap.parse_args()
    import aiter
    orig = aiter.topk_gating
    E = T.load_entry()
    hits = {}
    T.patch(aiter, E, lambda k: hits.__setitem__(k, hits.get(k, 0) + 1))
    shim = aiter.topk_gating
    rows = sorted({m * b for b in range(1, 41) for m in (5, 6, 24)})
    dev = torch.device("cuda", 0)
    g = torch.Generator(device=dev).manual_seed(0)
    bias = (torch.randn(384, device=dev, generator=g) * 0.1).to(torch.bfloat16)
    res = []
    for R in rows:
        x = torch.randn(R, 384, device=dev, generator=g).to(torch.bfloat16)
        if R % 7 == 0:   # exact ties between experts on some rows
            x[:, 1::2] = x[:, 0::2]
        w0 = torch.empty(R, 6, dtype=torch.float32, device=dev)
        i0 = torch.empty(R, 6, dtype=torch.int32, device=dev)
        w1, i1 = torch.empty_like(w0), torch.empty_like(i0)
        f0 = lambda: orig(w0, i0, x, bias, True, 1.5, score_func="sqrtsoftplus")  # noqa: E731
        f1 = lambda: shim(w1, i1, x, bias, True, 1.5, score_func="sqrtsoftplus")  # noqa: E731
        f0()
        f1()
        torch.cuda.synchronize()
        r = {"R": R, "ids_exact": bool(torch.equal(i0, i1)),
             "ids_set": bool(torch.equal(i0.sort(1).values, i1.sort(1).values)),
             "max_abs_w": float((w0.sort(1).values - w1.sort(1).values).abs().max()),
             "k_image": kernels(f0), "k_main": kernels(f1),
             "us_image": timed(f0, a.iters), "us_main": timed(f1, a.iters)}
        res.append(r)
        print(json.dumps(r), flush=True)
    out = {"main_sha": T.MAIN_SHA, "so": E.path, "info": T.INFO, "hits": hits, "rows": res,
           "all_ids_set": all(r["ids_set"] for r in res), "all_ids_exact": all(r["ids_exact"] for r in res),
           "all_main_vwave": all(any("vwave" in k for k in r["k_main"]) for r in res)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("SMOKE", json.dumps({k: out[k] for k in ("all_ids_set", "all_ids_exact", "all_main_vwave", "hits")}))


if __name__ == "__main__":
    main()
