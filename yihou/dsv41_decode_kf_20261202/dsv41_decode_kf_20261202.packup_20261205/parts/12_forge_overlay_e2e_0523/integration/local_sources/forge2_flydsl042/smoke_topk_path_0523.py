"""GPU smoke of the topk shim THROUGH sglang's own call path (forge2 12-05, after alk9/alk7 died in D at the first MoE
forward: the shim's pass-through to the image's aiter.topk_gating used 1.0's 9-argument signature). ONE GPU, inside a
one-off AKLR-image container with the arm's mounts, cwd /sgl-workspace:
    SGLANG_USE_AITER=1 KFOV_OPS=topk HIP_VISIBLE_DEVICES=<g> python3 /kfov6/smoke_topk_path_0523.py
Calls sglang.srt.layers.moe.topk.biased_topk_jit_kernel_impl (the production caller, topk.py:1647 @297e54fd) with
  (1) a COVERED call (384 experts bf16, bias, top-6, renormalize, sqrtsoftplus, scale 2.5) -> shim route "topk"
  (2) an UNCOVERED call (renormalize=False) -> pass-through to the image's aiter.topk_gating (route topk_orig_no_renorm)
and checks: no exception, (1) ids == the image function's ids as sets per row and weights within 1e-3, the expected hit
keys. Prints PASS/FAIL lines and "FAILS: none". Deletes nothing."""
import os
import sys
import traceback

os.environ.setdefault("SGLANG_USE_AITER", "1")
os.environ.setdefault("KFOV_OPS", "topk")
FAILS = []


def step(name, fn):
    try:
        r = fn()
        print(f"PASS {name}: {r}", flush=True)
    except Exception as e:
        FAILS.append(name)
        print(f"FAIL {name}: {e!r}", flush=True)
        traceback.print_exc()


import sitecustomize as sc  # noqa: E402  (the overlay; activation happens at the first sglang.* import below)


def run():
    import torch
    from sglang.srt.layers.moe import topk as T
    import aiter
    assert getattr(aiter.topk_gating, "_kfov_main", False), "aiter.topk_gating is not the shim (site not patched)"
    orig = aiter._kfov_orig_topk
    R, E, K = 48, 384, 6
    g = torch.randn(R, E, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(E, device="cuda", dtype=torch.bfloat16)
    h = torch.empty(R, 16, device="cuda", dtype=torch.bfloat16)
    out = {}
    for renorm in (True, False):
        w, i = T.biased_topk_jit_kernel_impl(h, g, b, K, renorm, scoring_func="sqrtsoftplus",
                                             routed_scaling_factor=2.5)
        w0 = torch.empty_like(w)
        i0 = torch.empty_like(i)
        orig(w0, i0, g, b, renorm, 2.5, "sqrtsoftplus")
        same = all(set(i[r].tolist()) == set(i0[r].tolist()) for r in range(R))
        dw = (w.sort(dim=1).values - w0.sort(dim=1).values).abs().max().item()
        assert same and dw < 1e-3, f"renorm={renorm}: ids same {same}, max |dw| {dw}"
        out[f"renorm={renorm}"] = f"ids equal, max|dw| {dw:.2e}"
    hits = dict(sc._HITS)
    assert hits.get("topk", 0) >= 1 and hits.get("topk_orig_no_renorm", 0) >= 1, hits
    out["hits"] = {k: v for k, v in hits.items() if k.startswith("topk")}
    return out


step("topk via sglang biased_topk_jit_kernel_impl (covered + pass-through)", run)
print("FAILS:", FAILS if FAILS else "none")
sys.exit(1 if FAILS else 0)
