"""GPU smoke of overlay5 (one GPU, inside the tool3 container, before any tool3 run):
    PYTHONPATH=/kit/ab_overlay5 KFOV_OPS=moe,indexer,smla,mhc,gemm,topk HIP_VISIBLE_DEVICES=0 python3 smoke_kfov5.py
Checks: activation (entry order, isolation, COMMITs) and that every enabled site is patched when the model-side
modules are imported; mhc shim pair vs the commit's original pair (same module) at M 48/192/240 (incl. ROW_XCD M);
gemm entry vs the image's aiter gemm_a8w8_blockscale at the 5 decode shapes, M 48/192/240; topk main .so load
(ABI / arch). MoE / indexer / smla numerics are left to the tool3 run (KFOV_MOE_CHECK=1, KFOV_TOPK_CHECK=1 eager
checks) and to the Forge gates. Prints SNR dB; exit 1 on any failure. Deletes nothing."""
import json
import sys

import torch

import sitecustomize as S

assert S._OPS, "KFOV_OPS empty"
import sglang  # noqa: E402,F401  (activation)

fails = []


def snr(a, b):
    a, b = a.float(), b.float()
    n = (a - b).pow(2).mean().item()
    return 99.0 if n == 0 else 10 * torch.log10(b.pow(2).mean() / n).item()


print("order", S._INFO["order"], "isolation", json.dumps(S._INFO["isolation"]), flush=True)
for op, e in S._INFO["entries"].items():
    print(f"entry {op}: {e['commit'][:80]}", flush=True)
dev = "cuda"
torch.manual_seed(0)
if "mhc" in S._OPS:
    import sglang.kernels.ops.layernorm.mhc_boundary_hip as hb
    from sglang.srt.models.deepseek_common.amd import deepseek_v4_fused_mhc as fm
    from sglang.srt.models.deepseek_common.amd import deepseek_v4_gfx95_dense as dn
    assert dn.rmsnorm_with_sinkhorn is hb.rmsnorm_with_sinkhorn, "dense.py holds the unpatched norm"
    assert fm.hc_boundary_fused_deferred is hb.hc_boundary_fused_deferred, "fused_mhc holds the unpatched boundary"
    od, on = hb._kfov_orig
    H, HC = 5120, 4
    for M in (48, 192, 240):
        x = torch.randn(M, H, device=dev, dtype=torch.bfloat16)
        res = torch.randn(M, HC, H, device=dev, dtype=torch.bfloat16)
        post = torch.rand(M, HC, device=dev) * 2
        comb = torch.softmax(torch.randn(M, HC, HC, device=dev), -1)
        pre = torch.rand(M, HC, device=dev)
        fn = torch.randn(24, HC * H, device=dev) * 0.01
        sc = torch.tensor([0.5, 0.5, 0.5], device=dev)
        base = torch.randn(24, device=dev) * 0.1
        w = torch.rand(H, device=dev, dtype=torch.bfloat16) + 0.5
        r1, y1, c1 = od(x, res, post, comb, pre, fn, sc, base, 4, 20, 1e-20, 1e-6)
        q1, n1 = on(y1, w, 1e-20, c1, emit_fp8=True)
        r2, y2, c2 = hb.hc_boundary_fused_deferred(x, res, post, comb, pre, fn, sc, base, 4, 20, 1e-20, 1e-6)
        q2, n2 = hb.rmsnorm_with_sinkhorn(y2, w, 1e-20, c2, emit_fp8=True)
        torch.cuda.synchronize()
        s = dict(res=snr(r2, r1), y=snr(y2, y1), norm=snr(n2, n1), pre=snr(c2._pre, c1.pre), post=snr(c2._post, c1.post),
                 comb=snr(c2._comb, c1.comb), xq=snr(q2.q.float(), q1.q.float()))
        print(f"mhc M={M} " + " ".join(f"{k}={v:.1f}" for k, v in s.items()), flush=True)
        if min(s.values()) < 28:
            fails.append(f"mhc M={M} {s}")
if "gemm" in S._OPS:
    import sglang.kernels.ops.gemm.mxfp8_aiter_gfx95 as g
    from aiter import gemm_a8w8_blockscale
    assert hasattr(g, "_kfov_orig_gemm"), "gemm site not patched"
    for N, K in ((1792, 5120), (32768, 1280), (5120, 8192), (4608, 5120), (5120, 2304)):
        for M in (48, 192, 240):
            xq = (torch.randn(M, K, device=dev) * 2).to(torch.float8_e4m3fn)
            xs = torch.randint(120, 130, (M, K // 32), device=dev, dtype=torch.uint8)
            wq = (torch.randn(N, K, device=dev) * 2).to(torch.float8_e4m3fn)
            ws = torch.randint(118, 126, ((N + 31) // 32, K // 32), device=dev, dtype=torch.uint8)
            ref = gemm_a8w8_blockscale(xq, wq, xs, ws, dtype=torch.bfloat16)
            out = S._ENTRY["gemm"].entry(xq, xs, wq, ws)
            torch.cuda.synchronize()
            v = snr(out, ref)
            print(f"gemm N={N} K={K} M={M} snr={v:.1f}", flush=True)
            if v < 40:
                fails.append(f"gemm {N}x{K} M={M} {v:.1f}")
if "smla" in S._OPS:
    import sglang.srt.layers.attention.hip_flash_mla as hm
    assert hasattr(hm, "_kfov_smla_orig"), "smla site not patched"
    assert S._HITS.get("smla_orig_is_commit") == 1, S._HITS
    print("smla site patched", flush=True)
if "indexer" in S._OPS:
    import sglang.srt.layers.attention.deepseek_v4_backend_hip_radix as rx
    import sglang.srt.layers.attention.dsv4.low_ratio_backend_hip as lr
    assert hasattr(lr, "_kfov_idx_orig"), "indexer site not patched"
    assert rx.low_ratio_index_topk_hip_decode is lr.low_ratio_index_topk_hip_decode, "radix holds the image function"
    print("indexer site patched", flush=True)
if "moe" in S._OPS:
    import aiter.fused_moe as fmo
    assert getattr(fmo, "_kfov_moe_patched", False), "moe site not patched"
    print("moe site patched; info", json.dumps(sys.modules["_ov_moe"].INFO, default=str), flush=True)
if "topk" in S._OPS:
    import aiter
    T = sys.modules["_ov_topk"]
    assert getattr(aiter.topk_gating, "_kfov_main", False), "topk site not patched"
    S._ENTRY["topk"].module()   # dlopen + ABI / arch checks (raises on mismatch)
    print("topk main module loaded; info", json.dumps(T.INFO, default=str), flush=True)
print("FAILS:", fails if fails else "none")
sys.exit(1 if fails else 0)
