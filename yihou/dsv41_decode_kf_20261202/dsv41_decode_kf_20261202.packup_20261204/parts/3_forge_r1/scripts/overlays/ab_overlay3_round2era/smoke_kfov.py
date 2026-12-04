"""GPU smoke of the KF overlay (run with PYTHONPATH=<overlay> KFOV_OPS=mhc,smla,gemm, one GPU).
Checks: every site patched; mhc shim pair vs the commit's original pair (same module) at M 48/240; gemm shim vs the
image's aiter gemm_a8w8_blockscale at the 5 decode shapes, M 48/240. Prints SNR dB; exit 1 on any failure."""
import sys

import torch

import sitecustomize as S

assert S._OPS, "KFOV_OPS empty"
fails = []


def snr(a, b):
    a, b = a.float(), b.float()
    n = (a - b).pow(2).mean().item()
    return 99.0 if n == 0 else 10 * torch.log10(b.pow(2).mean() / n).item()


dev = "cuda"
torch.manual_seed(0)
if "mhc" in S._OPS:
    import sglang.kernels.ops.layernorm.mhc_boundary_hip as hb
    from sglang.srt.models.deepseek_common.amd import deepseek_v4_fused_mhc as fm   # noqa: F401  (import check)
    from sglang.srt.models.deepseek_common.amd import deepseek_v4_gfx95_dense as dn
    assert dn.rmsnorm_with_sinkhorn is hb.rmsnorm_with_sinkhorn, "dense.py holds the unpatched norm"
    od, on = hb._kfov_orig
    H, HC = 5120, 4
    for M in (48, 240):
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
    assert g.aiter_mxfp8_blockscaled_linear.__name__ == "aiter_mxfp8_blockscaled_linear" and "gemm" in S._ENTRY
    patched = g.aiter_mxfp8_blockscaled_linear.__code__.co_filename.endswith("sitecustomize.py")
    assert patched, "gemm site not patched"
    for N, K in ((1792, 5120), (32768, 1280), (5120, 8192), (4608, 5120), (5120, 2304)):
        for M in (48, 240):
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
    assert hm.aiter_sparse_decode_fwd.__code__.co_filename.endswith("sitecustomize.py"), "smla site not patched"
    print("smla site patched", flush=True)
print("FAILS:", fails if fails else "none")
sys.exit(1 if fails else 0)
