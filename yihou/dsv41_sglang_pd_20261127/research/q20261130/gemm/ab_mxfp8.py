"""Interleaved A/B of the gfx950 MXFP8 dense routes for DSv4.1-Flash prefill shapes (M=16384 and the
M=128 late-layer tail): in-tree FlyDSL (default heuristic / a fixed block_m,xcd), aiter group32 on the
plain weight, aiter preshuffled (the SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE=1 route, table from
AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE). R rounds, every route once per round; prints
the min and median of the per-round medians (us)."""
import argparse, statistics
import torch
from sglang.kernels.ops.gemm import mxfp8_flydsl_gfx95 as fly
from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import mxfp8_operand
from aiter import gemm_a8w8_blockscale
from aiter.ops.shuffle import shuffle_weight

NK = [("attn.wqkv_a", 1792, 5120), ("attn.wq_b", 32768, 1280), ("indexer.wq_b", 4096, 1280),
      ("attn.wo_b", 5120, 8192), ("shared.gate_up", 4608, 5120), ("shared.down", 5120, 2304),
      ("engram.wkv", 25600, 6144)]

def med(fn, iters, batch=20):
    """Median per-call GPU time of `batch` back-to-back calls between two events (the CPU runs ahead,
    so launch overhead is hidden unless the kernel is shorter than the launch)."""
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(max(1, iters // 3)):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(batch):
            fn()
        e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e) * 1000 / batch)
    return statistics.median(ts)

ap = argparse.ArgumentParser(); ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--iters", type=int, default=30); ap.add_argument("--ms", default="16384,128")
a = ap.parse_args(); dev = "cuda"; torch.manual_seed(0)
print("name\tM\tN\tK\troute\tmin_us\tmed_us\tmaxdiff_vs_fly", flush=True)
for name, n, k in NK:
    w = (torch.randn(n, k, device=dev) * 0.5).to(torch.float8_e4m3fn)
    wc = torch.randint(120, 128, ((n + 31) // 32, k // 32), device=dev, dtype=torch.uint8)
    wrows = wc.repeat_interleave(32, 0)[:n].contiguous()
    ws_fly = fly.mxfp8_scale_layout(wrows)
    wsh = shuffle_weight(w, (16, 16))
    for m in map(int, a.ms.split(",")):
        x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
        xq, xs = mxfp8_operand(x, None)
        xs_fly = fly.mxfp8_scale_layout(xs)
        routes = {
            "fly_default": lambda: fly.mxfp8_gemm(xq, xs_fly, w, ws_fly),
            "fly_256_x2": lambda: fly.mxfp8_gemm(xq, xs_fly, w, ws_fly, block_m=256, xcd_swizzle=2),
            "fly_256_x8": lambda: fly.mxfp8_gemm(xq, xs_fly, w, ws_fly, block_m=256, xcd_swizzle=8),
            "aiter_g32": lambda: gemm_a8w8_blockscale(xq, w, xs, wc, dtype=torch.bfloat16),
            "aiter_preshuf": lambda: gemm_a8w8_blockscale(xq, wsh, xs, wc, dtype=torch.bfloat16, isBpreshuffled=True),
        }
        ref = routes["fly_default"]().float()
        diffs = {r: (f().float() - ref).abs().max().item() for r, f in routes.items()}
        res = {r: [] for r in routes}
        for _ in range(a.rounds):
            for r, f in routes.items():
                res[r].append(med(f, a.iters))
        for r in routes:
            print(f"{name}\t{m}\t{n}\t{k}\t{r}\t{min(res[r]):.1f}\t{statistics.median(res[r]):.1f}\t{diffs[r]:.3g}", flush=True)
        del x, xq, xs, xs_fly, ref
    del w, wsh
    torch.cuda.empty_cache()
