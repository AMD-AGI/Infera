"""Sweep the gfx950 MXFP8 prefill GEMM routes of SGLang 6be0d75ae for DSv4.1-Flash dense shapes.
Routes: in-tree FlyDSL mxfp8_gemm (default heuristic vs block_m x xcd_swizzle grid), aiter
gemm_a8w8_blockscale group32 (plain weight) and preshuffled (SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE=1 route).
Output: TSV rows shape/route/config/us/maxdiff vs the default FlyDSL output. Run inside the sglang image."""
import argparse, statistics, sys
import torch
from sglang.kernels.ops.gemm import mxfp8_flydsl_gfx95 as fly
from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import mxfp8_operand

SHAPES = [  # name, M, N, K
    ("attn.wqkv_a", 16384, 1792, 5120), ("attn.wq_b", 16384, 32768, 1280),
    ("indexer.wq_b", 16384, 4096, 1280), ("attn.wo_b", 16384, 5120, 8192),
    ("shared.gate_up", 16384, 4608, 5120), ("shared.down", 16384, 5120, 2304),
    ("engram.wkv", 16384, 25600, 6144),
]

def bench(fn, iters):
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000)
    return statistics.median(ts)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--aiter", action="store_true"); ap.add_argument("--only", default="")
    a = ap.parse_args()
    torch.manual_seed(0); dev = "cuda"
    print("name\tM\tN\tK\troute\tblock_m\txcd\tus\ttflops\tmaxdiff", flush=True)
    for name, m, n, k in SHAPES:
        if a.only and a.only not in name:
            continue
        x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
        xq, xs = mxfp8_operand(x, None)
        w = (torch.randn(n, k, device=dev) * 0.5).to(torch.float8_e4m3fn)
        wrows = torch.randint(120, 128, (n, k // 32), device=dev, dtype=torch.uint8)
        ws_fly = fly.mxfp8_scale_layout(wrows)
        xs_fly = fly.mxfp8_scale_layout(xs)
        flops = 2 * m * n * k
        dbm = fly._default_block_m(m, n, dev)
        ref = fly.mxfp8_gemm(xq, xs_fly, w, ws_fly)
        def row(route, bm, xcd, us, out):
            d = (out.float() - ref.float()).abs().max().item() if out is not None else float("nan")
            print(f"{name}\t{m}\t{n}\t{k}\t{route}\t{bm}\t{xcd}\t{us:.1f}\t{flops/us/1e6:.0f}\t{d:.3g}", flush=True)
        us = bench(lambda: fly.mxfp8_gemm(xq, xs_fly, w, ws_fly), a.iters)
        row("flydsl_default", dbm, 4, us, ref)
        for bm in (128, 256):
            for xcd in (0, 1, 2, 4, 8, 16):
                try:
                    f = lambda: fly.mxfp8_gemm(xq, xs_fly, w, ws_fly, block_m=bm, xcd_swizzle=xcd)
                    out = f(); us = bench(f, a.iters); row("flydsl", bm, xcd, us, out)
                except Exception as e:
                    print(f"# {name} flydsl bm={bm} xcd={xcd} failed: {e}", file=sys.stderr)
        if a.aiter:
            from aiter import gemm_a8w8_blockscale
            from aiter.ops.shuffle import shuffle_weight
            wc = wrows[::32].contiguous()  # compact [N/32, K/32] block scales (all rows of a block equal below)
            wrows_b = wc.repeat_interleave(32, 0)[:n].contiguous()
            ref_b = fly.mxfp8_gemm(xq, xs_fly, w, fly.mxfp8_scale_layout(wrows_b))
            for route, wt, pre in (("aiter_g32", w, False), ("aiter_g32_preshuf", shuffle_weight(w, (16, 16)), True)):
                try:
                    f = lambda: gemm_a8w8_blockscale(xq, wt, xs, wc, dtype=torch.bfloat16, isBpreshuffled=pre)
                    out = f(); us = bench(f, a.iters)
                    d = (out.float() - ref_b.float()).abs().max().item()
                    print(f"{name}\t{m}\t{n}\t{k}\t{route}\t-\t-\t{us:.1f}\t{flops/us/1e6:.0f}\t{d:.3g}", flush=True)
                except Exception as e:
                    print(f"# {name} {route} failed: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
        del x, xq, xs, w, ref
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
