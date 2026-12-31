#!/usr/bin/env python3
"""1-GPU micro-bench of patches-dfp8 (dense online FP8, per-channel weight / per-token activation, torch._scaled_mm)
against the BF16 path the layer takes today (UnquantizedLinearMethod.apply), on GLM-5.2's dense shapes.

Times each GEMM (including the activation quant) inside a captured HIP graph, as decode runs it, and reports the
relative error of the FP8 output against BF16. Decode rows: M = tokens per DP rank per verify step (K3: 4 per request).
Also reports the totals per decode step (78 layers x attention + 3 dense MLP layers).

    bench_dense_fp8.py [M ...]
"""

import sys

import torch

from sglang.srt.layers.quantization.quark.quark import DenseOnlineFp8LinearMethod
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

# (name, N, K, layers per decode step on one decode GPU); attention is replicated per rank (attn DP4, attn TP1),
# the dense MLP of layers 0-2 is TP4-sharded (gate_up 2*12288/4, down K 12288/4)
SHAPES = [
    ("fused_qkv_a_proj", 2624, 6144, 78),
    ("q_b_proj", 16384, 2048, 78),
    ("o_proj", 6144, 16384, 78),
    ("mlp.gate_up_proj/tp4", 6144, 6144, 3),
    ("mlp.down_proj/tp4", 6144, 3072, 3),
]


class Layer(torch.nn.Module):
    pass


def make(method, n, k, w):
    layer = Layer()
    with torch.device("cuda"):  # the model loader builds layers under the GPU default device
        method.create_weights(layer, k, [n], k, n, torch.bfloat16)
    layer.weight.data.copy_(w)
    layer.bias = None
    method.process_weights_after_loading(layer)
    return layer


def graph_time(fn, iters=200):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(10):
            fn()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000 / (iters * 10)  # us per call


def main():
    ms = [int(x) for x in sys.argv[1:]] or [16, 56, 68, 128, 8192]
    torch.manual_seed(0)
    dev = torch.device("cuda")
    print(f"device {torch.cuda.get_device_name()}, torch {torch.__version__}")
    print(f"{'shape':22s} {'N':>6s} {'K':>6s} {'M':>5s} {'bf16 us':>9s} {'fp8 us':>9s} {'ratio':>6s} {'rel err':>8s}")
    totals = {}
    for name, n, k, per_step in SHAPES:
        w = (torch.randn(n, k, device=dev) * 0.02).to(torch.bfloat16)
        bf = make(UnquantizedLinearMethod(), n, k, w)
        f8 = make(DenseOnlineFp8LinearMethod(), n, k, w)
        bm, fm = UnquantizedLinearMethod(), DenseOnlineFp8LinearMethod()
        for m in ms:
            x = torch.randn(m, k, device=dev).to(torch.bfloat16)
            ref = bm.apply(bf, x)
            out = fm.apply(f8, x)
            err = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
            tb = graph_time(lambda: bm.apply(bf, x))
            tf = graph_time(lambda: fm.apply(f8, x))
            t = totals.setdefault(m, [0.0, 0.0])
            t[0] += tb * per_step
            t[1] += tf * per_step
            print(f"{name:22s} {n:6d} {k:6d} {m:5d} {tb:9.1f} {tf:9.1f} {tf / tb:6.2f} {err:8.4f}", flush=True)
        del bf, f8, w
        torch.cuda.empty_cache()
    for m, (tb, tf) in sorted(totals.items()):
        print(f"per decode step (M={m}): bf16 {tb / 1000:.2f} ms  fp8 {tf / 1000:.2f} ms  delta {(tf - tb) / 1000:+.2f} ms")


if __name__ == "__main__":
    main()
