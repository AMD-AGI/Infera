#!/usr/bin/env python3
"""Candidate B pre-check on one GPU (HANDOFF 13): MXFP4 quantize -> dequantize (instr/mxfp4_dequant.py) -> requantize.

1. nibble order: reconstruction error of x vs dequant(quant(x)) for low-first / high-first; the right one is far smaller.
2. idempotence: quant(dequant(quant(x))) == quant(x), codes and scales bit for bit, for aiter's hip per_1x32 quant and for
   its Triton dynamic_mxfp4_quant; and whether the two quant routines agree on raw x (if they do not, their rounding
   rules differ and the in-kernel quant of the a4w4 MoE may differ too).
3. cost at prefill sizes: per_1x32 quant and the dequant for M = 16384 and 32768 rows of K = 5120 (bf16 hidden of DSV4.1).
"""
import torch

from aiter import QuantType, get_hip_quant
from mxfp4_dequant import mxfp4_to_bf16

K = 5120
torch.manual_seed(0)
dev = "cuda"
hip_q = get_hip_quant(QuantType.per_1x32)
try:
    from aiter.utility.fp4_utils import dynamic_mxfp4_quant as tri_q
except Exception as e:  # noqa: BLE001
    tri_q = None
    print("no aiter.utility.fp4_utils.dynamic_mxfp4_quant:", e)


def act(M):
    # activation-like: per-row scale spread over 3 decades, heavy-ish tails
    x = torch.randn(M, K, device=dev, dtype=torch.float32)
    x = x * torch.exp(torch.randn(M, 1, device=dev) * 1.5) * (1 + 3 * (torch.rand(M, K, device=dev) < 0.01))
    return x.to(torch.bfloat16)


def hq(x):
    q, s = hip_q(x, shuffle=False)
    return q.view(torch.uint8), s[: x.shape[0]].contiguous().view(torch.uint8)


x = act(4096)
q, s = hq(x)
print(f"hip per_1x32: q {tuple(q.shape)} s {tuple(s.shape)}")
for lf in (True, False):
    d = mxfp4_to_bf16(q, s, low_first=lf).float()
    rel = ((d - x.float()).norm() / x.float().norm()).item()
    print(f"low_first={lf}: relative reconstruction error {rel:.4f}")
lf = min((True, False), key=lambda o: ((mxfp4_to_bf16(q, s, low_first=o).float() - x.float()).norm()).item())
print(f"-> nibble order low_first={lf}")
d = mxfp4_to_bf16(q, s, low_first=lf)
q2, s2 = hq(d)
print(f"hip idempotence: codes equal {torch.equal(q, q2)} ({(q != q2).sum().item()} bytes differ), "
      f"scales equal {torch.equal(s, s2)} ({(s != s2).sum().item()} differ)")
if tri_q is not None:
    try:
        tq, ts = tri_q(x)
        tq, ts = tq.view(torch.uint8), ts[: x.shape[0], : K // 32].contiguous().view(torch.uint8)
        print(f"triton dynamic_mxfp4_quant on raw x vs hip: codes equal {torch.equal(tq, q)} "
              f"({(tq != q).sum().item()} differ), scales equal {torch.equal(ts, s)} ({(ts != s).sum().item()} differ)")
        tq2, ts2 = tri_q(d)
        tq2, ts2 = tq2.view(torch.uint8), ts2[: x.shape[0], : K // 32].contiguous().view(torch.uint8)
        print(f"triton requant of dequant vs hip quant of x: codes equal {torch.equal(tq2, q)} "
              f"({(tq2 != q).sum().item()} differ), scales equal {torch.equal(ts2, s)}")
    except Exception as e:  # noqa: BLE001
        print("triton quant comparison failed:", repr(e))


def timeit(fn, n=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n


for M in (16384, 32768):
    x = act(M)
    q, s = hq(x)
    out = torch.empty(M, K, dtype=torch.bfloat16, device=dev)
    tq_ms = timeit(lambda: hip_q(x, shuffle=False))
    td_ms = timeit(lambda: mxfp4_to_bf16(q, s, low_first=lf, out=out))
    gb = (q.numel() + s.numel() + out.numel() * 2) / 1e9
    print(f"M={M}: hip per_1x32 quant {tq_ms:.3f} ms, dequant {td_ms:.3f} ms ({gb / td_ms * 1e3:.0f} GB/s)")
