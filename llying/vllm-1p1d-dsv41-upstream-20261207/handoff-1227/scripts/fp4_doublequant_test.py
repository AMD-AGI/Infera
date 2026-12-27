#!/usr/bin/env python3
"""Candidate B pre-check 2 (HANDOFF 13): how much extra error does "quantize -> all-gather -> dequantize -> kernel requant"
add over the kernel's single inline quant? Quant routines compared: aiter hip per_1x32 (H) and aiter Triton
dynamic_mxfp4_quant (T). For each pair (pre-quant P, kernel quant Q): relative error of D(Q(D(P(x)))) vs x, against the
single-quant error of D(Q(x)) vs x, and the fraction of codes / scales that differ from Q(x). Also T's own idempotence.
"""
import torch

from aiter import QuantType, get_hip_quant
from aiter.utility.fp4_utils import dynamic_mxfp4_quant
from mxfp4_dequant import mxfp4_to_bf16

K = 5120
torch.manual_seed(0)
hip_q = get_hip_quant(QuantType.per_1x32)


def H(x):
    q, s = hip_q(x, shuffle=False)
    return q.view(torch.uint8), s[: x.shape[0]].contiguous().view(torch.uint8)


def T(x):
    q, s = dynamic_mxfp4_quant(x)
    return q.view(torch.uint8), s[: x.shape[0], : K // 32].contiguous().view(torch.uint8)


def D(qs):
    return mxfp4_to_bf16(qs[0], qs[1], low_first=True)


x = torch.randn(8192, K, device="cuda") * torch.exp(torch.randn(8192, 1, device="cuda") * 1.5)
x = (x * (1 + 3 * (torch.rand_like(x) < 0.01))).to(torch.bfloat16)
xf = x.float()


def rel(y):
    return ((y.float() - xf).norm() / xf.norm()).item()


for qn, Q in (("H", H), ("T", T)):
    base = Q(x)
    print(f"kernel-quant {qn}: single-quant error {rel(D(base)):.4f}")
    for pn, P in (("H", H), ("T", T)):
        dq = Q(D(P(x)))
        print(f"  pre {pn} -> D -> {qn}: error {rel(D(dq)):.4f}; vs {qn}(x): codes differ "
              f"{(dq[0] != base[0]).float().mean().item():.3%}, scales differ {(dq[1] != base[1]).float().mean().item():.3%}")
