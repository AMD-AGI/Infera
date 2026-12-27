"""MXFP4 (per 1x32, E2M1 codes packed two per byte + one E8M0 scale per 32 values) -> bf16, as a Triton kernel.

Candidate B (HANDOFF 13): prefill quantizes MoE activations to MXFP4 before the AgRs all-gather and dequantizes them
right after, so the a4w4 FlyDSL kernel still gets bf16 and quantizes inline (its prequantized path expects sorted and
shuffled scales). mxfp4_to_bf16(q, s, low_first) takes q as (M, K/2) uint8 (or float4_e2m1fn_x2) and s as (>=M, K/32)
uint8 (or float8_e8m0fnu) and returns (M, K) bf16. low_first: the low nibble holds the even element.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _mxfp4_to_bf16_kernel(q_ptr, s_ptr, out_ptr, K, q_stride, s_stride, out_stride,
                          BLOCK_K: tl.constexpr, LOW_FIRST: tl.constexpr):
    row = tl.program_id(0)
    kb = tl.program_id(1)
    byte_off = kb * (BLOCK_K // 2) + tl.arange(0, BLOCK_K // 2)
    b = tl.load(q_ptr + row * q_stride + byte_off, mask=byte_off < K // 2, other=0).to(tl.int32)
    lo = b & 0xF
    hi = (b >> 4) & 0xF
    if LOW_FIRST:
        codes = tl.reshape(tl.join(lo, hi), (BLOCK_K,))
    else:
        codes = tl.reshape(tl.join(hi, lo), (BLOCK_K,))
    mag = codes & 0x7
    # E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6
    v = tl.where(mag < 2, mag.to(tl.float32) * 0.5,
                 tl.where(mag < 4, (mag - 1).to(tl.float32),
                          tl.where(mag == 4, 2.0, tl.where(mag == 5, 3.0, tl.where(mag == 6, 4.0, 6.0)))))
    v = tl.where((codes & 0x8) != 0, -v, v)
    col = kb * BLOCK_K + tl.arange(0, BLOCK_K)
    e = tl.load(s_ptr + row * s_stride + col // 32, mask=col < K, other=127).to(tl.int32)
    scale = tl.exp2((e - 127).to(tl.float32))
    tl.store(out_ptr + row * out_stride + col, (v * scale).to(tl.bfloat16), mask=col < K)


def mxfp4_to_bf16(q: torch.Tensor, s: torch.Tensor, low_first: bool = True, out: torch.Tensor | None = None):
    q8 = q.view(torch.uint8)
    s8 = s.view(torch.uint8)
    M, K = q8.shape[0], q8.shape[1] * 2
    if out is None:
        out = torch.empty((M, K), dtype=torch.bfloat16, device=q.device)
    BLOCK_K = 512
    grid = (M, triton.cdiv(K, BLOCK_K))
    _mxfp4_to_bf16_kernel[grid](q8, s8, out, K, q8.stride(0), s8.stride(0), out.stride(0),
                                BLOCK_K=BLOCK_K, LOW_FIRST=low_first)
    return out
