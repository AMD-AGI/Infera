"""PROTECTED baseline: the production call of the D engine (sglang mxfp8_aiter_gfx95.aiter_mxfp8_blockscaled_linear
-> aiter.gemm_a8w8_blockscale), installed image packages (aiter 581579ab)."""
import torch
from aiter import gemm_a8w8_blockscale


def entry(xq, xs, w, ws):
    return gemm_a8w8_blockscale(xq, w, xs, ws, dtype=torch.bfloat16, isBpreshuffled=False)
