"""Dense MXFP8 (1x32 activation / 32x32 weight ue8m0 block scales) GEMM for the DSv4.1-Flash decode step on gfx950.

entry(xq, xs, w, ws) -> bf16 [M, N]: xq fp8 e4m3 [M, K], xs ue8m0 bytes [M, K/32], w fp8 e4m3 [N, K] (row-major,
not preshuffled), ws ue8m0 bytes [ceil(N/32), K/32]. Shapes (N x K): 1792x5120, 32768x1280, 5120x8192, 4608x5120,
5120x2304; M = 6..240 (decode verify rows). The kernel is aiter's Triton gemm_afp8wfp8 (_gemm_afp8wfp8_kernel) in
this checkout: aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py (host) and
aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py (kernel). Editable: this file and those two files.
Listed split-1 shapes run the Gluon async-copy ring kernel (_gemm_afp8wfp8_ring_kernel, same files): every scale
loaded before the tile copies, an NBUF-slot LDS ring of direct-to-LDS copies, one commit group per 128-K step.
Listed wq_b row counts between 120 and 240 run the ragged variant (_gemm_afp8wfp8_ragged_ring_kernel): a main
block plus a tail block of rows per workgroup, both MFMA chains fed by one B fragment per step, with the bf16
output exchanged through LDS into 16-byte-per-lane stores.
Contract: same inputs, bf16 output of the dequantized product; dispatch by shape belongs here.
"""
import importlib
import importlib.abc
import importlib.util
import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parent


def _install_checkout_modules(names):
    """Resolve the editable kernel modules from this checkout (not the image's site-packages)."""
    hit = [m for m in names if m in sys.modules]
    if hit:
        raise RuntimeError(f"editable modules imported before the entry: {hit}")

    class _CheckoutModules(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name not in names:
                return None
            return importlib.util.spec_from_file_location(name, _ROOT.joinpath(*name.split(".")).with_suffix(".py"))

    sys.meta_path.insert(0, _CheckoutModules())
    for m in names:
        importlib.import_module(m)
        if not pathlib.Path(sys.modules[m].__file__).resolve().is_relative_to(_ROOT):
            raise RuntimeError(f"{m} resolved to {sys.modules[m].__file__}, not the checkout {_ROOT}")


_install_checkout_modules((
    "aiter.ops.triton._triton_kernels.gemm.basic.gemm_afp8wfp8",
    "aiter.ops.triton.gemm.basic.gemm_afp8wfp8",
))

import functools  # noqa: E402

import torch  # noqa: E402
from aiter.ops.triton._triton_kernels.gemm.basic.gemm_afp8wfp8 import _get_config  # noqa: E402
from aiter.ops.triton.gemm.basic.gemm_afp8wfp8 import (  # noqa: E402
    gemm_afp8wfp8, gemm_afp8wfp8_ragged_ring, gemm_afp8wfp8_ring)


def _plain(BM, BN, BK, split, warps=4, stages=2, group_m=1, b_cache=None):
    """A full plain-kernel config (no packed path); split-K > 1 folds in the GEMM launch.

    group_m > 1 (split 1) orders the M-blocks of one weight panel next to each other in the grid.
    b_cache is the cache modifier of the weight (B) tile and scale loads (".cs": streaming, read-once weight).
    """
    return {"BLOCK_SIZE_M": BM, "BLOCK_SIZE_N": BN, "BLOCK_SIZE_K": BK, "num_warps": warps,
            "num_stages": stages, "waves_per_eu": 0, "matrix_instr_nonkdim": 16, "cache_modifier": b_cache,
            "NUM_KSPLIT": split, "N_FIRST": False, "REDUCE_BLOCK_SIZE_M": 32, "REDUCE_BLOCK_SIZE_N": 32,
            "FUSED_SPLITK": split > 1, "GROUP_SIZE_M": group_m}


def _rows(ms, cfg):
    return {m: cfg for m in ms}


# Per-(N, K) and per-M dispatch rows; any (N, K, M) not listed takes aiter's tuned JSON row.
_ROWS = {
    (5120, 2304): {  # down
        **_rows((6, 12), _plain(16, 64, 256, 3, 4, 3)),
        **_rows((18, 24, 30), _plain(32, 32, 512, 1, 4, 3)),
        **_rows((72, 84, 96), _plain(32, 32, 512, 1, 4, 2)),
        **_rows((108, 120), _plain(128, 32, 256, 1, 8, 3)),
    },
    (32768, 1280): {  # wq_b
        6: _plain(16, 64, 256, 1, 4, 2),
    },
    (5120, 8192): {  # wo_b
        **_rows((72, 108), _plain(128, 64, 256, 3, 4, 3, b_cache=".cs")),
        **_rows((84, 96), _plain(64, 128, 256, 3, 4, 3, b_cache=".cs")),
        120: _plain(64, 128, 256, 3, 4, 3),
        **_rows((132, 144, 156), _plain(64, 128, 256, 2, 4, 3)),
        240: _plain(128, 128, 256, 3, 4, 2),
    },
    (4608, 5120): {  # gate_up
        **_rows((72, 84, 96), _plain(32, 64, 256, 2, 4, 2)),
        **_rows((156, 168), _plain(64, 64, 512, 1, 4, 2, group_m=3)),
    },
    (1792, 5120): {  # wqkv_a
        **_rows((72, 108, 120), _plain(64, 32, 512, 2, 4, 3)),
        144: _plain(32, 64, 256, 3, 4, 3),
        **_rows((132, 156, 168, 180, 192), _plain(64, 32, 256, 3, 4, 2)),
    },
}

@functools.cache
def _cfg(M, N, K):
    """Config per shape, chosen once per (M, N, K) on the eager first call; the wrapper deep-copies it."""
    row = _ROWS.get((N, K), {}).get(M)
    if row is not None:
        return row
    return _get_config(M, N, K, config_name="GEMM-AFP8WFP8_A32_W32X32")[0]


# Split-1 buckets served by the Gluon async-copy ring kernel:
# (BM, BN, BK, NBUF, WARPS_M, WARPS_N, MFMA nonK, XOR-swizzled LDS, waves_per_eu[, B_CG]).
_RING = (64, 32, 128, 5, 4, 1, 16, True, 0)
_RING_ROWS = {
    (5120, 2304): {  # down
        **_rows((72, 84, 96), (64, 64, 128, 6, 4, 1, 16, True, 0)),
        **_rows((108, 120), _RING),
        **_rows((132, 144, 156), (64, 64, 128, 6, 4, 1, 16, True, 0)),
        **_rows((168, 180, 192), (64, 64, 128, 5, 4, 1, 16, True, 0)),
        240: (64, 64, 128, 4, 4, 1, 16, True, 0),
    },
    (32768, 1280): {  # wq_b: B tile copies with the .cg hint (trailing 1 = B_CG)
        **_rows((72, 84, 96, 108), (128, 128, 128, 4, 4, 1, 16, True, 0, 1)),
    },
    (4608, 5120): {  # gate_up: three 64-row M-blocks x 72 N-blocks, every M-block of a panel on one XCD
        132: (64, 64, 128, 6, 4, 1, 16, True, 0),
        144: (64, 64, 128, 5, 4, 1, 16, True, 0),
    },
}


@functools.cache
def _ring_cfg(M, N, K):
    return _RING_ROWS.get((N, K), {}).get(M)


# Ragged-M buckets served by the ragged ring kernel: one workgroup per 128-wide N panel covers a
# 128-row main block plus a BM_T-row tail, sharing each B dot fragment (no padding to 256 rows).
# (BM, BM_T, BN, BK, NBUF, WARPS_M, WARPS_N, B_CG, T_VEC, waves_per_eu, EPI); EPI 1 rounds the accumulators
# to bf16 and exchanges them through LDS so every lane stores 16 contiguous output bytes.
_RAGGED_ROWS = {
    (32768, 1280): {  # wq_b
        120: (64, 64, 128, 128, 4, 4, 1, 1, 16, 0, 1),
        **_rows((132, 144, 156), (128, 32, 128, 128, 3, 4, 1, 1, 16, 0, 1)),
        **_rows((168, 180, 192), (128, 64, 128, 128, 3, 4, 1, 1, 16, 0, 1)),
        240: (128, 128, 128, 128, 3, 4, 1, 1, 16, 0, 1),
    },
}


@functools.cache
def _ragged_cfg(M, N, K):
    return _RAGGED_ROWS.get((N, K), {}).get(M)


def entry(xq, xs, w, ws):
    M, K = xq.shape
    N = w.shape[0]
    fp8 = (xq.dtype == torch.float8_e4m3fn and w.dtype == torch.float8_e4m3fn and xq.is_contiguous()
           and w.is_contiguous() and xs.is_contiguous() and ws.is_contiguous())
    rag = _ragged_cfg(M, N, K)
    if rag is not None and fp8:
        return gemm_afp8wfp8_ragged_ring(xq, w, xs, ws, rag)
    ring = _ring_cfg(M, N, K)
    if (ring is not None and xq.dtype == torch.float8_e4m3fn and w.dtype == torch.float8_e4m3fn
            and xq.is_contiguous() and w.is_contiguous() and xs.is_contiguous() and ws.is_contiguous()):
        return gemm_afp8wfp8_ring(xq, w, xs, ws, ring)
    return gemm_afp8wfp8(xq, w, xs, ws, dtype=torch.bfloat16, y=None, config=_cfg(M, N, K),
                         x_scale_group_size=32, w_scale_group_size=(32, 32), split_k=None)
