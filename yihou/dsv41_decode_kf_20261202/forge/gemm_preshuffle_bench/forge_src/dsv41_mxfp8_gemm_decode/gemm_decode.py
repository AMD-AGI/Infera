"""Dense MXFP8 (1x32 activation / 32x32 weight ue8m0 block scales) GEMM for the DSv4.1-Flash decode step on gfx950.

entry(xq, xs, w, ws) -> bf16 [M, N]: xq fp8 e4m3 [M, K], xs ue8m0 bytes [M, K/32], w fp8 e4m3 [N, K] (row-major,
not preshuffled), ws ue8m0 bytes [ceil(N/32), K/32]. Shapes (N x K): 1792x5120, 32768x1280, 5120x8192, 4608x5120,
5120x2304; M = 6..240 (decode verify rows). The kernel is aiter's Triton gemm_afp8wfp8 (_gemm_afp8wfp8_kernel) in
this checkout: aiter/ops/triton/gemm/basic/gemm_afp8wfp8.py (host) and
aiter/ops/triton/_triton_kernels/gemm/basic/gemm_afp8wfp8.py (kernel). Editable: this file and those two files.
Listed shapes run the Gluon async-copy ring kernel (_gemm_afp8wfp8_ring_kernel, same files): every scale
loaded before the tile copies or, on listed rows, after the first few copy groups (on listed rows the weight scales as wave-uniform scalar dwords and/or the activation
scales two K steps per 8-byte load), an NBUF-slot LDS ring of direct-to-LDS copies, one commit group per 128-K step; on rows with a K split, a fixed-order fp32 fold by the tile's last
workgroup to arrive.
Listed wq_b row counts between 24 and 240 (and down M 108, 120, 240, gate_up M 240) run the ragged variant (_gemm_afp8wfp8_ragged_ring_kernel): a main
block plus a tail block of rows per workgroup, both MFMA chains fed by one B fragment per step, with the bf16
output exchanged through LDS into 16-byte-per-lane stores.
On plain rows with a fused K split, a block of the partials' size is taken and released before the output is
allocated, so the launcher's fp32 partials reuse one block from call to call instead of fresh memory.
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
    _split_k_partition, gemm_afp8wfp8, gemm_afp8wfp8_ragged_ring, gemm_afp8wfp8_ring)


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
    (5120, 8192): {  # wo_b
        **_rows((72, 108, 120), _plain(128, 64, 256, 3, 4, 3, b_cache=".cs")),
        **_rows((84, 96), _plain(64, 128, 256, 3, 4, 3, b_cache=".cs")),
        **_rows((132, 144, 156), _plain(64, 128, 256, 2, 4, 3)),
        240: _plain(128, 128, 256, 3, 4, 2, b_cache=".cs"),
    },
    (4608, 5120): {  # gate_up
        # M 72-120: one 128-row M-block x 72 N-blocks, K split 3 (216 workgroups), weight streamed (.cs).
        **_rows((72, 84, 96, 108, 120), _plain(128, 64, 256, 3, 4, 3, b_cache=".cs")),
        **_rows((156, 168), _plain(64, 64, 512, 1, 4, 2, group_m=3)),
    },
}

@functools.cache
def _cfg(M, N, K):
    """Config per shape, chosen once per (M, N, K) on the eager first call; the wrapper deep-copies it."""
    row = _ROWS.get((N, K), {}).get(M)
    if row is not None:
        return row
    return _get_config(M, N, K, config_name="GEMM-AFP8WFP8_A32_W32X32")[0]



@functools.cache
def _partials_numel(M, N, K):
    """fp32 elements of the plain launcher's fused split-K partials for this shape (0 when it does not fuse)."""
    c = _cfg(M, N, K)
    if c.get("packed") is not None or not c["FUSED_SPLITK"]:
        return 0
    bm, bn, bk = c["BLOCK_SIZE_M"], c["BLOCK_SIZE_N"], c["BLOCK_SIZE_K"]
    splits = _split_k_partition(K, c["NUM_KSPLIT"], bk)[1]
    if splits < 2:
        return 0
    return -(-M // bm) * -(-N // bn) * splits * bm * bn


# Split-1 buckets served by the Gluon async-copy ring kernel:
# (BM, BN, BK, NBUF, WARPS_M, WARPS_N, MFMA nonK, XOR-swizzled LDS, waves_per_eu[, B_CG[, BS_UNIFORM, AS_PAIR[,
# SPLITS[, SC_ORDER[, A8]]]]]). A8 makes the M-blocks 8 rows (an 8-row A copy into a 16-row block). SC_ORDER s > 0 issues the scale loads after the first s tile-copy groups. B_CG streams the weight tile copies past L2 (.cg). BS_UNIFORM reads the weight scales of the panel as
# wave-uniform dwords; AS_PAIR loads two K steps of activation scales per 8-byte load: both cut the per-lane byte
# loads queued ahead of the first tile copy. SPLITS > 1 splits K into ceil(K steps / SPLITS)-step windows (the last
# shifted back to end at K, its overlap dropped); all splits of a tile run on one XCD and the
# last to arrive sums the fp32 partials in split order (deterministic).
_RING = (64, 32, 128, 5, 4, 1, 16, True, 0)
_RING_ROWS = {
    (5120, 2304): {  # down: paired activation scales on most rows, uniform weight scales on the 32-wide panels
        # M <= 60: 16- or 32-row blocks of 32-wide panels (160-640 workgroups) with half to two thirds of the
        # 18 K steps in flight per workgroup.
        # M12, M24, M192: the scale loads after the first 1, 1, 2 tile-copy groups (SC_ORDER).
        6: (16, 32, 128, 12, 1, 2, 16, True, 0, 0, 1, 1),
        12: (16, 32, 128, 12, 1, 2, 16, True, 0, 0, 1, 1, 1, 1),
        **_rows((18, 30), (16, 32, 128, 9, 1, 2, 16, True, 0, 0, 1, 1)),
        24: (16, 32, 128, 9, 1, 2, 16, True, 0, 0, 1, 1, 1, 1),
        **_rows((36, 42, 48, 60), (32, 32, 128, 9, 2, 1, 16, True, 0, 0, 1, 1)),
        # M 72-96: 32-row M-blocks of 64-wide panels on two-wave (2 x 1) workgroups (3 x 80 = 240 workgroups).
        **_rows((72, 84, 96), (32, 64, 128, 9, 2, 1, 16, True, 0, 1, 1, 1)),
        **_rows((132, 144, 156), (64, 64, 128, 6, 4, 1, 16, True, 0, 0, 0, 1)),
        **_rows((168, 180), (64, 64, 128, 6, 4, 1, 16, True, 0, 1, 0, 1)),
        192: (64, 64, 128, 6, 4, 1, 16, True, 0, 1, 0, 1, 1, 2),
    },
    (4608, 5120): {  # gate_up: three or four 64-row M-blocks x 72 N-blocks, every M-block of a panel on one XCD
        6: (16, 32, 128, 12, 1, 2, 16, True, 0, 1, 1, 1),
        12: (16, 32, 128, 13, 1, 1, 16, True, 0, 1, 1, 1),
        # M 18 and 24: two 16-row M-blocks of 32-wide panels (288 workgroups); the weight copies stay cached (B_CG 0),
        # since the panel's second M-block reads them again from L2.
        18: (16, 32, 128, 9, 1, 2, 16, True, 0, 0, 1, 1),
        24: (16, 32, 128, 12, 1, 2, 16, True, 0, 0, 1, 1),
        # M 30: two 16-row M-blocks of 32-wide panels on one-wave workgroups (288 workgroups, 8 K steps in flight),
        # unswizzled LDS.
        30: (16, 32, 128, 8, 1, 1, 16, False, 0, 0, 1, 1),
        # M 36-60: two 32-row M-blocks of 32-wide panels (288 workgroups, two per CU by LDS); at M 60 one wave
        # covers the 32 rows.
        **_rows((36, 42, 48), (32, 32, 128, 9, 2, 1, 16, True, 0, 0, 1, 1)),
        60: (32, 32, 128, 9, 1, 1, 16, True, 0, 0, 1, 1),
        **_rows((132, 144, 156, 168), (64, 64, 128, 6, 4, 1, 16, True, 0, 0, 1, 1)),
    },
    (1792, 5120): {  # wqkv_a: M <= 48 16-row blocks of 16-wide panels, 12-16 of the 40 K steps in flight per
        # workgroup; a 16-wide panel reads its 32-row weight-scale row as uniform dwords (shared with the neighbour).
        # M 6 and 12: 8-row M-blocks (A8) on the 16-row MFMA tile; at M 12 two per panel (224 workgroups).
        **_rows((6, 12), (16, 16, 128, 16, 1, 1, 16, True, 0, 1, 1, 1, 1, 0, 1)),
        **_rows((18, 24, 30), (16, 16, 128, 16, 1, 1, 16, True, 0, 1, 1, 1)),
        **_rows((42, 48), (16, 16, 128, 12, 1, 1, 16, True, 0, 0, 1, 1)),
        # M 36 and 60: two 32-row M-blocks of 16-wide panels (224 workgroups).
        36: (32, 16, 128, 12, 2, 1, 16, True, 0, 0, 1, 1),
        60: (32, 16, 128, 12, 2, 1, 16, True, 0, 1, 1, 1),
        # M 72, 108, 132, 144 (168-240 overridden below): 32-row M-blocks of 32-wide panels on two-wave workgroups.
        **_rows((72, 108, 132, 144, 168, 180, 192, 240), (32, 32, 128, 9, 2, 1, 16, True, 0, 0, 1, 1)),
        # M 84, 96, 120: 16-row M-blocks of 32-wide panels on one-wave workgroups (336-448 workgroups).
        **_rows((84, 96), (16, 32, 128, 8, 1, 1, 16, True, 0, 0, 1, 1)),
        120: (16, 32, 128, 8, 1, 1, 16, False, 0, 0, 1, 1),
        # M 156: one-wave workgroups on five 32-row M-blocks of 32-wide panels (280 workgroups), a 7-slot ring.
        156: (32, 32, 128, 7, 1, 1, 16, True, 0, 0, 1, 1),
        # M 168-240: one-wave workgroups on 32-row M-blocks of 32-wide panels (336-448 workgroups), a 7- or
        # 6-slot ring (LDS for two or three workgroups per CU).
        **_rows((168, 180), (32, 32, 128, 7, 1, 1, 16, True, 0, 0, 1, 1)),
        **_rows((192, 240), (32, 32, 128, 6, 1, 1, 16, True, 0, 0, 1, 1)),
    },
    (32768, 1280): {  # wq_b: one M-block per 64-wide weight panel (512 workgroups, two per CU by LDS), weight
        # tile copies streamed past L2.
        **_rows((6, 12), (16, 64, 128, 6, 1, 4, 16, True, 0, 1, 1, 1)),
        18: (32, 64, 128, 5, 2, 2, 16, True, 0, 1, 1, 1),
    },
    (5120, 8192): {  # wo_b: three 64-row M-blocks x 80 N-blocks, uniform weight and paired activation scales
        # M <= 12: one 16-row block of 32-wide panels, K split 4 ways (640 workgroups), folded in split order.
        6: (16, 32, 128, 4, 1, 2, 16, True, 0, 1, 1, 1, 4, 0, 1),
        12: (16, 32, 128, 4, 1, 2, 16, True, 0, 1, 1, 1, 4),
        # M 18-60: one 32- or 64-row block of 64-wide panels, K split 3 ways over the 64 K steps (240 workgroups):
        # 22 steps per split, the last split's window shifted back by 2 steps (dropped), weight copies streamed (.cg).
        **_rows((18, 24, 30), (32, 64, 128, 8, 2, 1, 16, True, 0, 1, 1, 1, 3)),
        **_rows((36, 48), (64, 64, 128, 8, 4, 1, 16, True, 0, 1, 1, 1, 3)),
        42: (64, 64, 128, 7, 4, 1, 16, True, 0, 1, 1, 1, 3),
        60: (64, 64, 128, 6, 4, 1, 16, True, 0, 1, 1, 1, 3),
        **_rows((132, 144, 156, 168), (64, 64, 128, 6, 4, 1, 16, True, 0, 0, 1, 1)),
        # M 180: three 64-row M-blocks x 80 N-blocks with the weight copies streamed (.cg).
        180: (64, 64, 128, 6, 4, 1, 16, True, 0, 1, 1, 1),
    },
}


@functools.cache
def _ring_cfg(M, N, K):
    return _RING_ROWS.get((N, K), {}).get(M)


# Ragged-M buckets served by the ragged ring kernel: one workgroup per BN-wide N panel covers a
# BM-row main block plus a BM_T-row tail, sharing each B dot fragment (no padding to the next power of two).
# (BM, BM_T, BN, BK, NBUF, WARPS_M, WARPS_N, B_CG, T_VEC, waves_per_eu, EPI, BS_UNIFORM, AS_PAIR[, PF]); EPI 1
# rounds the accumulators to bf16 and exchanges them through LDS so every lane stores 16 contiguous output bytes;
# BS_UNIFORM and AS_PAIR are the ring kernel's scale-load options; PF 1 reads each step's LDS fragments into
# registers during the previous step (refill issued right after the step's barrier, same copy look-ahead).
_RAGGED_ROWS = {
    (32768, 1280): {  # wq_b
        # M 24-60: a 16- or 32-row main block plus a 16- or 32-row tail per 128-wide panel (256 workgroups).
        **_rows((24, 30), (16, 16, 128, 128, 6, 1, 2, 1, 16, 0, 1, 1, 1)),
        **_rows((36, 42, 48), (32, 16, 128, 128, 4, 2, 2, 1, 16, 0, 1, 1, 1)),
        60: (32, 32, 128, 128, 4, 2, 2, 1, 16, 0, 1, 1, 1),
        **_rows((72, 84, 96), (64, 32, 128, 128, 4, 4, 1, 1, 16, 0, 1, 1, 1)),
        **_rows((108, 120), (64, 64, 128, 128, 4, 4, 1, 1, 16, 0, 1, 1, 1)),
        **_rows((132, 144, 156), (128, 32, 128, 128, 3, 4, 1, 1, 16, 0, 1, 1, 1)),
        **_rows((168, 180, 192), (128, 64, 128, 128, 3, 4, 1, 1, 16, 0, 1, 1, 1)),
        240: (128, 128, 128, 128, 3, 4, 1, 1, 16, 0, 1, 1, 1),
    },
    (5120, 2304): {  # down
        # M 108, 120: a 32-row main block plus a 16-row tail per 64-wide panel (3 x 80 = 240 workgroups, one
        # dispatch round) instead of 64-row blocks of 32-wide panels (320 workgroups).
        **_rows((108, 120), (32, 16, 64, 128, 6, 2, 2, 1, 16, 0, 1, 1, 1)),
        # M 240: 64 + 16 rows (3 x 80 = 240 workgroups) instead of four 64-row M-blocks (320).
        240: (64, 16, 64, 128, 4, 4, 1, 1, 16, 0, 1, 1, 1, 1),
    },
    (4608, 5120): {  # gate_up M 240: 64 + 16 rows (3 x 72 = 216 workgroups) instead of four 64-row M-blocks (288).
        240: (64, 16, 64, 128, 4, 4, 1, 1, 16, 0, 1, 1, 1, 1),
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
    cfg = _cfg(M, N, K)
    y = None
    part = _partials_numel(M, N, K)
    if part:
        # Take the block the fused split-K partials will use before the output: the output then never splits the
        # previous call's freed partials block, and the launcher's partials land on the same block every call.
        hold = torch.empty(part, dtype=torch.float32, device=xq.device)
        y = torch.empty((M, N), dtype=torch.bfloat16, device=xq.device)
        del hold
    return gemm_afp8wfp8(xq, w, xs, ws, dtype=torch.bfloat16, y=y, config=cfg,
                         x_scale_group_size=32, w_scale_group_size=(32, 32), split_k=None)
