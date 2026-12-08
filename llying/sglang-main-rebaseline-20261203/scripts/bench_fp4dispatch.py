#!/usr/bin/env python3
"""4-GPU bench of one GLM-5.2 MoE layer's DP gather + MoE + combine: bf16 gather (today's
MAX_LEN decode with SGLANG_HIP_DP_FUSED_PAD_GATHER) vs the packed MXFP4 gather of
patches-fp4dispatch (SGLANG_HIP_DP_ROUTED_MXFP4_GATHER).

Runs inside the sglang container (image aiter + triton, 4 x gfx950). Builds a synthetic
TP4 shard of GLM-5.2's MoE (H 6144, 256 routed + 1 fused shared expert, inter 2048 / 4,
random MXFP4 weights preshuffled as Quark's process_weights_after_loading does) and a
GLM-style router (bf16 gate GEMM, sigmoid + bias, top-8 renormalized x 2.5, shared slot
256 appended). Per rank and per token count T (rows per rank, all ranks MAX_LEN-padded
to T; odd ranks carry 3 pad rows):

  old : stage local bf16 rows (pad rows zeroed) into the aiter AG pool -> all_gather_reg
        -> route the 4T rows -> fused_moe(bf16) -> aiter reduce-scatter
  new : route the T local rows -> MXFP4 quant + ids / weights into the pool (stage_rows)
        -> one all_gather_reg -> unpack_rows (fp4 or dequantized bf16, per aiter's own
        config lookup) -> fused_moe -> aiter reduce-scatter

Prints per T: CUDA-graph replay time of both pipelines and their pieces (us), the mode,
top-k id mismatches of local vs gathered routing, and max|diff| of the real output rows
(old vs new, and old vs old re-run as the atomic-accumulation noise floor). The kernels
come from routed_mxfp4_gather.py, loaded by path (--module).

  python3 bench_fp4dispatch.py --module /fp4d/routed_mxfp4_gather.py [--tokens 16,56,64]
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import socket
import sys
import traceback

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import triton
import triton.language as tl

H, INTER_TP, N_ROUTED, TOPK, RSF = 6144, 512, 256, 8, 2.5
E = N_ROUTED + 1  # fused shared expert = slot 256
MOE_LAYERS = 75  # GLM-5.2: 78 layers, first 3 dense


def log(rank, msg):
    if rank == 0:
        print(msg, flush=True)


@triton.jit
def _copy_rows_zero_pad_kernel(src_ptr, dst_ptr, n_real_ptr, HIDDEN: tl.constexpr, BLOCK: tl.constexpr):
    # == sglang dp_attention._copy_rows_zero_pad_kernel (SGLANG_HIP_DP_FUSED_PAD_GATHER)
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < HIDDEN
    if row < tl.load(n_real_ptr):
        v = tl.load(src_ptr + row * HIDDEN + offs, mask=mask)
    else:
        v = tl.zeros([BLOCK], dtype=dst_ptr.dtype.element_ty)
    tl.store(dst_ptr + row * HIDDEN + offs, v, mask=mask)


def load_module(path):
    spec = importlib.util.spec_from_file_location("routed_mxfp4_gather", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Layer:
    """Synthetic TP shard of one GLM-5.2 MoE layer (same seed for the router on every
    rank, per-rank expert shards)."""

    def __init__(self, rank, dev):
        from aiter.ops.shuffle import shuffle_weight
        from aiter.utility.fp4_utils import e8m0_shuffle

        g = torch.Generator(device=dev).manual_seed(1234)
        self.wg = (torch.randn(N_ROUTED, H, generator=g, device=dev) * H**-0.5).to(torch.bfloat16)
        self.bias = torch.randn(N_ROUTED, generator=g, device=dev) * 0.01
        g.manual_seed(1000 + rank)

        def fp4(*shape):
            return torch.randint(0, 256, shape, generator=g, device=dev, dtype=torch.uint8)

        def scale(e, n, k):
            s = torch.randint(117, 122, (e * n, k), generator=g, device=dev, dtype=torch.uint8)
            return e8m0_shuffle(s).view(e, n, -1)

        w13 = shuffle_weight(fp4(E, 2 * INTER_TP, H // 2), (16, 16))
        w2 = shuffle_weight(fp4(E, H, INTER_TP // 2), (16, 16))
        self.w13 = w13.view(torch.float4_e2m1fn_x2)
        self.w2 = w2.view(torch.float4_e2m1fn_x2)
        self.w13.is_shuffled = True
        self.w2.is_shuffled = True
        self.s13 = scale(E, 2 * INTER_TP, H // 32)
        self.s2 = scale(E, H, INTER_TP // 32)
        try:
            from aiter.tuned_gemm import tgemm

            self.mm = lambda x: tgemm.mm(x, self.wg, otype=torch.bfloat16)
        except Exception:
            self.mm = lambda x: x @ self.wg.t()

    def route(self, x):
        logits = self.mm(x).float()
        scores = torch.sigmoid(logits)
        idx = (scores + self.bias).topk(TOPK, dim=-1).indices
        w = scores.gather(1, idx)
        w = w / w.sum(-1, keepdim=True) * RSF
        m = x.shape[0]
        ids = torch.cat([idx.to(torch.int32), torch.full((m, 1), N_ROUTED, dtype=torch.int32, device=x.device)], 1)
        w = torch.cat([w, torch.ones((m, 1), dtype=torch.float32, device=x.device)], 1)
        return ids.contiguous(), w.contiguous()

    def moe(self, hidden, ids, w, a1_scale=None):
        from aiter import ActivationType, QuantType
        from aiter.fused_moe import fused_moe
        from aiter.ops.flydsl.moe_common import GateMode

        extra = {"dtype": torch.bfloat16} if a1_scale is not None else {}
        return fused_moe(
            hidden, self.w13, self.w2, w, ids,
            quant_type=QuantType.per_1x32, activation=ActivationType.Silu,
            w1_scale=self.s13, w2_scale=self.s2, a1_scale=a1_scale, a2_scale=None,
            bias1=None, bias2=None, expert_mask=None, doweight_stage1=False,
            hidden_pad=0, intermediate_pad=0, gate_mode=GateMode.SEPARATED.value,
            moe_sorting_dispatch_policy=0, **extra,
        )


def graph_time(fn, rank, iters, warm=3):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warm):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    torch.cuda.synchronize()
    dist.barrier()
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(iters):
        graph.replay()
    b.record()
    torch.cuda.synchronize()
    t = torch.tensor([a.elapsed_time(b) * 1000.0 / iters], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)  # slowest rank
    graph.replay()
    torch.cuda.synchronize()
    return t.item(), out, graph


def run_rank(rank, world, port, args):
    dev = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    gloo = dist.new_group(backend="gloo")
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

    ca = CustomAllreduce(gloo, dev)
    assert not ca.disabled, "aiter custom all-reduce disabled"
    pool = ca._pool["input"].tensor
    try:
        from sglang.kernels.ops.moe.moe_sorting_small import apply_aiter_small_moe_sort_patch

        apply_aiter_small_moe_sort_patch()  # as AiterRunnerCore does
    except Exception as e:
        log(rank, f"(small-M sort patch not applied: {e})")
    mod = load_module(args.module)
    layer = Layer(rank, dev)
    fails = 0
    log(rank, f"world {world}, H {H}, E {E} (256 + shared), top-k {TOPK}+1, inter/rank {INTER_TP}")
    hdr = "T/rank  M   mode  old_us  new_us  saved  x75/step | ag_old ag_new route_g route_l stage unpack moe_bf16 moe_new | ids_mis diff_new diff_noise"
    log(rank, hdr)
    for T in [int(t) for t in args.tokens.split(",")]:
        M = T * world
        n_real = T - (3 if rank % 2 and T > 3 else 0)
        n_real_t = torch.tensor(n_real, dtype=torch.int32, device=dev)
        g = torch.Generator(device=dev).manual_seed(77 + rank * 1000 + T)
        x = torch.randn(T, H, generator=g, device=dev).to(torch.bfloat16)
        x[n_real:] = float("nan")  # stale pad rows must not leak
        lay = mod.layout(T, H, TOPK + 1)
        takes_fp4 = mod.aiter_moe_takes_fp4(M, layer.w13, layer.w2, TOPK + 1)
        g_hidden = torch.empty(M, H, dtype=torch.bfloat16, device=dev)
        packed = torch.empty(world * lay.chunk // 2, dtype=torch.bfloat16, device=dev)
        blk = 1024

        def ag_old():
            staged = pool[: T * H * 2].view(torch.bfloat16).view(T, H)
            _copy_rows_zero_pad_kernel[(T, triton.cdiv(H, blk))](x, staged, n_real_t, HIDDEN=H, BLOCK=blk)
            ca.all_gather_reg(staged, out=g_hidden, dim=0)
            return g_hidden

        def rs(out):
            local = torch.empty(T, H, dtype=torch.bfloat16, device=dev)
            ca.reduce_scatter(out, local, 0, registered=False)
            return local

        def old():
            gh = ag_old()
            ids, w = layer.route(gh)
            return rs(layer.moe(gh, ids, w)), ids

        def ag_new(ids, w):
            staged = pool[: lay.chunk].view(torch.bfloat16)
            mod.stage_rows(x, ids, w, n_real_t, staged.view(torch.uint8), lay)
            ca.all_gather_reg(staged, out=packed, dim=0)
            return packed

        def new(dequant):
            ids, w = layer.route(x)
            p = ag_new(ids, w)
            hq, sc, gi, gw = mod.unpack_rows(p.view(torch.uint8), world, lay, dequant)
            return rs(layer.moe(hq, gi, gw, sc)), gi

        try:
            it = args.iters
            t_old, (o_old, ids_old), _g1 = graph_time(old, rank, it)
            o_old = o_old.clone(); ids_old = ids_old.clone()
            _, (o_old2, _), _g2 = graph_time(old, rank, 3)
            o_old2 = o_old2.clone()
            t_new, (o_new, ids_new), _g3 = graph_time(lambda: new(not takes_fp4), rank, it)
            o_new = o_new.clone(); ids_new = ids_new.clone()
            t_bf, (o_bf, _), _g4 = graph_time(lambda: new(True), rank, it)
            o_bf = o_bf.clone()
            # pieces
            t_ago, _, _ = graph_time(ag_old, rank, it)
            ids_l, w_l = layer.route(x)
            t_agn, _, _ = graph_time(lambda: ag_new(ids_l, w_l), rank, it)
            t_rg, _, _ = graph_time(lambda: layer.route(g_hidden), rank, it)
            t_rl, _, _ = graph_time(lambda: layer.route(x), rank, it)
            t_st, _, _ = graph_time(lambda: mod.stage_rows(x, ids_l, w_l, n_real_t, pool[: lay.chunk], lay), rank, it)
            ag_new(ids_l, w_l)
            torch.cuda.synchronize()
            t_up, unp, _ = graph_time(lambda: mod.unpack_rows(packed.view(torch.uint8), world, lay, not takes_fp4), rank, it)
            ids_g, w_g = layer.route(ag_old())
            t_mb, _, _ = graph_time(lambda: layer.moe(g_hidden, ids_g, w_g), rank, it)
            t_mn, _, _ = graph_time(lambda: layer.moe(unp[0], unp[2], unp[3], unp[1]), rank, it)
        except Exception:
            traceback.print_exc()
            fails += 1
            continue
        # correctness on real rows (this rank's local output rows < n_real)
        d_new = (o_new[:n_real].float() - o_old[:n_real].float()).abs().max()
        d_bf = (o_bf[:n_real].float() - o_old[:n_real].float()).abs().max()
        d_noise = (o_old2[:n_real].float() - o_old[:n_real].float()).abs().max()
        real = torch.zeros(M, dtype=torch.bool, device=dev)
        n_all = [torch.zeros(1, dtype=torch.int64, device=dev) for _ in range(world)]
        dist.all_gather(n_all, torch.tensor([n_real], device=dev))
        for r in range(world):
            real[r * T : r * T + int(n_all[r].item())] = True
        mis = (ids_old.sort(1).values != ids_new.sort(1).values).any(1) & real
        stats = torch.stack([d_new, d_bf, d_noise, mis.sum().float()])
        dist.all_reduce(stats, op=dist.ReduceOp.MAX)
        nan = torch.tensor([float(torch.isnan(o_new[:n_real]).any() or torch.isnan(o_old[:n_real]).any())], device=dev)
        dist.all_reduce(nan, op=dist.ReduceOp.MAX)
        saved = t_old - t_new
        mode = "fp4" if takes_fp4 else "bf16"
        log(rank, f"{T:6d} {M:4d} {mode:>5} {t_old:7.1f} {t_new:7.1f} {saved:6.1f} {saved * MOE_LAYERS / 1000:7.2f}ms |"
            f" {t_ago:6.1f} {t_agn:6.1f} {t_rg:7.1f} {t_rl:7.1f} {t_st:5.1f} {t_up:6.1f} {t_mb:8.1f} {t_mn:7.1f} |"
            f" {int(stats[3])} {stats[0]:.3g} {stats[2]:.3g}")
        log(rank, f"        new forced-bf16: {t_bf:.1f} us, max|diff| {stats[1]:.3g}; NaN in real rows: {bool(nan.item())}")
        tol = max(4 * float(stats[2]), 1e-6)
        if nan.item() or stats[3] > 0.01 * M or float(stats[0]) > max(tol, 0.05 * float(o_old[:n_real].float().abs().max())):
            log(rank, f"        FAIL at T={T}: diff {float(stats[0]):.3g} vs noise {float(stats[2]):.3g}, id mismatches {int(stats[3])}")
            fails += 1
    dist.barrier()
    dist.destroy_process_group()
    return fails


def _entry(rank, world, port, args, ret):
    try:
        ret[rank] = run_rank(rank, world, port, args)
    except Exception:
        traceback.print_exc()
        ret[rank] = 99


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", default="/fp4d/routed_mxfp4_gather.py")
    ap.add_argument("--tokens", default="16,56,64")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--world", type=int, default=4)
    args = ap.parse_args()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ret = mp.Manager().dict()
    mp.spawn(_entry, args=(args.world, port, args, ret), nprocs=args.world, join=True)
    rc = max(ret.values()) if ret else 99
    print("RESULT", "PASS" if rc == 0 else f"FAIL ({rc})", flush=True)
    return 1 if rc else 0


if __name__ == "__main__":
    os.environ.setdefault("NCCL_DEBUG", "WARN")
    sys.exit(main())
