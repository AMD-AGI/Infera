#!/usr/bin/env python3
"""Decode MoE comm/compute overlap options, measured inside captured graphs on the real kernels (2 ranks, torchrun).

Setup as d_fp8_dispatch_test.py: real vLLM DP2 state (AgRsAll2AllManager, DP-group PyNccl), d_fp8_dispatch (MXFP8
all-gather consumed by the experts) and fp8_combine_g (FP8 send/recv combine) patched in, DSV4.1 decode experts (384 x
hidden 5120 x inter 1152, topk 6, a8w4 MXFP4 weights in vLLM's shuffled layout, through rocm_aiter_fused_experts ->
aiter FlyDSL stage1/stage2), shared expert as bf16 GEMMs on a high-priority aux stream (as vLLM + aux_prio).
Every variant is a LAYERS-layer step captured into one torch.cuda.CUDAGraph and timed over replays:
  base      : [aux: shared expert] quant+AG -> experts -> FP8 combine -> join (= today's decode layer)
  nocomm    : same compute, AG replaced by a local copy, combine by a local add (compute floor; base - nocomm =
              exposed comm)
  tok2      : token chunks K=2 (p_moe_chunk2 order: both AGs on a comm stream, E1 | C1 overlaps E2)
  exph      : expert halves via aiter expert_mask (experts [0,192) then [192,384)); combine of half A overlaps
              half B's experts, combine of half B exposed (each combine moves full rows)
  colK      : GEMM2 split by OUTPUT COLUMNS into K parts (each part reads 1/K of w2 -> weights read once); the FP8
              combine of part k (on a comm stream) overlaps GEMM2 of part k+1. Hooked via aiter's _stage2_override.
  colKk     : colK, but the main stream issues GEMM2 part k+1 only after part k's quant (the RCCL kernel is then next
              in the comm queue and gets CUs before the GEMM fills the GPU)
  sdmaK     : colK with a copy-engine transport instead of RCCL: CUDA-IPC receive buffers + flags, hipMemcpyAsync on
              a side stream (SDMA, no CUs), 1-workgroup sys-scope spin + dequant_add on the main stream (K=1: no split)
  sdmaDK    : sdmaK plus the MXFP8 dispatch all-gather through the copy engines into static gathered buffers
Plus experts-only timings (moe at 2n vs 2 x moe at n, halves, column split without comm) to show the weight traffic,
and correctness of the column split vs base (rel diff vs atomics run-to-run noise).
Env: SIZES="1500,2000", LAYERS=43, TIME_REPLAYS=50, COLS="2,4", SHEXP=1, VARIANTS (default all), EAGER=1 (also
time the same steps without graphs).
"""
import os
import sys
import time
import types

H, E, TOPK = 5120, 384, 6
INTER = int(os.environ.get("INTER", "1152"))
SHI = int(os.environ.get("SHEXP_INTER", "1152"))
SIZES = [int(s) for s in os.environ.get("SIZES", "1500,2000").split(",")]
LAYERS = int(os.environ.get("LAYERS", "43"))
TIME_REPLAYS = int(os.environ.get("TIME_REPLAYS", "50"))
COLS = [int(s) for s in os.environ.get("COLS", "2,4").split(",") if s]
SHEXP = os.environ.get("SHEXP", "1") == "1"
VARIANTS = os.environ.get("VARIANTS", "")
EAGER = os.environ.get("EAGER", "0") == "1"
PACK = os.environ.get("PACK", "0") == "1"
VERIFY_REPLAYS = int(os.environ.get("VERIFY_REPLAYS", "200"))
PROFILE = os.environ.get("PROFILE", "")  # directory for eager chrome traces (then no graph timing)

os.environ["VPD_D_FP8_DISPATCH"] = "1"
os.environ["VPD_FP8_COMBINE_G"] = "1"
os.environ.pop("VPD_P_FP4_DISPATCH", None)
os.environ.pop("VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4", None)
os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
os.environ.setdefault("VLLM_ROCM_USE_AITER_MOE", "1")
os.environ["AITER_BF16_FP8_MOE_BOUND"] = "0"
sys.path.insert(0, "/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/instr")
import d_fp8_dispatch  # noqa: E402
import fp8_combine_g  # noqa: E402

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

OV = {"on": False}
SD_LAST = {}


def init_vllm(rank, local):
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel

    pc = ParallelConfig(data_parallel_size=2, distributed_executor_backend="external_launcher",
                        all2all_backend="allgather_reducescatter")
    cm = set_current_vllm_config(VllmConfig(parallel_config=pc))
    cm.__enter__()
    init_distributed_environment(world_size=2, rank=rank, distributed_init_method="env://", local_rank=local,
                                 backend="nccl")
    initialize_model_parallel(1, 1)
    return cm


def ctx_for(sizes):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.forward_context import DPMetadata

    md = DPMetadata(torch.tensor(sizes, dtype=torch.int32))
    md.local_sizes = list(sizes)
    return types.SimpleNamespace(dp_metadata=md, cudagraph_runtime_mode=CUDAGraphMode.NONE, batch_descriptor=None)


def rel_err(a, ref):
    return ((a.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30)).item()


def acts(n, gen, dev):
    x = torch.randn(n, H, generator=gen, device=dev) * torch.exp(torch.randn(n, 1, generator=gen, device=dev))
    return x.to(torch.bfloat16)


def main():
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    free0, tot = torch.cuda.mem_get_info()
    print(f"rank {rank}: device free {free0 / 2**30:.1f} / {tot / 2**30:.1f} GiB", flush=True)
    assert free0 > 100 * 2**30, "GPU looks busy"
    cm = init_vllm(rank, local)
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.distributed import get_dp_group, get_ep_group
    from vllm.distributed.parallel_state import graph_capture
    from vllm.forward_context import get_forward_context, override_forward_context
    from vllm.model_executor.layers.fused_moe import modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts import rocm_aiter_moe as ram
    from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep as nde

    rocm_aiter_ops.register_ops_once()
    import aiter.fused_moe as afm
    from aiter.ops.shuffle import shuffle_scale, shuffle_weight

    mgr = get_ep_group().device_communicator.all2all_manager
    dpg = get_dp_group()
    pyn = dpg.device_communicator.pynccl_comm
    print(f"rank {rank}: all2all {type(mgr).__name__}, DEBUG_HIP_GRAPH_CLASSIC_PATH="
          f"{os.environ.get('DEBUG_HIP_GRAPH_CLASSIC_PATH')}", flush=True)

    # ---------------- experts ----------------
    gen = torch.Generator(device=dev).manual_seed(1234)
    fp4, e8m0 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
    w13 = torch.randint(0, 256, (E, 2 * INTER, H // 2), generator=gen, device=dev, dtype=torch.uint8)
    s13 = torch.randint(118, 123, (E, 2 * INTER, H // 32), generator=gen, device=dev, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E, H, INTER // 2), generator=gen, device=dev, dtype=torch.uint8)
    s2 = torch.randint(118, 123, (E, H, INTER // 32), generator=gen, device=dev, dtype=torch.uint8)
    w13s = shuffle_weight(w13.view(fp4), is_guinterleave=True, gate_up=True).view(fp4)
    w2s = shuffle_weight(w2.view(fp4), is_guinterleave=True, gate_up=False).view(fp4)
    w13s.is_shuffled = True
    w2s.is_shuffled = True
    s13s = shuffle_scale(s13.view(e8m0).reshape(-1, H // 32), E, True, True)
    s2s = shuffle_scale(s2.view(e8m0).reshape(-1, INTER // 32), E, True, False)

    # column parts of w2 / its scale: sliced from the SHUFFLED tensors (what a runtime patch would do) and checked
    # bytewise against shuffling the raw column slice
    W2P, S2P = {}, {}
    for K in sorted(set([1] + COLS)):
        hk = H // K
        wp, sp = [], []
        for k in range(K):
            a = w2s.view(torch.uint8).view(E, H, -1)[:, k * hk:(k + 1) * hk].contiguous().view(fp4)
            b = s2s.view(torch.uint8).view(E, H, -1)[:, k * hk:(k + 1) * hk].contiguous()
            ra = shuffle_weight(w2[:, k * hk:(k + 1) * hk].contiguous().view(fp4), is_guinterleave=True,
                                gate_up=False).view(torch.uint8)
            rb = shuffle_scale(s2[:, k * hk:(k + 1) * hk].contiguous().view(e8m0).reshape(-1, INTER // 32), E, True,
                               False).view(torch.uint8).view(E, hk, -1)
            assert torch.equal(a.view(torch.uint8), ra), f"w2 column slice of shuffled != shuffled slice (K={K})"
            assert torch.equal(b, rb), f"w2 scale column slice of shuffled != shuffled slice (K={K})"
            a.is_shuffled = True
            wp.append(a)
            sp.append(b.view(-1, b.shape[-1]).view(e8m0))
        W2P[K], S2P[K] = wp, sp
    print(f"rank {rank}: w2 column slices of the shuffled layout == shuffled column slices for K in {COLS}", flush=True)
    # expert halves (contiguous along E; scales are per-expert blocks)
    half = E // 2
    w13h = [w13s.view(torch.uint8)[:half].view(fp4), w13s.view(torch.uint8)[half:].view(fp4)]
    w2h = [w2s.view(torch.uint8)[:half].view(fp4), w2s.view(torch.uint8)[half:].view(fp4)]
    for t in w13h + w2h:
        t.is_shuffled = True
    s13r = s13s.view(torch.uint8).view(E, -1, s13s.shape[-1])
    s2r = s2s.view(torch.uint8).view(E, -1, s2s.shape[-1])
    s13h = [s13r[:half].reshape(-1, s13s.shape[-1]).view(e8m0), s13r[half:].reshape(-1, s13s.shape[-1]).view(e8m0)]
    s2h = [s2r[:half].reshape(-1, s2s.shape[-1]).view(e8m0), s2r[half:].reshape(-1, s2s.shape[-1]).view(e8m0)]
    # vLLM's AITER expert_mask convention (expert_map_manager): global_E + 1 entries, the last one 0
    masks = [torch.zeros(E + 1, dtype=torch.int32, device=dev), torch.zeros(E + 1, dtype=torch.int32, device=dev)]
    masks[0][:half] = 1
    masks[1][half:E] = 1
    del w13, w2, s13, s2
    torch.cuda.empty_cache()

    mc = types.SimpleNamespace(
        hidden_dim_unpadded=H, intermediate_size_per_partition=INTER, intermediate_size_per_partition_unpadded=INTER,
        intermediate_pad=None, tp_size=1, swiglu_limit=10.0, activation_situ_beta=None,
        activation_situ_linear_beta=None, use_mxfp4_w4a4_dsv4=False, activation=MoEActivation.SILU,
        use_mori_epv1_kernels=False)

    def qc_for(s1, s2_):
        return types.SimpleNamespace(use_mxfp4_w4a4=False, use_mxfp4_w4a16=True, w1_scale=s1, w2_scale=s2_,
                                     a1_scale=None, a2_scale=None, w1_bias=None, w2_bias=None, quant_dtype=None,
                                     is_scale_swizzled=False, a1_gscale=None, use_nvfp4_w4a4=False)

    qc = qc_for(s13s, s2s)
    qch = [qc_for(s13h[i], s2h[i]) for i in range(2)]
    extra = ram.mxfp4_w4a16_extra_kwargs(qc, mc)
    pol = rocm_aiter_ops.get_moe_dispatch_policy()

    def moe(x, scale, tw, tid, w1=w13s, w2_=w2s, q=qc, mask=None):
        return ram.rocm_aiter_fused_experts(
            hidden_states=x, w1=w1, w2=w2_, topk_weights=tw, topk_ids=tid, moe_config=mc,
            quant_type=ram.AiterQuantType.BLOCK_1X32, activation=MoEActivation.SILU, quant_config=q, a1q_scale=scale,
            output_dtype=torch.bfloat16, moe_sorting_dispatch_policy=pol, expert_mask=mask, **extra)

    fe = object.__new__(ram.AiterMxfp4Experts)
    fe.__dict__.update(quant_config=qc, moe_config=mc)
    pf = nde.MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=2)
    fake_mk = types.SimpleNamespace(prepare_finalize=pf, fused_experts=fe)

    def disp_fp8(x, tw, tid):
        a1q, a1s, _, ids, wts = mk.FusedMoEKernelModularImpl._prepare(fake_mk, x, tw, tid, E, None, False)
        return a1q, a1s, ids, wts

    # ---------------- comm pieces ----------------
    quant_kernel, dequant_add_kernel = fp8_combine_g._kernels()
    G, GPB = 128, 8
    lo_p, hi_p = torch.cuda.Stream.priority_range()
    comm = torch.cuda.Stream(device=dev, priority=hi_p)
    aux = torch.cuda.Stream(device=dev, priority=hi_p)
    r, p = dpg.rank_in_group, 1 - dpg.rank_in_group

    def comb_part(y, out, n, kick=None):
        """FP8 combine of a [2n, hk] partial (rank-major rows) into out [n, hk] (any row stride) = fp8_combine_g.
        kick: list that receives an event recorded right after the quant (= just before the RCCL kernel)."""
        hk = y.shape[1]
        own, peer = y[r * n:(r + 1) * n], y[p * n:(p + 1) * n]
        if PACK:  # fp8 rows and their fp32 scales in one buffer: one send + one recv instead of two each
            rb = hk + 4 * (hk // G)
            sbuf = torch.empty(n, rb, dtype=torch.uint8, device=dev)
            rbuf = torch.empty(n, rb, dtype=torch.uint8, device=dev)
            sq, ss = sbuf[:, :hk].view(torch.float8_e4m3fn), sbuf[:, hk:].view(torch.float32)
            rq, rs = rbuf[:, :hk].view(torch.float8_e4m3fn), rbuf[:, hk:].view(torch.float32)
        else:
            sq = torch.empty(n, hk, dtype=torch.float8_e4m3fn, device=dev)
            ss = torch.empty(n, hk // G, dtype=torch.float32, device=dev)
            rq = torch.empty(n, hk, dtype=torch.float8_e4m3fn, device=dev)
            rs = torch.empty(n, hk // G, dtype=torch.float32, device=dev)
        gg = triton.cdiv(hk // G, GPB)
        quant_kernel[(n, gg)](peer, sq, ss, peer.stride(0), sq.stride(0), ss.stride(0), hk, G=G, GPB=GPB)
        if kick is not None:
            kev = torch.cuda.Event()
            kev.record(torch.cuda.current_stream())
            kick.append(kev)
        pyn.group_start()
        if PACK:
            pyn.send(sbuf, p)
            pyn.recv(rbuf, p)
        else:
            pyn.send(sq, p)
            pyn.send(ss, p)
            pyn.recv(rq, p)
            pyn.recv(rs, p)
        pyn.group_end()
        dequant_add_kernel[(n, gg)](own, rq, rs, out, own.stride(0), rq.stride(0), rs.stride(0), out.stride(0), hk,
                                    G=G, GPB=GPB)
        return out

    # ---------------- copy-engine (SDMA) transport for the combine ----------------
    # Each rank owns a receive buffer and a flag array; the peer maps both through CUDA IPC and writes them with
    # hipMemcpyAsync on a side stream (memcpy graph nodes, executed by the SDMA engines: no CUs). Per part k the
    # sender quantizes the peer's rows (main stream), the side stream copies them into the peer's receive slot k,
    # then copies its epoch counter into the peer's flag[k]; the receiver spins (1 workgroup) until flag[k] reaches
    # its own epoch and dequant-adds. Both ranks bump their epoch once per layer, so values match without host sync.
    import ctypes
    from torch.multiprocessing.reductions import reduce_tensor

    hip = ctypes.CDLL("libamdhip64.so")
    hip.hipMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
    NMAX = max(SIZES)
    RB = H + 4 * (H // G)  # bytes per row: fp8 + fp32 scale per 128 columns
    sd_recv = torch.zeros(NMAX * RB, dtype=torch.uint8, device=dev)
    sd_send = torch.zeros(NMAX * RB, dtype=torch.uint8, device=dev)
    # flag slots of FLAG_BYTES each: HIP runs small D2D copies as blit kernels (__amd_rocclr_copyBuffer), which need
    # CUs and wait behind the expert GEMMs; a copy of this size goes to the SDMA engines like the payload
    FLAG_BYTES = int(os.environ.get("FLAG_BYTES", "65536"))
    sd_flag = torch.zeros(16 * FLAG_BYTES // 4, dtype=torch.int32, device=dev)
    sd_epoch = torch.zeros(FLAG_BYTES // 4, dtype=torch.int32, device=dev)  # [0] = epoch, rest padding
    sd_err = torch.zeros(1, dtype=torch.int32, device=dev)
    torch.cuda.synchronize()
    hs = [None, None]
    dist.all_gather_object(hs, (reduce_tensor(sd_recv), reduce_tensor(sd_flag)))
    (f1, a1), (f2, a2) = hs[p]
    peer_recv, peer_flag = f1(*a1), f2(*a2)
    # gathered dispatch buffers (fp8 rows, e8m0 scales, topk ids, topk weights) for the SDMA all-gather
    GQ, GS, GI = 2 * NMAX * H, 2 * NMAX * (H // 32), 2 * NMAX * TOPK * 4
    sd_gath = torch.zeros(GQ + GS + 2 * GI, dtype=torch.uint8, device=dev)
    torch.cuda.synchronize()
    hs = [None, None]
    dist.all_gather_object(hs, reduce_tensor(sd_gath))
    peer_gath = hs[p][0](*hs[p][1])

    def gath_views(buf, n):
        q_ = buf[:GQ].view(2 * NMAX, H)[:2 * n].view(torch.float8_e4m3fn)
        s_ = buf[GQ:GQ + GS].view(2 * NMAX, H // 32)[:2 * n]
        i_ = buf[GQ + GS:GQ + GS + GI].view(torch.int32).view(2 * NMAX, TOPK)[:2 * n]
        w_ = buf[GQ + GS + GI:].view(torch.float32).view(2 * NMAX, TOPK)[:2 * n]
        return q_, s_, i_, w_

    sdma_side = torch.cuda.Stream(device=dev, priority=hi_p)
    SPIN_MAX = int(os.environ.get("SPIN_MAX", "20000000"))

    @triton.jit
    def wait_flag_kernel(flag_ptr, epoch_ptr, err_ptr, spin_max):
        e = tl.load(epoch_ptr)
        # system-scope acquire reads (atomic add of 0): the flag is written by the peer GPU's copy engine
        f = tl.atomic_add(flag_ptr, 0, sem="acquire", scope="sys")
        i = 0
        while (f < e) & (i < spin_max):
            f = tl.atomic_add(flag_ptr, 0, sem="acquire", scope="sys")
            i += 1
        if f < e:
            tl.atomic_add(err_ptr, 1)

    @triton.jit
    def dequant_add_cv_kernel(own_ptr, q_ptr, s_ptr, out_ptr, own_stride, q_stride, s_stride, out_stride, H,
                              G: tl.constexpr, GPB: tl.constexpr):
        row = tl.program_id(0)
        gb = tl.program_id(1)
        g = gb * GPB + tl.arange(0, GPB)
        c = tl.arange(0, G)
        col = g[:, None] * G + c[None, :]
        m = col < H
        # the receive buffer is written by the peer's copy engine: bypass the caches (stale lines from older layers)
        s = tl.load(s_ptr + row * s_stride + g, mask=g * G < H, other=0.0, cache_modifier=".cv")
        q = tl.load(q_ptr + row * q_stride + col, mask=m, other=0.0, cache_modifier=".cv").to(tl.float32)
        o = tl.load(own_ptr + row * own_stride + col, mask=m, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * out_stride + col, (o + q * s[:, None]).to(out_ptr.dtype.element_ty), mask=m)

    def sdma_copy(dst, src, nbytes):
        err = hip.hipMemcpyAsync(ctypes.c_void_p(dst), ctypes.c_void_p(src), nbytes, 3,
                                 ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
        assert err == 0, f"hipMemcpyAsync {err}"

    def sdma_slot(buf, k, n, hk):
        """(fp8 [n, hk], fp32 [n, hk/G], base pointer, bytes) of part k in a send/recv buffer."""
        rb = hk + 4 * (hk // G)
        base = k * n * rb
        v = buf[base: base + n * rb].view(n, rb)
        return v[:, :hk].view(torch.float8_e4m3fn), v[:, hk:].view(torch.float32), base, n * rb

    def sdma_send_part(y, k, n, cur):
        hk = y.shape[1]
        peer = y[p * n:(p + 1) * n]
        sq, ss, base, nb = sdma_slot(sd_send, k, n, hk)
        quant_kernel[(n, triton.cdiv(hk // G, GPB))](peer, sq, ss, peer.stride(0), sq.stride(0), ss.stride(0), hk,
                                                      G=G, GPB=GPB)
        ev = torch.cuda.Event()
        ev.record(cur)
        sdma_side.wait_event(ev)
        with torch.cuda.stream(sdma_side):
            sdma_copy(peer_recv.data_ptr() + base, sd_send.data_ptr() + base, nb)
            sdma_copy(peer_flag.data_ptr() + FLAG_BYTES * k, sd_epoch.data_ptr(), FLAG_BYTES)

    def sdma_recv_part(y, out, k, n):
        hk = y.shape[1]
        own = y[r * n:(r + 1) * n]
        rq, rs, _, _ = sdma_slot(sd_recv, k, n, hk)
        fo = FLAG_BYTES // 4 * k
        wait_flag_kernel[(1,)](sd_flag[fo:fo + 1], sd_epoch, sd_err, SPIN_MAX)
        dequant_add_cv_kernel[(n, triton.cdiv(hk // G, GPB))](own, rq, rs, out, own.stride(0), rq.stride(0),
                                                              rs.stride(0), out.stride(0), hk, G=G, GPB=GPB)

    def sdma_join():
        cur = torch.cuda.current_stream()
        ev = torch.cuda.Event()
        ev.record(sdma_side)
        cur.wait_event(ev)

    # stage-2 override: run GEMM2 per column part, hand each part to the comm stream as soon as it is done
    orig_2st = afm.fused_moe_2stages
    KICK_DELAY = os.environ.get("KICK_DELAY", "0") == "1"
    KICK_BUF = torch.zeros(1 << 16, device=dev)

    def stage2_override(ordinary_stage2, stage2_args, stage2_kwargs):
        a2, w1, w2_, sid, seid, nv, moe_out, topk = stage2_args
        K, n, out, hold = OV["K"], OV["n"], OV["out"], OV["hold"]
        M = moe_out.shape[0]
        assert moe_out.shape == (M, H) and moe_out.is_contiguous(), moe_out.shape
        hk = H // K
        parts = moe_out.view(K, M, hk)
        cur = torch.cuda.current_stream()
        for k in range(K):
            kw = dict(stage2_kwargs)
            kw["w2_scale"] = S2P[K][k]
            kw["model_dim"] = hk  # metadata.stage2 (functools.partial) pins model_dim=H
            ordinary_stage2(a2, w1, W2P[K][k], sid, seid, nv, parts[k], topk, **kw)
            if OV.get("sdma"):
                sdma_send_part(parts[k], k, n, cur)
                continue
            if OV.get("comm", True):
                ev = torch.cuda.Event()
                ev.record(cur)
                comm.wait_event(ev)
                kick = [] if OV.get("kick") and k < K - 1 else None
                with torch.cuda.stream(comm):
                    comb_part(parts[k], out[:, k * hk:(k + 1) * hk], n, kick)
                if kick:  # next GEMM2 part starts only once the RCCL kernel is next in the comm queue
                    cur.wait_event(kick[0])
                    if KICK_DELAY:
                        KICK_BUF.add_(1)  # a few us on the main stream so the RCCL kernel is dispatched first
        if OV.get("sdma"):
            for k in range(K):
                sdma_recv_part(parts[k], out[:, k * hk:(k + 1) * hk], k, n)
            if OV.get("verify") is not None:  # same parts through the RCCL exchange, for a bitwise comparison
                for k in range(K):
                    comb_part(parts[k], OV["verify"][:, k * hk:(k + 1) * hk], n)
        hold.append(moe_out)
        return moe_out

    def fused_moe_2stages(*a, **k):
        if OV["on"]:
            k["_stage2_override"] = stage2_override
        return orig_2st(*a, **k)

    afm.fused_moe_2stages = fused_moe_2stages

    # ---------------- shared expert ----------------
    gsh = torch.Generator(device=dev).manual_seed(99)
    sw1 = (torch.randn(H, 2 * SHI, generator=gsh, device=dev) / H ** 0.5).to(torch.bfloat16)
    sw2 = (torch.randn(SHI, H, generator=gsh, device=dev) / SHI ** 0.5).to(torch.bfloat16)

    def shexp(x):
        gu = x @ sw1
        return (torch.nn.functional.silu(gu[:, :SHI]) * gu[:, SHI:]) @ sw2

    def mix(x_in, out):
        yc = out.float()
        return (x_in.float() + 0.1 * yc * torch.rsqrt(yc.square().mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)

    def fork_shexp(x):
        if not SHEXP:
            return None
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        aux.wait_event(ev)
        with torch.cuda.stream(aux):
            se = shexp(x)
            ev2 = torch.cuda.Event()
            ev2.record(aux)
        return se, ev2

    def join_shexp(out, f):
        if f is None:
            return out
        torch.cuda.current_stream().wait_event(f[1])
        return out + f[0]

    def join_comm(hold):
        cur = torch.cuda.current_stream()
        ev = torch.cuda.Event()
        ev.record(comm)
        cur.wait_event(ev)
        end = torch.cuda.Event()
        end.record(cur)
        comm.wait_event(end)
        hold.clear()

    # ---------------- layer variants ----------------
    def L_base(x, tw, tid, n):
        f = fork_shexp(x)
        q, s, ids, wts = disp_fp8(x, tw, tid)
        y = moe(q, s, wts, ids)
        out = mgr.combine_into_output(y, torch.empty(n, H, dtype=torch.bfloat16, device=dev))
        return join_shexp(out, f)

    def L_basep(x, tw, tid, n):
        f = fork_shexp(x)
        q, s, ids, wts = disp_fp8(x, tw, tid)
        y = moe(q, s, wts, ids)
        out = comb_part(y, torch.empty(n, H, dtype=torch.bfloat16, device=dev), n)
        return join_shexp(out, f)

    def L_nocomm(x, tw, tid, n):
        f = fork_shexp(x)
        q, s = d_fp8_dispatch.mxfp8_quant(x)
        qg = torch.cat([q.view(torch.uint8)] * 2).view(q.dtype)
        sg = torch.cat([s.view(torch.uint8)] * 2).view(s.dtype)
        y = moe(qg, sg, torch.cat([tw] * 2), torch.cat([tid] * 2))
        out = y[:n] + y[n:]
        return join_shexp(out, f)

    def L_tok2(x, tw, tid, n, K=2):
        md = get_forward_context().dp_metadata
        saved = md.local_sizes
        f = fork_shexp(x)
        cur = torch.cuda.current_stream()
        b = [n * k // K for k in range(K + 1)]
        hold, preps = [], []
        out = torch.empty(n, H, dtype=torch.bfloat16, device=dev)
        st = torch.cuda.Event()
        st.record(cur)
        comm.wait_event(st)
        with torch.cuda.stream(comm):
            for k in range(K):
                c = b[k + 1] - b[k]
                md.local_sizes = [c, c]
                res = disp_fp8(x[b[k]:b[k + 1]], tw[b[k]:b[k + 1]], tid[b[k]:b[k + 1]])
                ev = torch.cuda.Event()
                ev.record(comm)
                preps.append((res, ev))
                hold.append(res)
        for k in range(K):
            (q, s, ids, wts), ev = preps[k]
            cur.wait_event(ev)
            y = moe(q, s, wts, ids)
            hold.append(y)
            ev2 = torch.cuda.Event()
            ev2.record(cur)
            comm.wait_event(ev2)
            c = b[k + 1] - b[k]
            with torch.cuda.stream(comm):
                md.local_sizes = [c, c]
                mgr.combine_into_output(y, out[b[k]:b[k + 1]])
        md.local_sizes = saved
        hold.append(out)
        join_comm(hold)
        return join_shexp(out, f)

    def L_exph(x, tw, tid, n):
        f = fork_shexp(x)
        cur = torch.cuda.current_stream()
        q, s, ids, wts = disp_fp8(x, tw, tid)
        hold, outs = [q, s, ids, wts], []
        for i in range(2):
            y = moe(q, s, wts, ids, w1=w13h[i], w2_=w2h[i], q=qch[i], mask=masks[i])
            o = torch.empty(n, H, dtype=torch.bfloat16, device=dev)
            hold += [y, o]
            outs.append(o)
            ev = torch.cuda.Event()
            ev.record(cur)
            comm.wait_event(ev)
            with torch.cuda.stream(comm):
                comb_part(y, o, n)
        join_comm(hold)
        return join_shexp(outs[0] + outs[1], f)

    def L_col(x, tw, tid, n, K, kick=False):
        f = fork_shexp(x)
        q, s, ids, wts = disp_fp8(x, tw, tid)
        out = torch.empty(n, H, dtype=torch.bfloat16, device=dev)
        hold = [q, s, ids, wts, out]
        OV.update(on=True, K=K, n=n, out=out, hold=hold, comm=True, kick=kick)
        try:
            moe(q, s, wts, ids)
        finally:
            OV["on"] = False
        join_comm(hold)
        return join_shexp(out, f)

    def L_sdma(x, tw, tid, n, K, verify=None):
        f = fork_shexp(x)
        sd_epoch[:1].add_(1)
        q, s, ids, wts = disp_fp8(x, tw, tid)
        out = torch.empty(n, H, dtype=torch.bfloat16, device=dev)
        hold = [q, s, ids, wts, out]
        OV.update(on=True, K=K, n=n, out=out, hold=hold, comm=True, kick=False, sdma=True, verify=verify)
        try:
            moe(q, s, wts, ids)
        finally:
            OV.update(on=False, sdma=False, verify=None)
        sdma_join()
        hold.clear()
        SD_LAST["out"] = out
        return join_shexp(out, f)

    def sdma_dispatch(x, tw, tid, n, verify=None):
        """MXFP8 all-gather through the copy engines into the static gathered buffers (rank-major rows)."""
        cur = torch.cuda.current_stream()
        q, sc = d_fp8_dispatch.mxfp8_quant(x)
        gq, gs, gi, gw = gath_views(sd_gath, n)
        lo_, hi_ = r * n, (r + 1) * n
        gq[lo_:hi_].copy_(q)
        gs[lo_:hi_].copy_(sc.view(torch.uint8))
        gi[lo_:hi_].copy_(tid)
        gw[lo_:hi_].copy_(tw)
        ev = torch.cuda.Event()
        ev.record(cur)
        sdma_side.wait_event(ev)
        base_p, base_l = peer_gath.data_ptr(), sd_gath.data_ptr()
        with torch.cuda.stream(sdma_side):
            for off, rowb in ((0, H), (GQ, H // 32), (GQ + GS, TOPK * 4), (GQ + GS + GI, TOPK * 4)):
                o = off + lo_ * rowb
                sdma_copy(base_p + o, base_l + o, n * rowb)
            sdma_copy(peer_flag.data_ptr() + FLAG_BYTES * 15, sd_epoch.data_ptr(), FLAG_BYTES)
        fo = FLAG_BYTES // 4 * 15
        wait_flag_kernel[(1,)](sd_flag[fo:fo + 1], sd_epoch, sd_err, SPIN_MAX)
        if verify is not None:
            rq, rs, rids, rwts = disp_fp8(x, tw, tid)
            verify.append(torch.equal(rq.view(torch.uint8), gq.view(torch.uint8))
                          and torch.equal(rs.view(torch.uint8), gs) and torch.equal(rids, gi)
                          and torch.equal(rwts, gw))
        return gq, gs.view(torch.float8_e8m0fnu), gw, gi

    def L_sdmaD(x, tw, tid, n, K, verify=None):
        f = fork_shexp(x)
        sd_epoch[:1].add_(1)
        q, s, wts, ids = sdma_dispatch(x, tw, tid, n)
        out = torch.empty(n, H, dtype=torch.bfloat16, device=dev)
        hold = [out]
        OV.update(on=True, K=K, n=n, out=out, hold=hold, comm=True, kick=False, sdma=True, verify=verify)
        try:
            moe(q, s, wts, ids)
        finally:
            OV.update(on=False, sdma=False, verify=None)
        sdma_join()
        hold.clear()
        SD_LAST["out"] = out
        return join_shexp(out, f)

    # experts-only pieces (no comm, input = static gathered tensors)
    def E_full(gq, gs, gw, gi, n):
        return moe(gq, gs, gw, gi)

    def E_tok2(gq, gs, gw, gi, n):
        m = gq.shape[0] // 2
        return [moe(gq[:m], gs[:m], gw[:m], gi[:m]), moe(gq[m:], gs[m:], gw[m:], gi[m:])]

    def E_half(gq, gs, gw, gi, n):
        return [moe(gq, gs, gw, gi, w1=w13h[i], w2_=w2h[i], q=qch[i], mask=masks[i]) for i in range(2)]

    def E_col(gq, gs, gw, gi, n, K):
        hold = []
        OV.update(on=True, K=K, n=n, out=None, hold=hold, comm=False)
        try:
            return moe(gq, gs, gw, gi)
        finally:
            OV["on"] = False

    variants = [("base", L_base), ("basep", L_basep), ("nocomm", L_nocomm), ("tok2", L_tok2), ("exph", L_exph)]
    variants += [(f"col{K}", (lambda K: lambda x, tw, tid, n: L_col(x, tw, tid, n, K))(K)) for K in COLS]
    variants += [(f"col{K}k", (lambda K: lambda x, tw, tid, n: L_col(x, tw, tid, n, K, True))(K)) for K in COLS]
    variants += [(f"sdma{K}", (lambda K: lambda x, tw, tid, n: L_sdma(x, tw, tid, n, K))(K)) for K in [1] + COLS]
    variants += [(f"sdmaD{K}", (lambda K: lambda x, tw, tid, n: L_sdmaD(x, tw, tid, n, K))(K)) for K in [1] + COLS]
    eparts = [("E_full", E_full), ("E_tok2", E_tok2), ("E_half", E_half)]
    eparts += [(f"E_col{K}", (lambda K: lambda *a: E_col(*a, K))(K)) for K in COLS]
    if VARIANTS:
        keep = set(VARIANTS.split(","))
        variants = [v for v in variants if v[0] in keep]
        eparts = [v for v in eparts if v[0] in keep]

    ev_s, ev_e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for n in SIZES:
        ctx = ctx_for((n, n))
        pool = torch.cuda.graph_pool_handle()
        x_in = torch.empty(n, H, dtype=torch.bfloat16, device=dev)
        tw_in = torch.empty(n, TOPK, dtype=torch.float32, device=dev)
        tid_in = torch.empty(n, TOPK, dtype=torch.int32, device=dev)
        # static gathered inputs for experts-only timings (rank-identical so both "ranks" see the same work)
        gq_in = torch.empty(2 * n, H, dtype=torch.float8_e4m3fn, device=dev)
        gs_in = torch.empty(2 * n, H // 32, dtype=torch.uint8, device=dev).view(e8m0)
        gw_in = torch.empty(2 * n, TOPK, dtype=torch.float32, device=dev)
        gi_in = torch.empty(2 * n, TOPK, dtype=torch.int32, device=dev)

        def new_data(i):
            g = torch.Generator(device=dev).manual_seed(100000 * n + 2 * i + rank)
            x_in.copy_(acts(n, g, dev))
            tw_in.copy_(torch.softmax(torch.randn(n, TOPK, generator=g, device=dev), -1))
            tid_in.copy_(torch.randint(0, E, (n, TOPK), generator=g, device=dev, dtype=torch.int32))
            g2 = torch.Generator(device=dev).manual_seed(7 * n + i)
            q, s = d_fp8_dispatch.mxfp8_quant(acts(2 * n, g2, dev))
            gq_in.copy_(q)
            gs_in.view(torch.uint8).copy_(s.view(torch.uint8))
            gw_in.copy_(torch.softmax(torch.randn(2 * n, TOPK, generator=g2, device=dev), -1))
            gi_in.copy_(torch.randint(0, E, (2 * n, TOPK), generator=g2, device=dev, dtype=torch.int32))

        def step_fn(lf):
            def f():
                x = x_in
                for _ in range(LAYERS):
                    x = mix(x_in, lf(x, tw_in, tid_in, n))
                return x
            return f

        def eonly_fn(ef):
            def f():
                o = None
                for _ in range(LAYERS):
                    o = ef(gq_in, gs_in, gw_in, gi_in, n)
                return o
            return f

        fns = [(name, step_fn(lf)) for name, lf in variants] + [(name, eonly_fn(ef)) for name, ef in eparts]
        with override_forward_context(ctx):
            new_data(0)
            # correctness (eager, one layer): column split / halves / tok2 vs base, against base run-to-run noise
            x0 = x_in.clone()
            ref = L_base(x0, tw_in, tid_in, n)
            ref2 = L_base(x0, tw_in, tid_in, n)
            noise = rel_err(ref2, ref)
            msg = []
            for name, lf in variants:
                if name in ("base", "nocomm", "basep"):
                    continue
                o = lf(x0, tw_in, tid_in, n)
                torch.cuda.synchronize()
                msg.append(f"{name} {rel_err(o, ref):.2e}")
            print(f"RESULT check rank {rank} n {n}: one layer rel diff vs base: {', '.join(msg)} (base run-to-run "
                  f"{noise:.2e})", flush=True)
            # SDMA combine == RCCL exchange of the same GEMM2 parts, bitwise: eager, then VERIFY_REPLAYS graph replays
            for K in [k for k in [1] + COLS if f"sdmaD{k}" in dict(variants)]:
                vl = []
                sd_epoch[:1].add_(1)
                sdma_dispatch(x0, tw_in, tid_in, n, verify=vl)
                torch.cuda.synchronize()
                print(f"RESULT sdmaD eager rank {rank} n {n}: SDMA all-gather == RCCL MXFP8 dispatch (fp8, e8m0, "
                      f"ids, weights) {vl[0]}", flush=True)
                break
            for K in [k for k in [1] + COLS if f"sdma{k}" in dict(variants)]:
                v = torch.empty(n, H, dtype=torch.bfloat16, device=dev)
                L_sdma(x0, tw_in, tid_in, n, K, verify=v)
                torch.cuda.synchronize()
                ok_e = torch.equal(SD_LAST["out"], v)
                print(f"RESULT sdma eager rank {rank} n {n} K {K}: SDMA combine == RCCL combine of the same parts "
                      f"{ok_e}", flush=True)
                gr = torch.cuda.CUDAGraph()
                vpool = torch.cuda.graph_pool_handle()
                vbuf = torch.empty(n, H, dtype=torch.bfloat16, device=dev)
                ob = {}
                with graph_capture(device=dev) as gc:
                    for _ in range(2):
                        L_sdma(x_in, tw_in, tid_in, n, K, verify=vbuf)
                    torch.cuda.synchronize()
                    with torch.cuda.graph(gr, pool=vpool, stream=gc.stream):
                        SD_LAST.clear()
                        L_sdma(x_in, tw_in, tid_in, n, K, verify=vbuf)
                        ob["out"] = SD_LAST["out"]
                    torch.cuda.synchronize()
                    bad, t1 = 0, time.time()
                    for i in range(VERIFY_REPLAYS):
                        new_data(50000 + i)
                        gr.replay()
                        if not torch.equal(ob["out"], vbuf):
                            bad += 1
                    torch.cuda.synchronize()
                errs = int(sd_err.item())
                ok = bad == 0 and errs == 0
                okt = torch.tensor([1 if ok else 0], device=dev)
                dist.all_reduce(okt, op=dist.ReduceOp.MIN)
                print(f"RESULT sdma verify rank {rank} n {n} K {K}: graph replays {VERIFY_REPLAYS}, SDMA combine != "
                      f"RCCL combine of the same parts in {bad}, spin timeouts {errs}, {time.time() - t1:.0f} s -> "
                      f"{'PASS' if okt.item() else 'FAIL'}", flush=True)
                del gr, ob
                SD_LAST.clear()
                torch.cuda.synchronize()
                new_data(0)
            dist.barrier()
            if PROFILE:  # eager kernel timeline of 3 layers per variant (rank 0 trace), then skip the graphs
                from torch.profiler import ProfilerActivity, profile

                for name, lf in variants:
                    for _ in range(2):
                        lf(x0, tw_in, tid_in, n)
                    torch.cuda.synchronize()
                    dist.barrier()
                    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
                        x = x0
                        for _ in range(3):
                            x = mix(x0, lf(x, tw_in, tid_in, n))
                        torch.cuda.synchronize()
                    if rank == 0:
                        path = f"{PROFILE}/{name}_n{n}.json"
                        prof.export_chrome_trace(path)
                        print(f"rank 0: trace {path}", flush=True)
                    dist.barrier()
                continue
            graphs = {}
            mem0 = torch.cuda.memory_reserved()
            with graph_capture(device=dev) as gc:
                for _ in range(2):
                    for _, fn in fns:
                        fn()
                torch.cuda.synchronize()
                for name, fn in fns:
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr, pool=pool, stream=gc.stream):
                        o = fn()
                    graphs[name] = (gr, o)
                    torch.cuda.synchronize()
                dist.barrier()
                print(f"rank {rank} n {n}: captured {list(graphs)}; reserved +{(torch.cuda.memory_reserved() - mem0) / 2**30:.2f} GiB",
                      flush=True)
                tres = {}
                for rep in range(2):  # two rounds, keep the min (other tenants / clocks)
                    for name, _ in fns:
                        gr, _ = graphs[name]
                        for _ in range(3):
                            gr.replay()
                        torch.cuda.synchronize()
                        dist.barrier()
                        ev_s.record()
                        for _ in range(TIME_REPLAYS):
                            gr.replay()
                        ev_e.record()
                        torch.cuda.synchronize()
                        t = ev_s.elapsed_time(ev_e) / TIME_REPLAYS
                        tt = torch.tensor([t], device=dev)
                        dist.all_reduce(tt, op=dist.ReduceOp.MAX)
                        tres[name] = min(tres.get(name, 1e9), tt.item())
                if EAGER:  # same steps run eagerly (no graph): shows whether the graph executor keeps the overlap
                    for name, fn in fns:
                        for _ in range(2):
                            fn()
                        torch.cuda.synchronize()
                        dist.barrier()
                        ev_s.record()
                        for _ in range(max(TIME_REPLAYS // 5, 3)):
                            fn()
                        ev_e.record()
                        torch.cuda.synchronize()
                        tt = torch.tensor([ev_s.elapsed_time(ev_e) / max(TIME_REPLAYS // 5, 3)], device=dev)
                        dist.all_reduce(tt, op=dist.ReduceOp.MAX)
                        tres["eager_" + name] = tt.item()
                if rank == 0:
                    b = tres.get("base")
                    line = ", ".join(f"{k} {v:.2f}" + (f" ({v - b:+.2f})" if b and k in dict(variants) and k != "base"
                                                         else "") for k, v in tres.items())
                    print(f"RESULT timing n {n}/rank, {LAYERS} layers, graph, ms per step (max over ranks, min of 2 "
                          f"rounds), shexp {int(SHEXP)}: {line}", flush=True)
                    if b and "nocomm" in tres:
                        print(f"RESULT n {n}: exposed comm (base - nocomm) {b - tres['nocomm']:.2f} ms/step", flush=True)
            del graphs
            torch.cuda.synchronize()
            dist.barrier()
    print(f"rank {rank}: done", flush=True)
    dist.barrier()
    cm.__exit__(None, None, None)


if __name__ == "__main__":
    main()
