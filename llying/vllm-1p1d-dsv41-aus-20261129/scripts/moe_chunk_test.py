#!/usr/bin/env python3
"""Correctness + overlap test for instr/p_moe_chunk.py (prefill MoE chunk pipeline), 2 ranks (torchrun --nproc_per_node 2).

Builds the real vLLM MoE communication path: vLLM distributed init with DP2 (external_launcher, all2all backend
allgather_reducescatter -> AgRsAll2AllManager on the EP group, DP group as comm group), the real
MoEPrepareAndFinalizeNaiveDPEPModular and FusedMoEKernelModularImpl, a DPMetadata forward context, and the runtime
patches as in the P engine (QUANT=1: p_fp4_dispatch + mxfp4_dequant + p_fp8_combine; QUANT=0: plain bf16 AG / RS).
Only the experts op is a stand-in (duck-typed FusedMoEExpertsModular): the real AiterMxfp4Experts needs the model's
MXFP4 weights after the quant method's load-time shuffle (oracle/mxfp4.py), which is impractical to synthesize here.
  - "row" stand-in: out[t] = x[t] * sum_j w[t,j] * escale[id[t,j]], elementwise per token -> the pipeline itself must
    be bit-exact vs unchunked. "rowslow": writes garbage into its output first, then GEMM-sized work, then the row
    result, so a reduce-scatter reading a buffer the next chunk reuses is caught (negative control: shared workspace).
  - "gemm" stand-in: dense SwiGLU x @ Wgu -> silu*up -> @ Wd (bf16, INTER columns), with cost close to the real routed
    experts' GEMMs per layer (GEMM_DT=fp8: aiter a8w8 blockscale bpreshuffle instead); used for timing (its bit-exactness depends on hipBLASLt's choice by M, reported only).

TEST=exact|bench|all (all). Exact: rank token counts {(6000,5000),(8192,8192),(4100,1),(2,4200),(4500,0),(0,4500),
(5003,4097)}, K=2,3 vs K=1, every comparison torch.equal. Bench: 16384 tokens/rank, hidden 5120 (DSV4.1), LAYERS layers
per timing, K=1/2/3, without and with a shared-expert-like GEMM pair on an aux stream (high / normal priority) and the
comm stream at high / normal priority. Prints RESULT lines; rank 0 writes a torch profiler trace of K=2 (with aux) to
TRACE_DIR and reports how much RCCL kernel time overlaps compute kernels on other streams.
"""
import os
import sys
import time
import types

QUANT = os.environ.get("QUANT", "1") == "1"
TEST = os.environ.get("TEST", "all")
INTER = int(os.environ.get("INTER", "2304"))
LAYERS = int(os.environ.get("LAYERS", "20"))
TRACE_DIR = os.environ.get("TRACE_DIR", "")
GEMM_DT = os.environ.get("GEMM_DT", "bf16")  # bf16 (torch matmul / hipBLASLt) or fp8 (aiter a8w8 blockscale bpreshuffle)
H, E, TOPK = 5120, 384, 6

os.environ.setdefault("VPD_P_MOE_CHUNKS", "2")
if QUANT:
    os.environ.update(VPD_P_FP4_DISPATCH="1", VPD_P_FP8_COMBINE="1", VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4="1")
sys.path.insert(0, "/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/instr")
if QUANT:
    import p_fp4_dispatch  # noqa: F401,E402
    import p_fp8_combine  # noqa: F401,E402
import p_moe_chunk  # noqa: E402

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402


class StandInExperts:
    def __init__(self, kind, dev, seed=1234):
        g = torch.Generator(device=dev).manual_seed(seed)
        self.kind = kind
        self.moe_config = types.SimpleNamespace(moe_parallel_config=types.SimpleNamespace(
            dp_size=2, use_ep=False, use_passthrough_all2all=False))
        self.quant_config = types.SimpleNamespace(use_mxfp4_w4a4=True, use_mxfp4_w4a16=False, quant_dtype="mxfp4",
                                                  is_scale_swizzled=False)
        self.expects_unquantized_inputs = True
        self.a2_scale = None
        self.escale = torch.rand(E, generator=g, device=dev) + 0.5
        if kind in ("gemm", "rowslow"):
            self.wgu = (torch.randn(H, 2 * INTER, generator=g, device=dev) / H ** 0.5).to(torch.bfloat16)
            self.wd = (torch.randn(INTER, H, generator=g, device=dev) / INTER ** 0.5).to(torch.bfloat16)
        if kind == "gemm" and GEMM_DT == "fp8":
            from aiter.ops.shuffle import shuffle_weight

            f8, u8 = torch.float8_e4m3fn, torch.uint8
            self.w1q = shuffle_weight(torch.randn(2 * INTER, H, generator=g, device=dev).to(f8), (16, 16))
            self.w2q = shuffle_weight(torch.randn(H, INTER, generator=g, device=dev).to(f8), (16, 16))
            self.w1s = torch.full((2 * INTER, H // 32), 127, dtype=u8, device=dev).view(torch.float8_e8m0fnu)
            self.w2s = torch.full((H, INTER // 32), 127, dtype=u8, device=dev).view(torch.float8_e8m0fnu)

    def workspace_dtype(self, d):
        return d

    def workspace_shapes(self, M, N, K, topk, *a):
        return (0,), (0,), (M, K)

    def finalize_weight_and_reduce_impl(self):
        from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import TopKWeightAndReduceNoOP

        return TopKWeightAndReduceNoOP()

    def moe_problem_size(self, a1q, w1, w2, topk_ids):
        return w1.shape[0], a1q.shape[0], w1.shape[1], a1q.shape[1], topk_ids.shape[1]

    def output_hidden_dim(self, k):
        return k

    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, **kw):
        x = hidden_states
        if self.kind != "gemm":
            s = topk_weights[:, 0].float() * self.escale[topk_ids[:, 0].long()]
            for j in range(1, topk_ids.shape[1]):
                s = s + topk_weights[:, j].float() * self.escale[topk_ids[:, j].long()]
        if self.kind == "row":
            output.copy_((x.float() * s[:, None]).to(output.dtype))
            return
        if self.kind == "rowslow":
            # Garbage into the output first, then GEMM-sized work, then the row-exact result: a reduce-scatter that
            # reads a buffer the next chunk's experts reuse sees the garbage.
            output.fill_(12345.0)
        if self.kind == "gemm" and GEMM_DT == "fp8":
            from aiter import gemm_a8w8_blockscale_bpreshuffle as g8

            m, e8 = x.shape[0], torch.float8_e8m0fnu
            xs = torch.full((m, H // 32), 127, dtype=torch.uint8, device=x.device).view(e8)
            h = g8(x.to(torch.float8_e4m3fn), self.w1q, xs, self.w1s, dtype=torch.bfloat16)
            a = (torch.nn.functional.silu(h[:, :INTER]) * h[:, INTER:]).to(torch.float8_e4m3fn)
            as_ = torch.full((m, INTER // 32), 127, dtype=torch.uint8, device=x.device).view(e8)
            output.copy_(g8(a, self.w2q, as_, self.w2s, dtype=torch.bfloat16))
            return
        h = x @ self.wgu
        a = torch.nn.functional.silu(h[:, :INTER]) * h[:, INTER:]
        if self.kind == "gemm":
            output.copy_(a @ self.wd)
            return
        y = a @ self.wd
        output.copy_((x.float() * s[:, None]).to(output.dtype))


def init_vllm(rank, local):
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel

    pc = ParallelConfig(data_parallel_size=2, distributed_executor_backend="external_launcher",
                        all2all_backend="allgather_reducescatter")
    cfg = VllmConfig(parallel_config=pc)
    cm = set_current_vllm_config(cfg)
    cm.__enter__()
    init_distributed_environment(world_size=2, rank=rank, distributed_init_method="env://", local_rank=local,
                                 backend="nccl")
    initialize_model_parallel(1, 1)
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.device("cuda", local))
    return cm


def make_kernel(kind, dev):
    from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernelModularImpl
    from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
        MoEPrepareAndFinalizeNaiveDPEPModular)

    return FusedMoEKernelModularImpl(MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=2),
                                     StandInExperts(kind, dev))


def run_moe(kern, x, ids, wts, sizes):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.forward_context import DPMetadata, override_forward_context

    md = DPMetadata(torch.tensor(sizes, dtype=torch.int32))
    md.local_sizes = list(sizes)
    ctx = types.SimpleNamespace(dp_metadata=md, cudagraph_runtime_mode=CUDAGraphMode.NONE, batch_descriptor=None)
    w1 = torch.empty((E, 2 * INTER), device=x.device, dtype=torch.bfloat16)
    with override_forward_context(ctx):
        return kern.apply(x, w1, w1, ids, wts)


def inputs(n, rank, seed, dev):
    g = torch.Generator(device=dev).manual_seed(seed * 7 + rank)
    rowscale = torch.exp(torch.randn(n, 1, generator=g, device=dev) * 2)
    x = (torch.randn(n, H, generator=g, device=dev) * rowscale).to(torch.bfloat16)
    ids = torch.randint(0, E, (n, TOPK), generator=g, device=dev, dtype=torch.int32)
    wts = torch.rand(n, TOPK, generator=g, device=dev)
    return x, ids, wts


def all_ok(flag):
    t = torch.tensor([1 if flag else 0], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return bool(t.item())


def test_exact(rank, dev):
    cases = [(6000, 5000), (8192, 8192), (4100, 1), (2, 4200), (4500, 0), (0, 4500), (5003, 4097)]
    for kind in ("row", "rowslow", "gemm"):
        kern = make_kernel(kind, dev)
        for ci, sizes in enumerate(cases):
            x, ids, wts = inputs(sizes[rank], rank, ci, dev)
            p_moe_chunk._K = 1
            ref = run_moe(kern, x, ids, wts, sizes).clone()
            ref2 = run_moe(kern, x, ids, wts, sizes)
            det = torch.equal(ref, ref2)
            res = []
            for K in (2, 3):
                p_moe_chunk._K = K
                c0 = p_moe_chunk._st["chunked"]
                out = run_moe(kern, x, ids, wts, sizes)
                torch.cuda.synchronize()
                chunked = p_moe_chunk._st["chunked"] > c0
                eq = torch.equal(ref, out)
                again = torch.equal(out, run_moe(kern, x, ids, wts, sizes))
                md = (ref.float() - out.float()).abs().max().item() if ref.numel() and not eq else 0.0
                rel = md / max(ref.float().abs().max().item(), 1e-30) if md else 0.0
                res.append(f"K{K}:{'chunked' if chunked else 'UNCHUNKED'}:"
                           f"{'EQ' if eq else f'DIFF max {md:.3g} (rel to max|ref| {rel:.2g})'}:rerun_eq={again}")
                ok = all_ok(eq and chunked and again) if kind != "gemm" else True
                if kind != "gemm" and not ok and rank == 0:
                    print(f"RESULT exact FAIL kind {kind} sizes {sizes} K {K}", flush=True)
            print(f"RESULT exact quant={int(QUANT)} kind={kind} rank {rank} sizes {sizes} ref_det={det} {' '.join(res)}",
                  flush=True)
            dist.barrier()
    # Negative control: experts output back in the shared workspace (what p_moe_chunk replaces with fresh buffers).
    # The rowslow check must then fail, which shows it detects a reduce-scatter reading a buffer a later chunk reuses.
    cls = p_moe_chunk._st["naive"]
    mine = cls.allocate_fused_expert_output
    cls.allocate_fused_expert_output = lambda self, *a: None
    try:
        kern = make_kernel("rowslow", dev)
        sizes = (8192, 8192)
        x, ids, wts = inputs(sizes[rank], rank, 0, dev)
        p_moe_chunk._K = 1
        ref = run_moe(kern, x, ids, wts, sizes).clone()
        for K in (2, 3):
            p_moe_chunk._K = K
            out = run_moe(kern, x, ids, wts, sizes)
            torch.cuda.synchronize()
            print(f"RESULT negative-control (shared workspace output) rank {rank} K{K}: "
                  f"{'EQ (race not detected)' if torch.equal(ref, out) else 'DIFF (race detected, as expected)'}",
                  flush=True)
    finally:
        cls.allocate_fused_expert_output = mine
    dist.barrier()


def timed(fn, iters):
    torch.cuda.synchronize()
    dist.barrier()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def test_bench(rank, dev):
    n = 16384
    sizes = (n, n)
    kern = make_kernel("gemm", dev)
    x, ids, wts = inputs(n, rank, 99, dev)
    fe = kern.fused_experts
    gathered = torch.randn(2 * n, H, device=dev).to(torch.bfloat16)
    gids = torch.randint(0, E, (2 * n, TOPK), device=dev, dtype=torch.int32)
    gw = torch.rand(2 * n, TOPK, device=dev)
    obuf = torch.empty(2 * n, H, device=dev, dtype=torch.bfloat16)
    # shared expert stand-in (DSV4.1: gate_up 5120 -> 2*2304, down 2304 -> 5120, on this rank's 16k tokens)
    sg = (torch.randn(H, 2 * 2304, device=dev) / H ** 0.5).to(torch.bfloat16)
    sd = (torch.randn(2304, H, device=dev) / 48).to(torch.bfloat16)
    lo, hi = torch.cuda.Stream.priority_range()
    aux = {"high": torch.cuda.Stream(priority=hi), "normal": torch.cuda.Stream(priority=lo)}

    def shexp_on(stream):
        ev = torch.cuda.Event()
        ev.record()
        stream.wait_event(ev)
        with torch.cuda.stream(stream):
            h = x @ sg
            y = (torch.nn.functional.silu(h[:, :2304]) * h[:, 2304:]) @ sd
        done = torch.cuda.Event()
        done.record(stream)
        return y, done

    def layer(K, auxp):
        p_moe_chunk._K = K
        if auxp:
            y, done = shexp_on(aux[auxp])
        out = run_moe(kern, x, ids, wts, sizes)
        if auxp:
            torch.cuda.current_stream().wait_event(done)
            y.record_stream(torch.cuda.current_stream())
        return out

    def layers(K, auxp):
        for _ in range(LAYERS):
            layer(K, auxp)

    for K in (1, 2, 3):
        layers(K, "high")
    t_exp = timed(lambda: fe.apply(obuf, gathered, None, None, gw, gids), LAYERS)
    t_sh = timed(lambda: shexp_on(torch.cuda.current_stream()), LAYERS)
    p_moe_chunk._K = 1
    fe_kind = fe.kind
    fe.kind = "row"
    t_comm = timed(lambda: layers(1, None), 1) / LAYERS  # comm + trivial row op
    fe.kind = fe_kind
    t_row = timed(lambda: StandInExperts.apply(types.SimpleNamespace(kind="row", escale=fe.escale), obuf, gathered,
                                               None, None, gw, gids), LAYERS)
    if rank == 0:
        print(f"RESULT bench parts quant={int(QUANT)}: experts(32k gathered) {t_exp:.3f} ms, shared expert(16k) "
              f"{t_sh:.3f} ms, AG+RS path with trivial experts {t_comm:.3f} ms (row op alone {t_row:.3f} ms -> comm "
              f"~{t_comm - t_row:.3f} ms)", flush=True)
    variants = [("high", None), ("high", "high"), ("normal", "high"), ("high", "normal")]
    base = {}
    for cprio, auxp in variants:
        p_moe_chunk._PRIO = cprio
        p_moe_chunk._st["comm"] = {}
        row = []
        for K in (1, 2, 3):
            layers(K, auxp)
            t = timed(lambda: layers(K, auxp), 3) / LAYERS
            compute = t_exp + (0.0 if auxp else 0.0)
            exposed = t - compute
            if K == 1:
                base[(cprio, auxp)] = exposed
            red = 100.0 * (1 - exposed / base[(cprio, auxp)]) if base[(cprio, auxp)] > 0 else 0.0
            row.append(f"K{K} {t:.3f} ms/layer (exposed beyond experts {exposed:.3f}, -{red:.0f}%)")
        if rank == 0:
            print(f"RESULT bench quant={int(QUANT)} comm_prio={cprio} aux={auxp or 'none'}: " + "; ".join(row),
                  flush=True)
    if TRACE_DIR:
        p_moe_chunk._PRIO = "high"
        p_moe_chunk._st["comm"] = {}
        from torch.profiler import ProfilerActivity, profile

        for K in (1, 2, 3):
            layers(K, "high")
            torch.cuda.synchronize()
            dist.barrier()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(4):
                    layer(K, "high")
                torch.cuda.synchronize()
            path = os.path.join(TRACE_DIR, f"moe_chunk_q{int(QUANT)}_K{K}_rank{rank}.json")
            prof.export_chrome_trace(path)
            if rank == 0:
                print(f"RESULT trace K={K} {path}: {overlap_report(path)}", flush=True)


def overlap_report(path):
    import json

    ev = json.load(open(path))
    ev = ev["traceEvents"] if isinstance(ev, dict) else ev
    ks = [e for e in ev if e.get("cat") == "kernel" and e.get("ph") == "X"]
    comm = [(e["ts"], e["ts"] + e["dur"], e["args"].get("stream")) for e in ks
            if "nccl" in e["name"].lower() or "rccl" in e["name"].lower()]
    comp = [(e["ts"], e["ts"] + e["dur"], e["args"].get("stream")) for e in ks
            if not ("nccl" in e["name"].lower() or "rccl" in e["name"].lower())]
    big = [c for c in comp if c[1] - c[0] > 20]  # >20 us: GEMMs etc.

    def union(iv):
        out = []
        for a, b in sorted(iv):
            if out and a <= out[-1][1]:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        return out

    cu, gu = union([(a, b) for a, b, _ in comm]), union([(a, b) for a, b, _ in big])
    tot = sum(b - a for a, b in cu)
    ov, j = 0.0, 0
    for a, b in cu:
        for c, d in gu:
            if d <= a or c >= b:
                continue
            ov += min(b, d) - max(a, c)
    streams = sorted({s for _, _, s in comm}), sorted({s for _, _, s in big})
    span = (max(e["ts"] + e["dur"] for e in ks) - min(e["ts"] for e in ks)) if ks else 0
    return (f"RCCL kernel time {tot / 1e3:.2f} ms, overlapped by compute kernels {ov / 1e3:.2f} ms "
            f"({100 * ov / max(tot, 1):.0f}%), kernel span {span / 1e3:.2f} ms, rccl streams {streams[0]}, "
            f"compute streams {streams[1]}")


def main():
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    cm = init_vllm(rank, local)
    print(f"rank {rank}: QUANT={int(QUANT)} INTER={INTER} GPU_MAX_HW_QUEUES={os.environ.get('GPU_MAX_HW_QUEUES')} "
          f"prio range {torch.cuda.Stream.priority_range()}", flush=True)
    t0 = time.time()
    if TEST in ("exact", "all"):
        test_exact(rank, dev)
    if TEST in ("bench", "all"):
        test_bench(rank, dev)
    print(f"rank {rank}: done in {time.time() - t0:.0f} s, p_moe_chunk counters chunked {p_moe_chunk._st['chunked']} "
          f"unchunked {p_moe_chunk._st['plain']} {p_moe_chunk._st['why']}", flush=True)
    dist.barrier()
    cm.__exit__(None, None, None)


if __name__ == "__main__":
    main()
