#!/usr/bin/env python3
"""Eager + CUDA/HIP-graph test of instr/d_fp4_dispatch.py (MXFP4 all-gather expanded to MXFP8 for the a8w4 decode
experts), 2 ranks (torchrun), real vLLM DP2 state as d_fp8_dispatch_test.py (external_launcher,
allgather_reducescatter -> AgRsAll2AllManager, DPMetadata forward context; MoEPrepareAndFinalizeNaiveDPEPModular through
FusedMoEKernelModularImpl._prepare with an AiterMxfp4Experts instance). Experts: DSV4.1 decode shape (384 experts, top-6,
hidden 5120, inter 1152 per rank, swiglu_limit 10), random MXFP4 weights; a8w4 = vLLM oracle's interleaved shuffle
(the decode path), a4w4 = the same logical weights shuffled SEPARATED (option B: VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4).
  0. kernels: fp4x2_to_fp8 == torch code-map reference bitwise and == E2M1 values; quant triton vs hip (informational).
  1. eager dispatch: patched prepare (fp8, e8m0) == fp4x2_to_fp8(mxfp4_quant(stock bf16 gather)) bytewise, topk equal,
     deterministic; equal / unequal / zero-token splits; below VPD_D_FP4_DISPATCH_MIN_TOKENS and with the module
     disabled -> exactly d_fp8_dispatch's MXFP8 dispatch.
  2. MoE numerics at gathered M in MS: fp4 dispatch vs d_fp8_dispatch (rel diff, next to the a8w4 run-to-run noise),
     both vs a float32 torch reference on the bf16 activations and dequantized weights; option B (a4w4 on the same fp4
     activations) vs the reference; aiter kernel names (fp4 path must use the same tuned a8w4 rows as fp8).
  3. graphs at each M in MS (both ranks M/2): LAYERS sequential MoE layers (quant + AG + experts) per graph for
     fp8 / fp4 (triton quant) / fp4 (hip quant) / B (a4w4) and dispatch-only graphs; graph == eager bitwise for the
     fp4 dispatch, MoE graph vs eager within 3x eager noise; timing per layer and the fp4 - fp8 delta.
Prints "RESULT PASS" / "RESULT FAIL" last (rank 0).
Env: MS (1024,2048,2560), LAYERS (10), TIME_REPLAYS (50), REPLAYS (30), OPT_B (1), REF (1), QUANTS (triton,hip).
"""
import os
import sys
import time
import types

H, E, TOPK = 5120, 384, 6
INTER = int(os.environ.get("INTER", "1152"))
LIMIT = 10.0
MS = [int(s) for s in os.environ.get("MS", "1024,2048,2560").split(",")]
LAYERS = int(os.environ.get("LAYERS", "10"))
TIME_REPLAYS = int(os.environ.get("TIME_REPLAYS", "50"))
REPLAYS = int(os.environ.get("REPLAYS", "30"))
OPT_B = os.environ.get("OPT_B", "1") == "1"
REF = os.environ.get("REF", "1") == "1"
QUANTS = [q for q in os.environ.get("QUANTS", "triton,hip").split(",") if q]

os.environ["VPD_D_FP8_DISPATCH"] = "1"
os.environ["VPD_D_FP4_DISPATCH"] = "1"
os.environ.setdefault("VPD_D_FP4_DISPATCH_MIN_TOKENS", "256")
os.environ.pop("VPD_P_FP4_DISPATCH", None)
os.environ.pop("VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4", None)
os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
os.environ.setdefault("VLLM_ROCM_USE_AITER_MOE", "1")
os.environ["AITER_BF16_FP8_MOE_BOUND"] = "0"  # what vLLM's mxfp4 oracle sets at weight load (interleaved a8w4)
sys.path.insert(0, "/shared_nfs/liyingli/vllm-pd-dpsk/w-up/instr")
import d_fp8_dispatch  # noqa: E402
import d_fp4_dispatch as D4  # noqa: E402

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

FP4, E8M0, FP8 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu, torch.float8_e4m3fn
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
CODE8 = [0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C, 0x00, 0xB0, 0xB8, 0xBC, 0xC0, 0xC4, 0xC8, 0xCC]
FAILS = []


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


def all_ok(flag):
    t = torch.tensor([1 if flag else 0], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return bool(t.item())


def check(name, ok):
    if not ok:
        FAILS.append(name)
    return "PASS" if ok else "FAIL"


def rel_err(a, ref):
    return ((a.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30)).item()


def u8(t):
    return t.contiguous().view(torch.uint8)


def acts(n, gen, dev):
    """Activation-like bf16: per-token log-normal scale, a few hot channels, some exact zeros."""
    x = torch.randn(n, H, generator=gen, device=dev) * torch.exp(torch.randn(n, 1, generator=gen, device=dev))
    hot = torch.randint(0, H, (16,), generator=gen, device=dev)
    x[:, hot] *= 30.0
    x[:, :64] = 0.0
    return x.to(torch.bfloat16)


def main():
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    cm = init_vllm(rank, local)
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.distributed import get_dp_group, get_ep_group
    from vllm.distributed.parallel_state import graph_capture
    from vllm.forward_context import override_forward_context
    from vllm.model_executor.layers.fused_moe import modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts import rocm_aiter_moe as ram
    from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep as nde

    assert nde.MoEPrepareAndFinalizeNaiveDPEPModular.prepare.__module__ == "d_fp4_dispatch", "prepare not patched"
    assert mk.FusedMoEKernelModularImpl._prepare.__module__ == "d_fp8_dispatch", "mk._prepare not patched"
    rocm_aiter_ops.register_ops_once()
    import aiter.fused_moe as afm
    from aiter.ops.shuffle import shuffle_scale, shuffle_weight

    # stage-1 (model_dim columns) calls only: stage 2 quantizes / sorts the intermediate (inter_dim) with the same calls
    CNT = {"q8": 0, "sort": 0}
    o_q8, o_sort = afm.fused_dynamic_mxfp8_quant_moe_sort, afm.mxfp4_moe_sort_fwd

    def q8(*a, **k):
        inp = k.get("input", a[0] if a else None)
        if inp is not None and inp.shape[-1] == H:
            CNT["q8"] += 1
        return o_q8(*a, **k)

    def srt(*a, **k):
        if k.get("cols", a[4] if len(a) > 4 else None) == H:
            CNT["sort"] += 1
        return o_sort(*a, **k)

    afm.fused_dynamic_mxfp8_quant_moe_sort, afm.mxfp4_moe_sort_fwd = q8, srt
    o_cfg = afm.get_2stage_cfgs
    KN = {}

    def cfg_rec(*a, **k):
        md = o_cfg(*a, **k)
        names = []
        for st in (md.stage1, md.stage2):
            kw = getattr(st, "keywords", None) or {}
            fn = getattr(st, "func", st)
            names.append(str(kw.get("kernelName", kw.get("kernelName1", kw.get("kernelName2", getattr(fn, "__name__", fn))))))
        KN["last"] = f"{names[0]} + {names[1]}"
        return md

    afm.get_2stage_cfgs = cfg_rec

    mgr = get_ep_group().device_communicator.all2all_manager
    dpg = get_dp_group()
    print(f"rank {rank}: all2all {type(mgr).__name__}, dp ws {dpg.world_size}, MS {MS}, LAYERS {LAYERS}, quants {QUANTS}, "
          f"OPT_B {OPT_B}, REF {REF}, min tokens {D4._MIN}", flush=True)

    # ---------------- experts: same logical random MXFP4 weights, a8w4 (interleave) and a4w4 (separated) shuffles -------
    gen = torch.Generator(device=dev).manual_seed(1234)  # same weights on both ranks
    w13 = torch.randint(0, 256, (E, 2 * INTER, H // 2), generator=gen, device=dev, dtype=torch.uint8)
    s13 = torch.randint(118, 123, (E, 2 * INTER, H // 32), generator=gen, device=dev, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E, H, INTER // 2), generator=gen, device=dev, dtype=torch.uint8)
    s2 = torch.randint(118, 123, (E, H, INTER // 32), generator=gen, device=dev, dtype=torch.uint8)

    def make_moe(gui, dsv4_a4w4):
        w13s = shuffle_weight(w13.clone().view(FP4), is_guinterleave=gui, gate_up=True).view(FP4)
        w2s = shuffle_weight(w2.clone().view(FP4), is_guinterleave=gui, gate_up=False).view(FP4)
        w13s.is_shuffled = True
        w2s.is_shuffled = True
        s13s = shuffle_scale(s13.clone().view(E8M0).reshape(-1, H // 32), E, gui, True)
        s2s = shuffle_scale(s2.clone().view(E8M0).reshape(-1, INTER // 32), E, gui, False)
        mc = types.SimpleNamespace(
            hidden_dim_unpadded=H, intermediate_size_per_partition=INTER, intermediate_size_per_partition_unpadded=INTER,
            intermediate_pad=None, tp_size=1, swiglu_limit=LIMIT, activation_situ_beta=None,
            activation_situ_linear_beta=None, use_mxfp4_w4a4_dsv4=dsv4_a4w4, activation=MoEActivation.SILU,
            use_mori_epv1_kernels=False,
            moe_parallel_config=types.SimpleNamespace(dp_size=2, use_ep=False, use_passthrough_all2all=False))
        qc = types.SimpleNamespace(use_mxfp4_w4a4=False, use_mxfp4_w4a16=True, w1_scale=s13s, w2_scale=s2s,
                                   a1_scale=None, a2_scale=None, w1_bias=None, w2_bias=None, quant_dtype=None,
                                   is_scale_swizzled=False, a1_gscale=None, use_nvfp4_w4a4=False)
        extra = ram.mxfp4_w4a16_extra_kwargs(qc, mc)
        pol = rocm_aiter_ops.get_moe_dispatch_policy()

        def moe(x, scale, tw, tid):
            return ram.rocm_aiter_fused_experts(
                hidden_states=x, w1=w13s, w2=w2s, topk_weights=tw, topk_ids=tid, moe_config=mc,
                quant_type=ram.AiterQuantType.BLOCK_1X32, activation=MoEActivation.SILU, quant_config=qc,
                a1q_scale=scale, output_dtype=torch.bfloat16, moe_sorting_dispatch_policy=pol, **extra)

        return moe, mc, qc

    moe, mc, qc = make_moe(True, False)
    moe_b = make_moe(False, True)[0] if OPT_B else None
    if not REF:
        del w13, w2, s13, s2
    torch.cuda.empty_cache()

    fe = object.__new__(ram.AiterMxfp4Experts)
    fe.__dict__.update(quant_config=qc, moe_config=mc)
    pf = nde.MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=2)
    fake_mk = types.SimpleNamespace(prepare_finalize=pf, fused_experts=fe)

    def disp(x, tw, tid):  # through mk._prepare (experts context) -> d_fp4 prepare (-> d_fp8 prepare when not taken)
        a1q, a1s, _, ids, wts = mk.FusedMoEKernelModularImpl._prepare(fake_mk, x, tw, tid, E, None, False)
        return a1q, a1s, ids, wts

    def disp_fp8(x, tw, tid):
        D4._ENABLED = False
        try:
            return disp(x, tw, tid)
        finally:
            D4._ENABLED = True

    def disp_bf16(x, tw, tid):  # no experts context -> stock bf16 gather
        a1q, a1s, _, ids, wts = pf.prepare(x, tw, tid, E, None, False, qc, True)
        assert a1s is None
        return a1q, ids, wts

    def ref_fp4(gb, mode=None):  # what the fp4 dispatch must hand the experts: expand(quant(gathered bf16))
        q, s = D4.mxfp4_quant(gb, mode)
        return D4.fp4x2_to_fp8(q), s

    def routing(n, g):
        tw = torch.softmax(torch.randn(n, TOPK, generator=g, device=dev), -1)
        tid = torch.randint(0, E, (n, TOPK), generator=g, device=dev, dtype=torch.int32)
        return tw, tid

    lut_v = torch.tensor(E2M1, device=dev)
    lut_8 = torch.tensor(CODE8, dtype=torch.uint8, device=dev)

    def deq4(q, s, k):  # (R, k/2) packed E2M1 + (R, k/32) E8M0 -> (R, k) fp32
        q = q.view(torch.uint8)
        r = q.shape[0]
        v = torch.stack([lut_v[(q & 0xF).long()], lut_v[(q >> 4).long()]], -1).view(r, k // 32, 32)
        return (v * torch.exp2(s.view(torch.uint8).float() - 127.0)[:, : k // 32, None]).view(r, k)

    def ref_moe(x, tw, tid):  # float32 torch reference: bf16 activations, dequantized MXFP4 weights
        out = torch.zeros(x.shape[0], H, dtype=torch.float32, device=dev)
        flat = tid.reshape(-1).long()
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=E).tolist()
        xf, twf = x.float(), tw.reshape(-1).float()
        start = 0
        for e in range(E):
            c = counts[e]
            if not c:
                continue
            idx = order[start:start + c]
            start += c
            t = idx // TOPK
            h = xf[t] @ deq4(w13[e], s13[e], H).t()
            a = torch.nn.functional.silu(h[:, :INTER].clamp(max=LIMIT)) * h[:, INTER:].clamp(-LIMIT, LIMIT)
            y = a @ deq4(w2[e], s2[e], INTER).t()
            out.index_add_(0, t, y * twf[idx][:, None])
        return out

    # ---------------- 0. kernels ----------------
    t0 = time.time()
    ok0 = True
    for M in [1, 37, 1024, 2560]:
        g = torch.Generator(device=dev).manual_seed(11 + M)
        q = torch.randint(0, 256, (M, H // 2), generator=g, device=dev, dtype=torch.uint8)
        o = D4.fp4x2_to_fp8(q)
        r = torch.stack([lut_8[(q & 0xF).long()], lut_8[(q >> 4).long()]], -1).view(M, H)
        vals = torch.stack([lut_v[(q & 0xF).long()], lut_v[(q >> 4).long()]], -1).view(M, H)
        eq = o.dtype == FP8 and o.shape == (M, H) and torch.equal(u8(o), r) and torch.equal(o.float(), vals)
        ok0 &= eq
    x = acts(4096, torch.Generator(device=dev).manual_seed(5), dev)
    qs = {m: D4.mxfp4_quant(x, m) for m in QUANTS}
    q8_, s8_ = d_fp8_dispatch.mxfp8_quant(x)
    e8 = rel_err((q8_.float().view(-1, H // 32, 32) * torch.exp2(s8_.view(torch.uint8).float() - 127)[..., None])
                 .view(-1, H), x)
    msg = ", ".join(f"{m} rel err {rel_err(deq4(*qs[m], H), x):.4f}" for m in QUANTS)
    if len(QUANTS) == 2:
        (qa, sa), (qb, sb) = qs[QUANTS[0]], qs[QUANTS[1]]
        msg += (f"; {QUANTS[0]} vs {QUANTS[1]}: code bytes equal {(qa == qb).float().mean().item():.4f}, scale bytes "
                f"equal {(sa == sb).float().mean().item():.4f}")
    for m in QUANTS:  # MXFP4 through the expand is the same value set: dequant(fp8 expand, scale) == dequant(fp4, scale)
        qq, ss = qs[m]
        f8 = D4.fp4x2_to_fp8(qq).float().view(-1, H // 32, 32) * torch.exp2(ss.float() - 127)[..., None]
        ok0 &= torch.equal(f8.view(-1, H), deq4(qq, ss, H))
    ok0 = all_ok(ok0)
    print(f"RESULT kernels rank {rank}: fp4x2_to_fp8 == code map and E2M1 values (M 1/37/1024/2560), MXFP8 value of the "
          f"expansion == MXFP4 value: {ok0}; activation quant: mxfp8 rel err {e8:.4f}, mxfp4 {msg} ({time.time() - t0:.0f}"
          f" s) -> {check('kernels', ok0)}", flush=True)
    del x, qs

    # ---------------- 1. eager dispatch exactness + fallbacks ----------------
    t0 = time.time()
    cases = [(m // 2, m // 2) for m in MS] + [(1300, 900), (1200, 0), (0, 1200), (1, 700), (200, 200), (100, 100)]
    for mode in QUANTS:
        D4._QUANT = mode
        for ci, sizes in enumerate(cases):
            with override_forward_context(ctx_for(sizes)):
                n = sizes[rank]
                g = torch.Generator(device=dev).manual_seed(1000 * ci + rank)
                x = acts(n, g, dev)
                tw, tid = routing(n, g)
                gb, ids_b, wts_b = disp_bf16(x, tw, tid)
                n4 = D4._st["n_fp4"]
                q, s, ids, wts = disp(x, tw, tid)
                took = D4._st["n_fp4"] == n4 + 1
                q2, s2_, _, _ = disp(x, tw, tid)
                want4 = sum(sizes) >= D4._MIN
                if want4:
                    rq, rs = ref_fp4(gb, mode)
                else:  # below the fp4 minimum: d_fp8_dispatch's MXFP8 dispatch
                    rq, rs = d_fp8_dispatch.mxfp8_quant(gb)
                torch.cuda.synchronize()
                eq = (q.dtype == FP8 and s.dtype == E8M0 and torch.equal(u8(q), u8(rq)) and torch.equal(u8(s), u8(rs))
                      and took == want4)
                det = torch.equal(u8(q), u8(q2)) and torch.equal(u8(s), u8(s2_))
                eq_r = torch.equal(ids, ids_b) and torch.equal(wts, wts_b)
                ok = all_ok(eq and det and eq_r)
            print(f"RESULT eager rank {rank} quant {mode} sizes {sizes}: path {'fp4' if took else 'fp8'} (want "
                  f"{'fp4' if want4 else 'fp8'}), bytes == reference {eq}, deterministic {det}, topk == stock {eq_r} -> "
                  f"{check(f'eager {mode} {sizes}', ok)}", flush=True)
    D4._QUANT = QUANTS[0] if QUANTS else "triton"
    with override_forward_context(ctx_for((700, 700))):  # module disabled -> exactly d_fp8_dispatch
        g = torch.Generator(device=dev).manual_seed(9 + rank)
        x = acts(700, g, dev)
        tw, tid = routing(700, g)
        q, s, _, _ = disp_fp8(x, tw, tid)
        gb, _, _ = disp_bf16(x, tw, tid)
        rq, rs = d_fp8_dispatch.mxfp8_quant(gb)
        ok = all_ok(q.dtype == FP8 and torch.equal(u8(q), u8(rq)) and torch.equal(u8(s), u8(rs)))
    print(f"RESULT eager rank {rank} disabled -> d_fp8_dispatch MXFP8 bytes: {ok} -> {check('eager disabled', ok)} "
          f"({time.time() - t0:.0f} s)", flush=True)
    dist.barrier()

    # ---------------- 2. MoE numerics ----------------
    for M in MS:
        n = M // 2
        sizes = (n, n)
        with override_forward_context(ctx_for(sizes)):
            g = torch.Generator(device=dev).manual_seed(500 + M + rank)
            x = acts(n, g, dev)
            tw, tid = routing(n, g)
            gb, ids, wts = disp_bf16(x, tw, tid)
            q8, s8, _, _ = disp_fp8(x, tw, tid)
            out8 = moe(q8, s8, wts, ids)
            kn8 = KN.get("last")
            out8b = moe(q8, s8, wts, ids)
            q4, s4, _, _ = disp(x, tw, tid)
            c1 = dict(CNT)
            out4 = moe(q4, s4, wts, ids)
            kn4 = KN.get("last")
            c2 = dict(CNT)
            pt = c2["q8"] - c1["q8"] == 0 and c2["sort"] - c1["sort"] == 1  # passthrough taken: no aiter act quant
            torch.cuda.synchronize()
            noise, d48 = rel_err(out8b, out8), rel_err(out4, out8)
            fin = bool(torch.isfinite(out4.float()).all())
            line = (f"M {M}: fp4 vs fp8 dispatch output rel diff {d48:.4f} (fp8 run-to-run {noise:.1e}); aiter act quant "
                    f"skipped {pt}; kernels same {kn4 == kn8}: {kn4}")
            ok = fin and pt and kn4 == kn8 and d48 < 0.35
            if OPT_B:
                rawq, raws, _, _ = D4.dispatch_fp4_raw(pf, x, tw, tid, E, qc)
                outb = moe_b(rawq.view(FP4), raws.view(E8M0), wts, ids)
                knb = KN.get("last")
                line += f"; B a4w4 vs fp4 dispatch rel diff {rel_err(outb, out4):.4f} ({knb})"
            if REF:
                ref = ref_moe(gb, wts, ids)
                e8r, e4r = rel_err(out8, ref), rel_err(out4, ref)
                line += f"; vs fp32 reference: fp8 {e8r:.4f}, fp4 {e4r:.4f}"
                if OPT_B:
                    line += f", B {rel_err(outb, ref):.4f}"
                if e8r < 0.1:  # the reference matches aiter's semantics -> hold the fp4 path to it
                    ok &= e4r < 0.25
                else:
                    line += " (reference does not match the a8w4 path's semantics: informational)"
                del ref
            ok = all_ok(ok)
        print(f"RESULT moe rank {rank} {line} -> {check(f'moe M {M}', ok)}", flush=True)
    dist.barrier()

    # ---------------- 3. graphs: replay checks + timing ----------------
    ev_s, ev_e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    summary = []
    for M in MS:
        n = M // 2
        ctx = ctx_for((n, n))
        pool = torch.cuda.graph_pool_handle()
        x_in = torch.empty(n, H, dtype=torch.bfloat16, device=dev)
        tw_in = torch.empty(n, TOPK, dtype=torch.float32, device=dev)
        tid_in = torch.empty(n, TOPK, dtype=torch.int32, device=dev)

        def with_quant(mode, fn):
            def run():
                D4._QUANT = mode
                return fn()
            return run

        def layers(fn):
            def run():
                o = None
                for _ in range(LAYERS):
                    o = fn()
                return o
            return run

        def moe8():
            q, s, ids, wts = disp_fp8(x_in, tw_in, tid_in)
            return moe(q, s, wts, ids)

        def moe4():
            q, s, ids, wts = disp(x_in, tw_in, tid_in)
            return moe(q, s, wts, ids)

        def moeb():
            q, s, ids, wts = D4.dispatch_fp4_raw(pf, x_in, tw_in, tid_in, E, qc)
            return moe_b(q.view(FP4), s.view(E8M0), wts, ids)

        def ag8():
            return disp_fp8(x_in, tw_in, tid_in)[0]

        def ag4():
            q, s, _, _ = disp(x_in, tw_in, tid_in)
            return q, s

        def ag4raw():
            return D4.dispatch_fp4_raw(pf, x_in, tw_in, tid_in, E, qc)[0]

        def agbf16():
            return disp_bf16(x_in, tw_in, tid_in)[0]

        fns = [("moe_fp8", layers(moe8)), ("ag_fp8", layers(ag8)), ("ag_bf16", layers(agbf16))]
        for mode in QUANTS:
            fns += [(f"moe_fp4_{mode}", with_quant(mode, layers(moe4))), (f"ag_fp4_{mode}", with_quant(mode, layers(ag4))),
                    (f"ag_fp4raw_{mode}", with_quant(mode, layers(ag4raw)))]
        if OPT_B:
            fns += [(f"moe_b_{QUANTS[0]}", with_quant(QUANTS[0], layers(moeb)))]
        fdict = dict(fns)

        def new_data(i):
            g = torch.Generator(device=dev).manual_seed(100000 * M + 2 * i + rank)
            x_in.copy_(acts(n, g, dev))
            tw, tid = routing(n, g)
            tw_in.copy_(tw)
            tid_in.copy_(tid)

        with override_forward_context(ctx):
            new_data(0)
            graphs = {}
            with graph_capture(device=dev) as gc:
                for _ in range(2):
                    for _, fn in fns:
                        fn()
                torch.cuda.synchronize()
                D4._st["logged"] = 0
                n4 = D4._st["n_fp4"]
                for name, fn in fns:
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr, pool=pool, stream=gc.stream):
                        o = fn()
                    graphs[name] = (gr, o)
                    torch.cuda.synchronize()
                took = D4._st["n_fp4"] - n4
                print(f"RESULT capture rank {rank} M {M}: captured {len(graphs)} graphs, fp4 dispatch calls during "
                      f"capture {took}", flush=True)
                dist.barrier()
                for mode in QUANTS:  # fp4 dispatch: graph == eager bitwise
                    gr, (qo, so) = graphs[f"ag_fp4_{mode}"]
                    bad = 0
                    for i in range(REPLAYS):
                        new_data(i + 1)
                        gr.replay()
                        D4._QUANT = mode
                        qe, se, _, _ = disp(x_in, tw_in, tid_in)
                        bad += not (torch.equal(u8(qo), u8(qe)) and torch.equal(u8(so), u8(se)))
                    ok = all_ok(bad == 0)
                    print(f"RESULT replay rank {rank} M {M} fp4 dispatch ({mode}) graph vs eager: {REPLAYS} replays, "
                          f"mismatches {bad} -> {check(f'replay ag M {M} {mode}', ok)}", flush=True)
                gr, o = graphs[f"moe_fp4_{QUANTS[0]}"]
                bad, worst, nzm = 0, 0.0, 0.0
                for i in range(min(REPLAYS, 10)):
                    new_data(1000 + i)
                    gr.replay()
                    D4._QUANT = QUANTS[0]
                    r1, r2 = moe4(), moe4()
                    d, nz = rel_err(o, r1), rel_err(r2, r1)
                    nzm, worst = max(nzm, nz), max(worst, d)
                    bad += not (d <= 3 * nzm + 1e-2 and bool(torch.isfinite(o.float()).all()))
                ok = all_ok(bad == 0)
                print(f"RESULT replay rank {rank} M {M} MoE fp4 graph vs eager: rel diff max {worst:.2e}, eager "
                      f"run-to-run max {nzm:.2e}, outside 3x noise (+1e-2) {bad} -> {check(f'replay moe M {M}', ok)}",
                      flush=True)

                tres = {}
                for name, _ in fns:
                    gr, _ = graphs[name]
                    for _ in range(5):
                        gr.replay()
                    torch.cuda.synchronize()
                    dist.barrier()
                    ev_s.record()
                    for _ in range(TIME_REPLAYS):
                        gr.replay()
                    ev_e.record()
                    torch.cuda.synchronize()
                    tres[name] = 1e3 * ev_s.elapsed_time(ev_e) / TIME_REPLAYS / LAYERS  # us per layer
                tt = torch.tensor([tres[k] for k, _ in fns], device=dev)
                dist.all_reduce(tt)
                tres = {k: v / 2 for (k, _), v in zip(fns, tt.tolist())}  # mean of both ranks
                if rank == 0:
                    parts = [f"MoE layer (quant + AG + experts) fp8 {tres['moe_fp8']:.1f}"]
                    for mode in QUANTS:
                        parts.append(f"fp4[{mode}] {tres[f'moe_fp4_{mode}']:.1f} "
                                     f"({tres[f'moe_fp4_{mode}'] - tres['moe_fp8']:+.1f})")
                    if OPT_B:
                        parts.append(f"B a4w4 {tres[f'moe_b_{QUANTS[0]}']:.1f} "
                                     f"({tres[f'moe_b_{QUANTS[0]}'] - tres['moe_fp8']:+.1f})")
                    disp_parts = [f"bf16 {tres['ag_bf16']:.1f}", f"fp8 {tres['ag_fp8']:.1f}"]
                    for mode in QUANTS:
                        disp_parts.append(f"fp4[{mode}] {tres[f'ag_fp4_{mode}']:.1f} (gather only "
                                          f"{tres[f'ag_fp4raw_{mode}']:.1f}, expand "
                                          f"{tres[f'ag_fp4_{mode}'] - tres[f'ag_fp4raw_{mode}']:.1f})")
                    print(f"RESULT timing M {M} ({n}/rank, graph, {LAYERS} layers x {TIME_REPLAYS} replays, us/layer): "
                          + ", ".join(parts) + "; dispatch only: " + ", ".join(disp_parts), flush=True)
                    d = tres[f"moe_fp4_{QUANTS[0]}"] - tres["moe_fp8"]
                    summary.append(f"M {M}: {d:+.1f} us/layer ({43 * d / 1e3:+.2f} ms/step at 43 MoE layers)")
            del graphs
            torch.cuda.synchronize()
            dist.barrier()
    D4._counters("test end")
    ok = all_ok(not FAILS)
    if rank == 0:
        print(f"RESULT per-layer delta fp4[{QUANTS[0]}] - fp8: " + "; ".join(summary), flush=True)
        print(f"RESULT {'PASS' if ok else 'FAIL'}{'' if ok else ' (rank 0 fails: ' + ', '.join(FAILS) + ')'}",
              flush=True)
    dist.barrier()
    cm.__exit__(None, None, None)


if __name__ == "__main__":
    main()
