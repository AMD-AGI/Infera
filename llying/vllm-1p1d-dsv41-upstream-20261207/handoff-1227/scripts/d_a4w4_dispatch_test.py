#!/usr/bin/env python3
"""Eager + CUDA/HIP-graph test and row sweep of instr/d_a4w4_dispatch.py (decode MoE on aiter's a4w4 experts with an
MXFP4 all-gather passthrough; d-step-breakdown #4 option B), 2 ranks (torchrun), real vLLM DP2 state as
d_fp4_dispatch_test.py. Same random MXFP4 weights (DSV4.1 decode shape: 384 experts, top-6, hidden 5120, inter 1152 per
rank, swiglu_limit 10) shuffled twice: INTERLEAVE for the a8w4 experts (today: d_fp8_dispatch, the baseline) and
SEPARATED for the a4w4 experts (VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4 layout).
  1. eager dispatch: a4w4 prepare (fp4x2, e8m0) == mxfp4_quant(stock bf16 gather) bytewise, topk equal, deterministic,
     equal / unequal / zero splits; below VPD_D_A4W4_MIN_TOKENS -> exactly the stock bf16 gather.
  2. numerics at MS_NUM: a4w4 (fp4 dispatch) vs a8w4 (fp8 dispatch) rel diff, vs a4w4 on the bf16 gather (aiter's own
     hip quant), finite; small M (SMALL, stock bf16 -> aiter inline quant) finite + vs a8w4.
  3. graphs: small-M stock path (SMALL) captured, replay vs eager within 3x eager noise (capture safety of aiter's
     inline-quant a4w4 rows); fp4 dispatch graph == eager bitwise and MoE graph vs eager at every M in MS.
  4. timing per M in MS (graph, LAYERS layers per replay, mean of both ranks): whole layer (quant + AG + experts)
     a8w4/fp8 vs a4w4/fp4 (default row); experts-only for a8w4 default and for EVERY a4w4 tuned row of this shape
     forced (aiter's own lookup with another bucket's token key = dmv's 'trow' = what make_dmoe_csv --act fp4 --map
     gives the engine), each checked against the default row's output (rel diff, BAD if > ROW_TOL).
     Prints per M a table and per bucket (1024: 513..1024, 2048: 1025..2048, 4096: 2049..4096) the fastest row and the
     make_dmoe_csv.sh command if it is another bucket's row.
Prints "RESULT PASS" / "RESULT FAIL" last (rank 0). The a8w4 baseline uses whatever table aiter loads: pass
AITER_CONFIG_FMOE=<w/tune/dmoe/map4096to2048/tuned_fmoe.csv> to compare against k33's a8w4 rows (a4w4 rows identical).
Env: MS (1024,1536,2048,2070,2304,2560,3072), MS_NUM (1024,2048,2560), SMALL (2,6,48,256,512), LAYERS (10),
TIME_REPLAYS (30), REPLAYS (20), SWEEP (1), SWEEP_F16IN (0: skip bf16-input BM16 rows), ROW_TOL (0.02), QUANT (triton).
"""
import csv
import glob
import inspect
import os
import sys
import time
import types

H, E, TOPK = 5120, 384, 6
INTER = int(os.environ.get("INTER", "1152"))
LIMIT = 10.0
MS = [int(s) for s in os.environ.get("MS", "1024,1536,2048,2070,2304,2560,3072").split(",")]
MS_NUM = [int(s) for s in os.environ.get("MS_NUM", "1024,2048,2560").split(",")]
SMALL = [int(s) for s in os.environ.get("SMALL", "2,6,48,256,512").split(",")]
LAYERS = int(os.environ.get("LAYERS", "10"))
TIME_REPLAYS = int(os.environ.get("TIME_REPLAYS", "30"))
REPLAYS = int(os.environ.get("REPLAYS", "20"))
SWEEP = os.environ.get("SWEEP", "1") == "1"
SWEEP_F16IN = os.environ.get("SWEEP_F16IN", "0") == "1"
ROW_TOL = float(os.environ.get("ROW_TOL", "0.02"))
REF = os.environ.get("REF", "1") == "1"  # fp32 torch reference (bf16 activations, dequantized weights) in the numerics
# numerics: also force these a4w4 rows ("<bucket>:<row token>", aiter lookup with that token) at the M of that bucket
CAND = [tuple(int(v) for v in c.split(":")) for c in os.environ.get("CAND", "8:2,8:4,8:16,512:256,512:1024").split(",") if c]
BROKEN = float(os.environ.get("BROKEN", "0.6"))  # rel err vs the fp32 reference above which a path counts as broken

os.environ["VPD_D_FP8_DISPATCH"] = "1"
os.environ.pop("VPD_D_FP4_DISPATCH", None)
for k in ("VPD_P_FP4_DISPATCH", "VPD_P_FP4_DISPATCH2", "VPD_P_FP4_PASSTHROUGH", "VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4"):
    os.environ.pop(k, None)
os.environ.setdefault("VLLM_ROCM_USE_AITER", "1")
os.environ.setdefault("VLLM_ROCM_USE_AITER_MOE", "1")
os.environ["AITER_BF16_FP8_MOE_BOUND"] = "0"
sys.path.insert(0, "/shared_nfs/liyingli/vllm-pd-dpsk/w-up/instr")
import d_fp8_dispatch  # noqa: E402  (imported before the a4w4 env is set: it serves the a8w4 baseline experts)

os.environ["VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4"] = "1"
os.environ["VPD_D_A4W4_DISPATCH"] = "1"
os.environ["VPD_D_A4W4_QUANT"] = os.environ.get("QUANT", "triton")
import d_a4w4_dispatch as DA  # noqa: E402

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

FP4, E8M0, FP8 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu, torch.float8_e4m3fn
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


def rel64(a, ref):  # float64: no overflow to inf on huge (garbage) outputs
    a, ref = a.double(), ref.double()
    return ((a - ref).norm() / ref.norm().clamp_min(1e-300)).item()


def u8(t):
    return t.contiguous().view(torch.uint8)


def acts(n, gen, dev):
    x = torch.randn(n, H, generator=gen, device=dev) * torch.exp(torch.randn(n, 1, generator=gen, device=dev))
    hot = torch.randint(0, H, (16,), generator=gen, device=dev)
    x[:, hot] *= 30.0
    x[:, :64] = 0.0
    return x.to(torch.bfloat16)


def bucket(m):
    b = 1
    while b < m:
        b *= 2
    return b


def main():
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    cm = init_vllm(rank, local)
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.distributed import get_ep_group
    from vllm.distributed.parallel_state import graph_capture
    from vllm.forward_context import override_forward_context
    from vllm.model_executor.layers.fused_moe import modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts import rocm_aiter_moe as ram
    from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep as nde

    assert nde.MoEPrepareAndFinalizeNaiveDPEPModular.prepare.__module__ in ("d_a4w4_dispatch", "d_fp8_dispatch"), \
        "prepare not patched"
    assert DA._st["patched"], "d_a4w4_dispatch did not patch naive_dp_ep"
    rocm_aiter_ops.register_ops_once()
    import aiter.fused_moe as afm
    from aiter.ops.shuffle import shuffle_scale, shuffle_weight

    # aiter row lookup: record the kernels; with ST['tok'] set, look up another bucket's row (dmv's 'trow')
    o_cfg = afm.get_2stage_cfgs
    sig = inspect.signature(getattr(o_cfg, "__wrapped__", o_cfg))
    KN, ST = {}, {"tok": None}

    def cfg(*a, **k):
        if ST["tok"] is not None:
            b = sig.bind(*a, **k)
            b.arguments["token"] = ST["tok"]
            a, k = b.args, b.kwargs
        md = o_cfg(*a, **k)
        names = []
        for st in (md.stage1, md.stage2):
            kw = getattr(st, "keywords", None) or {}
            fn = getattr(st, "func", st)
            names.append(str(kw.get("kernelName", kw.get("kernelName1", kw.get("kernelName2", getattr(fn, "__name__", fn))))))
        KN["last"] = f"bm {getattr(md, 'block_m', '?')} {names[0]} + {names[1]}"
        return md

    afm.get_2stage_cfgs = cfg
    assert "token" in sig.parameters, f"get_2stage_cfgs has no 'token' parameter: {sig}"

    mgr = get_ep_group().device_communicator.all2all_manager
    print(f"rank {rank}: all2all {type(mgr).__name__}, MS {MS}, LAYERS {LAYERS}, min tokens {DA._MIN}, quant {DA._QUANT}, "
          f"AITER_CONFIG_FMOE {os.environ.get('AITER_CONFIG_FMOE')}", flush=True)

    gen = torch.Generator(device=dev).manual_seed(1234)
    w13 = torch.randint(0, 256, (E, 2 * INTER, H // 2), generator=gen, device=dev, dtype=torch.uint8)
    s13 = torch.randint(118, 123, (E, 2 * INTER, H // 32), generator=gen, device=dev, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E, H, INTER // 2), generator=gen, device=dev, dtype=torch.uint8)
    s2 = torch.randint(118, 123, (E, H, INTER // 32), generator=gen, device=dev, dtype=torch.uint8)

    def make(gui, a4w4):
        w13s = shuffle_weight(w13.clone().view(FP4), is_guinterleave=gui, gate_up=True).view(FP4)
        w2s = shuffle_weight(w2.clone().view(FP4), is_guinterleave=gui, gate_up=False).view(FP4)
        w13s.is_shuffled = True
        w2s.is_shuffled = True
        s13s = shuffle_scale(s13.clone().view(E8M0).reshape(-1, H // 32), E, gui, True)
        s2s = shuffle_scale(s2.clone().view(E8M0).reshape(-1, INTER // 32), E, gui, False)
        mc = types.SimpleNamespace(
            hidden_dim_unpadded=H, intermediate_size_per_partition=INTER, intermediate_size_per_partition_unpadded=INTER,
            intermediate_pad=None, tp_size=1, swiglu_limit=LIMIT, activation_situ_beta=None,
            activation_situ_linear_beta=None, use_mxfp4_w4a4_dsv4=a4w4, activation=MoEActivation.SILU,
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

        fe = object.__new__(ram.AiterMxfp4Experts)
        fe.__dict__.update(quant_config=qc, moe_config=mc)
        pf = nde.MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=2)
        return moe, fe, qc, pf

    moe8, fe8, qc8, pf8 = make(True, False)
    moe4, fe4, qc4, pf4 = make(False, True)
    lut_v = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                         device=dev)

    def deq4(q, s, k):  # (R, k/2) packed E2M1 + (R, k/32) E8M0 -> (R, k) fp32
        r = q.shape[0]
        v = torch.stack([lut_v[(q & 0xF).long()], lut_v[(q >> 4).long()]], -1).view(r, k // 32, 32)
        return (v * torch.exp2(s.float() - 127.0)[:, : k // 32, None]).view(r, k)

    def ref_moe(x, tw, tid):  # fp32: bf16 activations, dequantized MXFP4 weights, w13 = [gate; up], clamp as vLLM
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
            out.index_add_(0, t, (a @ deq4(w2[e], s2[e], INTER).t()) * twf[idx][:, None])
        return out

    if not REF:
        del w13, w2, s13, s2
    torch.cuda.empty_cache()
    pf4._vpd_da4_fe = fe4  # what the FusedMoEKernelModularImpl.__init__ hook does in the engine
    mk8 = types.SimpleNamespace(prepare_finalize=pf8, fused_experts=fe8)

    def disp8(x, tw, tid):  # d_fp8_dispatch (today's decode path) through mk._prepare
        a1q, a1s, _, ids, wts = mk.FusedMoEKernelModularImpl._prepare(mk8, x, tw, tid, E, None, False)
        assert a1q.dtype == FP8
        return a1q, a1s, ids, wts

    def disp4(x, tw, tid):  # d_a4w4_dispatch (fp4 passthrough, or stock bf16 below the minimum)
        a1q, a1s, _, ids, wts = pf4.prepare(x, tw, tid, E, None, False, qc4, True)
        return a1q, a1s, ids, wts

    def disp_bf16(x, tw, tid):
        DA._ENABLED = False
        try:
            a1q, a1s, _, ids, wts = pf4.prepare(x, tw, tid, E, None, False, qc4, True)
        finally:
            DA._ENABLED = True
        assert a1s is None and a1q.dtype == torch.bfloat16
        return a1q, ids, wts

    def routing(n, g):
        tw = torch.softmax(torch.randn(n, TOPK, generator=g, device=dev), -1)
        tid = torch.randint(0, E, (n, TOPK), generator=g, device=dev, dtype=torch.int32)
        return tw, tid

    # ---------------- 1. eager dispatch ----------------
    t0 = time.time()
    cases = [(m // 2, m // 2) for m in (1024, 2070, 3072)] + [(1300, 900), (1200, 0), (0, 1200), (1, 700), (300, 300),
                                                               (256, 256), (100, 100), (1, 1)]
    for ci, sizes in enumerate(cases):
        with override_forward_context(ctx_for(sizes)):
            n = sizes[rank]
            g = torch.Generator(device=dev).manual_seed(1000 * ci + rank)
            x = acts(n, g, dev)
            tw, tid = routing(n, g)
            gb, ids_b, wts_b = disp_bf16(x, tw, tid)
            c0 = DA._st["n_fp4"]
            q, s, ids, wts = disp4(x, tw, tid)
            took = DA._st["n_fp4"] == c0 + 1
            q2, s2_, _, _ = disp4(x, tw, tid)
            want = sum(sizes) >= DA._MIN
            if want:
                rq, rs = DA.mxfp4_quant(gb)
                eq = (q.dtype == FP4 and s.dtype == E8M0 and torch.equal(u8(q), u8(rq)) and torch.equal(u8(s), u8(rs))
                      and q.shape == (sum(sizes), H // 2))
                det = torch.equal(u8(q), u8(q2)) and torch.equal(u8(s), u8(s2_))
            else:
                eq = s is None and q.dtype == torch.bfloat16 and torch.equal(q, gb)
                det = torch.equal(q, q2)
            eq_r = torch.equal(ids, ids_b) and torch.equal(wts, wts_b)
            ok = all_ok(eq and det and eq_r and took == want)
        print(f"RESULT eager rank {rank} sizes {sizes}: path {'fp4' if took else 'stock bf16'} (want "
              f"{'fp4' if want else 'stock bf16'}), bytes == reference {eq}, deterministic {det}, topk == stock {eq_r} "
              f"-> {check(f'eager {sizes}', ok)}", flush=True)
    print(f"rank {rank}: eager dispatch {time.time() - t0:.0f} s", flush=True)
    dist.barrier()

    # ---------------- 2. numerics ----------------
    for M in MS_NUM + SMALL:
        n = M // 2 if M > 1 else 1
        sizes = (n, M - n) if M > 1 else (1, 0)
        with override_forward_context(ctx_for(sizes)):
            g = torch.Generator(device=dev).manual_seed(500 + M + rank)
            x = acts(sizes[rank], g, dev)
            tw, tid = routing(sizes[rank], g)
            gb, ids_b, wts_b = disp_bf16(x, tw, tid)
            q8, s8, ids8, wts8 = disp8(x, tw, tid)
            o8 = moe8(q8, s8, wts8, ids8)
            kn8 = KN.get("last")
            q4, s4, ids, wts = disp4(x, tw, tid)
            o4 = moe4(q4, s4, wts, ids)
            kn4 = KN.get("last")
            o4b = moe4(q4, s4, wts, ids)
            ob = moe4(gb, None, wts_b, ids_b)  # aiter quantizes the bf16 gather itself
            torch.cuda.synchronize()
            fin = bool(torch.isfinite(o4.float()).all())
            d8, nz, dq = rel64(o4, o8), rel64(o4b, o4), rel64(o4, ob)
            extra = f"; amax a4w4 {o4.float().abs().max().item():.3g} a8w4 {o8.float().abs().max().item():.3g}"
            if REF:
                ref = ref_moe(gb, wts_b, ids_b)
                e8, e4 = rel64(o8, ref), rel64(o4, ref)
                v8 = "a8w4 BROKEN" if not (e8 < BROKEN) else "a8w4 ok"
                v4 = "a4w4 BROKEN" if not (e4 < BROKEN) else "a4w4 ok"
                extra += f"; vs fp32 reference: a8w4 {e8:.4f} ({v8}: {kn8}), a4w4 {e4:.4f} ({v4})"
                ok = fin and e4 < BROKEN
                for b, tok in CAND:
                    if bucket(M) != b:
                        continue
                    ST["tok"] = tok
                    try:
                        oc = moe4(gb if q4.dtype != FP4 else q4, None if q4.dtype != FP4 else s4,
                                  wts_b if q4.dtype != FP4 else wts, ids_b if q4.dtype != FP4 else ids)
                        oc2 = moe4(gb if q4.dtype != FP4 else q4, None if q4.dtype != FP4 else s4,
                                   wts_b if q4.dtype != FP4 else wts, ids_b if q4.dtype != FP4 else ids)
                        torch.cuda.synchronize()
                        ec = rel64(oc, ref)
                        r = (f"{ec:.4f} ({'ok' if ec < BROKEN else 'BROKEN'}, run-to-run {rel64(oc2, oc):.1e}, "
                             f"vs default a4w4 {rel64(oc, o4):.4f}) {KN.get('last')}")
                    except Exception as e:  # noqa: BLE001
                        r = f"ERROR {type(e).__name__}: {str(e)[:120]}"
                    finally:
                        ST["tok"] = None
                    extra += f"; forced row tok {tok}: {r}"
                del ref
            else:
                ok = fin and d8 < 0.35
            ok = all_ok(ok)
        print(f"RESULT numerics rank {rank} M {M} ({'fp4 passthrough' if q4.dtype == FP4 else 'stock bf16'}): a4w4 vs "
              f"a8w4/fp8 rel diff {d8:.4f}, vs a4w4 on bf16 gather (aiter quant) {dq:.4f}, a4w4 run-to-run {nz:.1e}, "
              f"finite {fin}; {kn4}{extra} -> {check(f'numerics M {M}', ok)}", flush=True)
    dist.barrier()

    # ---------------- 3./4. graphs ----------------
    rows = []
    if SWEEP:
        paths = ([os.environ["AITER_CONFIG_FMOE"]] if os.environ.get("AITER_CONFIG_FMOE") else []) + \
            sorted(glob.glob("/tmp/aiter_configs/tuned_fmoe.csv"))
        cu = torch.cuda.get_device_properties(dev).multi_processor_count
        seen = set()
        for p in paths[:1]:
            with open(p, newline="") as f:
                for r in csv.DictReader(f):
                    try:
                        if ((int(float(r["model_dim"])), int(float(r["inter_dim"])), int(float(r["expert"])),
                             int(float(r["topk"]))) != (H, INTER, E, TOPK) or "float4" not in r.get("q_dtype_a", "")
                                or int(float(r.get("cu_num") or cu)) != cu):
                            continue
                        trip = (int(float(r["block_m"])), r["kernelName1"].strip(), r["kernelName2"].strip())
                        tok = int(float(r["token"]))
                    except (KeyError, ValueError):
                        continue
                    if trip in seen or ("f16in" in trip[1] and not SWEEP_F16IN):
                        continue
                    seen.add(trip)
                    rows.append((tok, trip))
        rows.sort()
        if rank == 0:
            print(f"RESULT sweep rows ({paths[:1]}, cu {cu}): " + "; ".join(f"tok {t}: bm {b} {k1} + {k2}"
                                                                          for t, (b, k1, k2) in rows), flush=True)
    ev_s, ev_e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def timed(gr):
        for _ in range(3):
            gr.replay()
        torch.cuda.synchronize()
        dist.barrier()
        ev_s.record()
        for _ in range(TIME_REPLAYS):
            gr.replay()
        ev_e.record()
        torch.cuda.synchronize()
        t = torch.tensor([1e3 * ev_s.elapsed_time(ev_e) / TIME_REPLAYS / LAYERS], device=dev)
        dist.all_reduce(t)
        return t.item() / 2

    def layers(fn):
        def run():
            o = None
            for _ in range(LAYERS):
                o = fn()
            return o
        return run

    per_bucket = {}
    for M in SMALL + MS:
        small = M < DA._MIN
        n = M // 2 if M > 1 else 1
        sizes = (n, M - n) if M > 1 else (1, 0)
        pool = torch.cuda.graph_pool_handle()
        x_in = torch.empty(sizes[rank], H, dtype=torch.bfloat16, device=dev)
        tw_in = torch.empty(sizes[rank], TOPK, dtype=torch.float32, device=dev)
        tid_in = torch.empty(sizes[rank], TOPK, dtype=torch.int32, device=dev)

        def new_data(i):
            g = torch.Generator(device=dev).manual_seed(100000 * M + 2 * i + rank)
            x_in.copy_(acts(sizes[rank], g, dev))
            tw, tid = routing(sizes[rank], g)
            tw_in.copy_(tw)
            tid_in.copy_(tid)

        def lay4():
            q, s, ids, wts = disp4(x_in, tw_in, tid_in)
            return moe4(q, s, wts, ids)

        def lay8():
            q, s, ids, wts = disp8(x_in, tw_in, tid_in)
            return moe8(q, s, wts, ids)

        def ag4():
            return disp4(x_in, tw_in, tid_in)[:2]

        with override_forward_context(ctx_for(sizes)):
            new_data(0)
            # fixed gathered inputs for the experts-only graphs
            q4s, s4s, ids4s, wts4s = disp4(x_in, tw_in, tid_in)
            q8s, s8s, ids8s, wts8s = disp8(x_in, tw_in, tid_in)
            fns = [("layer_a4w4", layers(lay4))]
            if not small:
                fns += [("layer_a8w4", layers(lay8)), ("ag_fp4", layers(ag4)),
                        ("exp_a8w4", layers(lambda: moe8(q8s, s8s, wts8s, ids8s))),
                        ("exp_a4w4_default", layers(lambda: moe4(q4s, s4s, wts4s, ids4s)))]
            variants = {}
            if SWEEP and not small:
                ref = moe4(q4s, s4s, wts4s, ids4s)
                ref2 = moe4(q4s, s4s, wts4s, ids4s)
                kdef = KN["last"]
                for tok, trip in rows:
                    ST["tok"] = tok
                    try:
                        o = moe4(q4s, s4s, wts4s, ids4s)
                        torch.cuda.synchronize()
                        kv = KN["last"]
                        err = None
                    except Exception as e:  # noqa: BLE001
                        o, kv, err = None, KN.get("last"), f"{type(e).__name__}: {str(e)[:120]}"
                    finally:
                        ST["tok"] = None
                    d = rel_err(o, ref) if o is not None else float("inf")
                    good = all_ok(err is None and d <= ROW_TOL and bool(torch.isfinite(o.float()).all()))
                    variants[tok] = dict(trip=trip, kn=kv, d=d, err=err, good=good, same=kv == kdef)

                    def fn(tok=tok):
                        ST["tok"] = tok
                        try:
                            return layers(lambda: moe4(q4s, s4s, wts4s, ids4s))()
                        finally:
                            ST["tok"] = None
                    if good:
                        fns.append((f"exp_row_{tok}", fn))
                noise = rel_err(ref2, ref)
            graphs = {}
            with graph_capture(device=dev) as gc:
                for _ in range(2):
                    for _, fn in fns:
                        fn()
                torch.cuda.synchronize()
                DA._st["logged"] = 0
                for name, fn in fns:
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr, pool=pool, stream=gc.stream):
                        o = fn()
                    graphs[name] = (gr, o)
                    torch.cuda.synchronize()
                dist.barrier()
                # replay checks
                gr, o = graphs["layer_a4w4"]
                bad, worst, nzm = 0, 0.0, 0.0
                for i in range(REPLAYS if small else min(REPLAYS, 10)):
                    new_data(i + 1)
                    gr.replay()
                    r1, r2 = lay4(), lay4()
                    d, nz = rel_err(o, r1), rel_err(r2, r1)
                    nzm, worst = max(nzm, nz), max(worst, d)
                    bad += not (d <= 3 * nzm + 1e-2 and bool(torch.isfinite(o.float()).all()))
                ok = all_ok(bad == 0)
                print(f"RESULT replay rank {rank} M {M} ({'stock bf16 + aiter inline quant' if small else 'fp4 passthrough'})"
                      f" MoE layer graph vs eager: rel diff max {worst:.2e}, eager run-to-run max {nzm:.2e}, outside 3x "
                      f"noise (+1e-2) {bad} -> {check(f'replay M {M}', ok)}", flush=True)
                if not small:
                    gr, (qo, so) = graphs["ag_fp4"]
                    bad = 0
                    for i in range(REPLAYS):
                        new_data(500 + i)
                        gr.replay()
                        qe, se, _, _ = disp4(x_in, tw_in, tid_in)
                        bad += not (torch.equal(u8(qo), u8(qe)) and torch.equal(u8(so), u8(se)))
                    ok = all_ok(bad == 0)
                    print(f"RESULT replay rank {rank} M {M} fp4 dispatch graph vs eager: {REPLAYS} replays, mismatches "
                          f"{bad} -> {check(f'replay ag M {M}', ok)}", flush=True)
                tres = {name: timed(graphs[name][0]) for name, _ in fns}
            if rank == 0:
                if small:
                    print(f"RESULT timing M {M} (stock bf16 path): a4w4 layer {tres['layer_a4w4']:.1f} us", flush=True)
                else:
                    msg = (f"RESULT timing M {M} (bucket {bucket(M)}, us/layer): layer (quant + AG + experts) a8w4/fp8 "
                           f"{tres['layer_a8w4']:.1f}, a4w4/fp4 {tres['layer_a4w4']:.1f} "
                           f"({tres['layer_a4w4'] - tres['layer_a8w4']:+.1f}); experts only a8w4 {tres['exp_a8w4']:.1f}, "
                           f"a4w4 default {tres['exp_a4w4_default']:.1f} [{kdef if SWEEP else ''}]")
                    print(msg, flush=True)
                    if SWEEP:
                        for tok, v in sorted(variants.items()):
                            t = tres.get(f"exp_row_{tok}")
                            print(f"RESULT row M {M} tok {tok}: "
                                  + (f"{t:.1f} us ({t - tres['exp_a4w4_default']:+.1f} vs default)" if t is not None
                                     else "not timed")
                                  + f", rel diff vs default {v['d']:.2e} (run-to-run {noise:.1e})"
                                  + (" SAME KERNELS AS DEFAULT" if v["same"] else "")
                                  + (f" BAD/ERROR {v['err'] or ''}" if not v["good"] else "") + f"; {v['kn']}",
                                  flush=True)
                            if t is not None:
                                per_bucket.setdefault(bucket(M), {}).setdefault(tok, []).append(
                                    t - tres["exp_a4w4_default"])
                        per_bucket.setdefault(bucket(M), {}).setdefault("_d", []).append(
                            tres["layer_a4w4"] - tres["layer_a8w4"])
            del graphs
            torch.cuda.synchronize()
            dist.barrier()
    if rank == 0 and SWEEP:
        for b, d in sorted(per_bucket.items()):
            gains = {t: sum(v) / len(v) for t, v in d.items() if t != "_d" and len(v) == len(d["_d"])}
            if not gains:
                continue
            best = min(gains, key=gains.get)
            layer = sum(d["_d"]) / len(d["_d"])
            line = (f"RESULT bucket {b}: a4w4 default layer vs a8w4 {layer:+.1f} us (mean over its M); fastest row tok "
                    f"{best} {gains[best]:+.1f} us vs default -> a4w4 best vs a8w4 {layer + min(0.0, gains[best]):+.1f} us")
            if best != b and gains[best] < -5:
                line += (f"; table: GPU=0 bash scripts/make_dmoe_csv.sh a4map{b}to{best} --act fp4 --map {b}={best}"
                         f" (then DMOE_A4_TAG=a4map{b}to{best}; combine several buckets as --map {b}={best},...)")
            print(line, flush=True)
    DA._counters("test end")
    ok = all_ok(not FAILS)
    if rank == 0:
        print(f"RESULT {'PASS' if ok else 'FAIL'}{'' if ok else ' (rank 0 fails: ' + ', '.join(FAILS) + ')'}", flush=True)
    dist.barrier()
    cm.__exit__(None, None, None)


if __name__ == "__main__":
    main()
