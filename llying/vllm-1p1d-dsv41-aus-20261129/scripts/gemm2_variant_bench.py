"""Microbenchmark of aiter FlyDSL a4w4 MoE stage-2 (gemm2) variants for DeepSeek-V4.1-Flash prefill on MI355X.

Shape per rank (TP2 MoE): hidden 5120, inter 1152, 384 experts, top-6, MXFP4 weights + MXFP4 activations (separated
gate/up, shuffled exactly like vLLM's use_separated_a4w4 path), bf16 output, swiglu_limit 10.

It calls aiter.fused_moe end to end (sorting + quant + gemm1 + gemm2 [+ reduce]) and swaps only the stage-2 kernel name
(or the whole tuned row) by wrapping aiter.fused_moe._make_mxfp4_metadata, the function that turns the tuned CSV row into
the MOEMetadata (stage1/stage2 partials). Per variant: total time (CUDA events, median of N), per-kernel device time from
torch.profiler, and the max relative diff of the MoE output vs. the baseline (currently tuned) variant.

Usage (inside the engine image): python3 gemm2_variant_bench.py --tokens 32768,20000 [--variants a,b,...] [--skew 0.6]
A variant is either a kernelName2 suffix after 'flydsl_moe2_layout_afp4_wfp4_bf16_' (e.g. t128x256x128_atomic_sbm128),
'ENV:K=V[;K=V]|<kn2 suffix>' to set aiter env knobs (MXFP4_G2_*) for that variant, or
'ROW:<block_m>|<kernelName1>|<kn2 suffix>' to replace the whole row (gemm1 too).
"""
import argparse
import os
import statistics
import sys
import time

import torch

KN2_PREFIX = "flydsl_moe2_layout_afp4_wfp4_bf16_"
BASE = "t128x128x128_atomic_sbm128"
DEFAULT_VARIANTS = [
    BASE,
    "t128x256x128_atomic_sbm128",
    "t128x512x128_atomic_sbm128",
    "t128x128x128_atomic_nt_sbm128",
    "t128x256x128_atomic_nt_sbm128",
    "t128x128x128_atomic_persist_sbm128",
    "t128x256x128_atomic_persist_sbm128",
    "t64x128x128_atomic_sbm128",
    "t64x256x128_atomic_sbm128",
    "t64x512x128_atomic_sbm128",
    "t64x256x128_atomic_nt_sbm128",
    "t32x256x128_atomic_sbm128",
    "t32x512x128_atomic_sbm128",
    "t128x128x128_atomic_sbm128_sp0",
    "t128x128x128_atomic_sbm128_sp401",
    "t128x128x128_atomic_sbm128_sp802",
    "t128x128x128_atomic_sbm128_sp804",
    "t128x128x128_reduce_sbm128",
    "t128x256x128_reduce_sbm128",
    "t128x128x128_scatter_sbm128",
    "t128x256x128_scatter_sbm128",
]

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", default="32768,20000")
ap.add_argument("--variants", default=",".join(DEFAULT_VARIANTS))
ap.add_argument("--skew", type=float, default=0.6, help="lognormal sigma of expert popularity (0 = uniform)")
ap.add_argument("--iters", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--mode", default="stage2", choices=["stage2", "e2e"],
                help="stage2: capture the baseline stage-2 inputs once and time only the stage-2 call per variant, "
                     "round-robin over variants (robust to drift); e2e: whole fused_moe per variant + profiler")
ap.add_argument("--reps", type=int, default=30)
ap.add_argument("--nbuf", type=int, default=4, help="stage2 mode: rotate over this many separately allocated output "
                "buffers per variant (atomic-add throughput depends on the buffer's physical placement)")
args = ap.parse_args()

import aiter  # noqa: E402
import aiter.fused_moe as fm  # noqa: E402
from aiter import ActivationType, QuantType, dtypes  # noqa: E402
from aiter.ops.shuffle import shuffle_scale, shuffle_weight  # noqa: E402

dev = torch.device("cuda")
torch.manual_seed(args.seed)
E, H, I, TOPK = 384, 5120, 1152, 6

# ---- weights (random MXFP4, vLLM a4w4-separated layout) ----
def rand_fp4(shape):
    return torch.randint(0, 256, shape, dtype=torch.uint8, device=dev)

def rand_e8m0(shape, lo, hi):
    return torch.randint(lo, hi + 1, shape, dtype=torch.uint8, device=dev)

w13 = rand_fp4((E, 2 * I, H // 2))
w2 = rand_fp4((E, H, I // 2))
w13_s = rand_e8m0((E, 2 * I, H // 32), 119, 121)  # ~2^-7 .. 2^-6
w2_s = rand_e8m0((E, H, I // 32), 119, 121)
w13 = shuffle_weight(w13.view(dtypes.fp4x2), is_guinterleave=False, gate_up=True)
w2 = shuffle_weight(w2.view(dtypes.fp4x2), is_guinterleave=False, gate_up=False)
w13_s = shuffle_scale(w13_s.view(dtypes.fp8_e8m0).reshape(-1, H // 32), E, False, True)
w2_s = shuffle_scale(w2_s.view(dtypes.fp8_e8m0).reshape(-1, I // 32), E, False, False)
w13.is_shuffled = True
w2.is_shuffled = True

# ---- variant override hook ----
OVR = {"kn2": None, "row": None}
_orig_make = fm._make_mxfp4_metadata
SEEN = []

def _make(kernel_name1, kernel_name2, gate_mode, ksplit, **kw):
    SEEN.append((kernel_name1, kernel_name2, kw.get("block_m")))
    if OVR["row"] is not None:
        bm, kn1, kn2 = OVR["row"]
        kernel_name1, kernel_name2, kw["block_m"] = kn1, kn2, bm
    elif OVR["kn2"] is not None:
        kernel_name2 = OVR["kn2"]
    return _orig_make(kernel_name1, kernel_name2, gate_mode, ksplit, **kw)

fm._make_mxfp4_metadata = _make

def clear_caches():
    for name in ("get_2stage_cfgs",):
        f = getattr(fm, name, None)
        if hasattr(f, "cache_clear"):
            f.cache_clear()

def make_routing(M):
    if args.skew > 0:
        pop = torch.exp(args.skew * torch.randn(E, device=dev))
    else:
        pop = torch.ones(E, device=dev)
    ids = torch.multinomial(pop.expand(M, E), TOPK, replacement=False).to(torch.int32)
    w = torch.softmax(torch.randn(M, TOPK, device=dev), dim=-1).float()
    cnt = torch.bincount(ids.flatten().long(), minlength=E).float()
    print(f"  routing M={M}: per-expert rows mean {cnt.mean():.0f} max {cnt.max():.0f} min {cnt.min():.0f}", flush=True)
    return ids, w

def run(x, ids, w):
    return fm.fused_moe(
        x, w13, w2, w, ids, None, ActivationType.Silu, QuantType.per_1x32, False, w13_s, w2_s,
        gate_mode="separated", quant_dtype_a=dtypes.fp4x2, swiglu_limit=10.0,
    )

def kernel_times(fn, n=5):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
    agg = {}
    for e in prof.events():
        if e.device_type is not None and str(e.device_type).endswith("CUDA") and e.device_time_total > 0:
            agg[e.name] = agg.get(e.name, 0.0) + e.device_time_total
    return {k: v / n for k, v in sorted(agg.items(), key=lambda kv: -kv[1])}

def parse_variant(v):
    env, row, kn2 = {}, None, v
    if v.startswith("ENV:"):
        spec, kn2 = v[4:].split("|", 1)
        env = dict(kv.split("=", 1) for kv in spec.split(";"))
    elif v.startswith("ROW:"):
        bm, kn1, kn2s = v[4:].split("|")
        row = (int(bm), kn1, KN2_PREFIX + kn2s)
        kn2 = None
    return env, row, (KN2_PREFIX + kn2) if kn2 else None

def stage2_mode():
    import aiter.ops.flydsl.kernels.mxmoe_dispatcher  # noqa: F401
    orig_w = fm._flydsl_v2_stage2_wrapper
    CAP = {}

    def cap_wrapper(**kw):
        if "kw" not in CAP:
            CAP["kw"] = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in kw.items()}
        return orig_w(**kw)

    variants = args.variants.split(",")
    if BASE not in variants:
        variants = [BASE] + variants
    summary = []
    for M in [int(t) for t in args.tokens.split(",")]:
        print(f"== tokens {M}", flush=True)
        x = torch.randn(M, H, dtype=torch.bfloat16, device=dev)
        ids, w = make_routing(M)
        OVR["kn2"], OVR["row"] = None, None
        clear_caches()
        CAP.clear()
        fm._flydsl_v2_stage2_wrapper = cap_wrapper
        run(x, ids, w)
        torch.cuda.synchronize()
        fm._flydsl_v2_stage2_wrapper = orig_w
        kw0 = CAP["kw"]
        print(f"  captured stage2 kernelName={kw0['kernelName']} inter_states {tuple(kw0['inter_states'].shape)} "
              f"out {tuple(kw0['out'].shape)} reverse_sorted={'set' if kw0.get('reverse_sorted') is not None else None}",
              flush=True)
        kt = kernel_times(lambda: run(x, ids, w), n=10)
        g1 = sum(t for k, t in kt.items() if "gemm1" in k)
        g2p = sum(t for k, t in kt.items() if "gemm2" in k)
        print(f"  e2e profile (baseline, 10 iters): gemm1 {g1:.1f} us  gemm2 {g2p:.1f} us  all kernels {sum(kt.values()):.1f} us",
              flush=True)
        outs, ok = {}, []
        for v in variants:
            env, row, kn2 = parse_variant(v)
            if row is not None:
                continue
            kw = dict(kw0)
            kw["kernelName"] = kn2
            kw["out"] = torch.zeros_like(kw0["out"])
            kw["_bufs"] = [kw["out"]] + [torch.zeros_like(kw0["out"]) for _ in range(args.nbuf - 1)]
            saved = {k: os.environ.get(k) for k in env}
            os.environ.update(env)
            try:
                orig_w(**{k: x for k, x in kw.items() if k != "_bufs"})
                torch.cuda.synchronize()
                outs[v] = kw["out"].clone()
                ok.append((v, env, kw))
            except Exception as exc:  # noqa: BLE001
                print(f"  {v:55s} FAILED: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
            for k, val in saved.items():
                os.environ.pop(k, None) if val is None else os.environ.__setitem__(k, val)
        times = {v: [] for v, _, _ in ok}
        bt = {v: [[] for _ in range(args.nbuf)] for v, _, _ in ok}
        for rep in range(args.reps + 3):
            for v, env, kw in ok:
                saved = {k: os.environ.get(k) for k in env}
                os.environ.update(env)
                bi = rep % args.nbuf
                call = {k: x for k, x in kw.items() if k != "_bufs"}
                call["out"] = kw["_bufs"][bi]
                call["out"].zero_()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); orig_w(**call); b.record(); b.synchronize()
                if rep >= 3:
                    times[v].append(a.elapsed_time(b) * 1e3)
                    bt[v][bi].append(a.elapsed_time(b) * 1e3)
                for k, val in saved.items():
                    os.environ.pop(k, None) if val is None else os.environ.__setitem__(k, val)
        ref = outs[BASE].float()
        base_med = statistics.median(times[BASE])
        for v, _, _ in ok:
            t = sorted(times[v])
            med = statistics.median(t)
            d = (outs[v].float() - ref).abs()
            rel = (d.max() / ref.abs().max()).item()
            l2 = (d.norm() / ref.norm()).item()
            nan = bool(torch.isnan(outs[v]).any())
            print(f"  {v:55s} stage2 med {med:7.1f} us (p10 {t[len(t)//10]:7.1f} p90 {t[9*len(t)//10]:7.1f})  "
                  f"x{base_med/med:.3f}  perbuf [{' '.join('%.0f' % statistics.median(q) for q in bt[v] if q)}]  maxrel {rel:.2e} l2rel {l2:.2e}{' NaN!' if nan else ''}", flush=True)
            summary.append((M, v, med, base_med / med, rel))
    print("== summary (tokens, variant, stage2_med_us, speedup_vs_base, maxrel)")
    for r in summary:
        print("  %6d %-55s %8.1f x%.3f %.2e" % r)


if args.mode == "stage2":
    stage2_mode()
    sys.exit(0)

results = []
for M in [int(t) for t in args.tokens.split(",")]:
    print(f"== tokens {M}", flush=True)
    x = torch.randn(M, H, dtype=torch.bfloat16, device=dev)
    ids, w = make_routing(M)
    ref = None
    variants = args.variants.split(",")
    if BASE not in variants:
        variants = [BASE] + variants
    for v in variants:
        env, row, kn2 = parse_variant(v)
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        OVR["kn2"], OVR["row"] = kn2, row
        clear_caches()
        SEEN.clear()
        t0 = time.time()
        try:
            out = run(x, ids, w).clone()
            torch.cuda.synchronize()
        except Exception as exc:  # noqa: BLE001
            print(f"  {v:55s} FAILED: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
            for k, val in saved.items():
                os.environ.pop(k, None) if val is None else os.environ.__setitem__(k, val)
            continue
        tc = time.time() - t0
        if v == BASE:
            ref = out
            print(f"  tuned row seen by hook: {SEEN[:1]}", flush=True)
        for _ in range(3):
            run(x, ids, w)
        torch.cuda.synchronize()
        ts = []
        for _ in range(args.iters):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); run(x, ids, w); b.record(); b.synchronize()
            ts.append(a.elapsed_time(b) * 1e3)
        kt = kernel_times(lambda: run(x, ids, w))
        g1 = sum(t for k, t in kt.items() if "gemm1" in k)
        g2 = sum(t for k, t in kt.items() if "gemm2" in k)
        tot_k = sum(kt.values())
        rel = float("nan")
        if ref is not None:
            d = (out.float() - ref.float()).abs()
            rel = (d.max() / ref.float().abs().max()).item()
            mrel = (d.norm() / ref.float().norm()).item()
            nan = bool(torch.isnan(out).any())
        else:
            mrel, nan = float("nan"), False
        med = statistics.median(ts)
        print(f"  {v:55s} e2e {med:8.1f} us  gemm1 {g1:7.1f}  gemm2 {g2:7.1f}  allk {tot_k:8.1f}  "
              f"maxrel {rel:.2e} l2rel {mrel:.2e}{' NaN!' if nan else ''}  (first call {tc:.1f}s)", flush=True)
        top = [f"{k[:110]}={t:.0f}" for k, t in list(kt.items())[:6]]
        print("     kernels: " + " | ".join(top), flush=True)
        results.append((M, v, med, g1, g2, rel))
        for k, val in saved.items():
            os.environ.pop(k, None) if val is None else os.environ.__setitem__(k, val)

print("== summary (tokens, variant, e2e_us, gemm1_us, gemm2_us, maxrel)")
for r in results:
    print("  %6d %-55s %8.1f %7.1f %7.1f %.2e" % r)
