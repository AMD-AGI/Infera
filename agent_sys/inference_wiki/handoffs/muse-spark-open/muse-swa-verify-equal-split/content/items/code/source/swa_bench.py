"""KF2 T5: VERIFY sliding-window attention - incumbent (gqa_verify_splitkv, window 2047, the dispatcher's swa_gqa
config: splits 16 if bs <= 16 else 8, bn 64, 4 warps, 2 stages; aiter_backend.py:252-257) vs the KF2 candidate
(kf2_swa_verify in the overlay file), one GPU.

Inputs: Muse rank shapes (16 Q heads, 2 KV heads, HD 64, BF16 Q, FP8 e4m3 KV in 16-token pages [pages, 16, 2, 64],
k / v descale), 8 verify tokens per request, seqused_k = context + 8. Page-table entries outside each request's window
are set to an out-of-pool page id (a kernel that loads them faults). Correctness: SNR of each arm vs an fp32
reference (dequantized K/V, exact window + causal masks), max abs error; gate = candidate SNR >= incumbent SNR - 0.5 dB
on every case. Timing: one CUDA graph per arm holding ROT calls on ROT disjoint page sets (KV footprint per graph
> 256 MB MALL), replayed REPS times, arms interleaved, median of per-replay time / ROT.
Usage (container): python swa_bench.py --output DIR [--mode check|time|sweep] [--cases ...]
"""
import argparse
import importlib.util
import json
import os
import sys

import logging

import torch

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
p = argparse.ArgumentParser()
p.add_argument("--output", default="/agent-sys-workspace/runtime/results")
p.add_argument("--candidate", default="")
p.add_argument("--mode", default="check")
p.add_argument("--bs", default="16,32,64,96,112,128")
p.add_argument("--reps", type=int, default=30)
p.add_argument("--rot", type=int, default=8)
p.add_argument("--configs", default="")
p.add_argument("--label", default="run")
a = p.parse_args()
os.makedirs(a.output, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["SGLANG_MAINTAINER_KF2_SWA_VERIFY"] = "1"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


inc = load("kf2_swa_pristine", os.path.join(HERE, "gqa_verify_splitkv.pristine.py"))
cand = load("kf2_swa_cand", os.path.join(HERE, "gqa_verify_splitkv.kf2swa.py"))
dev = "cuda"
WINDOW, PAGE, H, HKV, D = 2047, 16, 16, 2, 64
FP8 = torch.float8_e4m3fn
SCALE = 0.125
POOL_PAGES = 600_000  # K and V 2 KB per page each -> 1.23 GB each
torch.manual_seed(0)
Kp = (torch.randn(POOL_PAGES, PAGE, HKV, D, device=dev) * 2).to(FP8)
Vp = (torch.randn(POOL_PAGES, PAGE, HKV, D, device=dev) * 2).to(FP8)
k_desc = torch.tensor([0.5], device=dev)
v_desc = torch.tensor([0.75], device=dev)
BAD = POOL_PAGES + 1_000_000


def make_case(bs, kind, gen, page_perm, offset):
    if kind == "served":
        lens = torch.randint(2100, 250_000, (bs,), generator=gen)
    elif kind == "shortmix":
        lens = torch.randint(2100, 250_000, (bs,), generator=gen)
        short = torch.rand(bs, generator=gen) < 0.25
        lens[short] = torch.randint(8, 2056, (int(short.sum()),), generator=gen)
    elif kind == "equal":
        lens = torch.full((bs,), 131072)
    elif kind == "edge":
        base = torch.tensor([8, 9, 15, 16, 17, 63, 64, 65, 2046, 2047, 2048, 2054, 2055, 2056, 2111, 2112, 4096, 4103])
        lens = base[torch.arange(bs) % len(base)]
    else:
        raise ValueError(kind)
    maxpages = int((lens.max() + PAGE - 1) // PAGE)
    table = torch.full((bs, maxpages), BAD, dtype=torch.int32)
    used = offset
    for i in range(bs):
        L = int(lens[i])
        low = max(L - 8 - WINDOW + 1, 0)
        p0, p1 = low // PAGE, (L + PAGE - 1) // PAGE
        n = p1 - p0
        table[i, p0:p1] = page_perm[used:used + n]
        used += n
    q = torch.randn(bs * 8, H, D, generator=gen).to(dev, torch.bfloat16)
    return q, lens.to(dev, torch.int32), table.to(dev), used


def reference(q, lens, table):
    out = torch.empty(q.shape, dtype=torch.float32, device=dev)
    for i in range(lens.numel()):
        L = int(lens[i])
        ctx = L - 8
        low = max(ctx - WINDOW + 1, 0)
        pos = torch.arange(low, L, device=dev)
        pages = table[i, pos // PAGE].long()
        kk = Kp[pages, pos % PAGE].float() * k_desc  # [n, 2, 64]
        vv = Vp[pages, pos % PAGE].float() * v_desc
        qq = q[i * 8:(i + 1) * 8].float()  # [8, 16, 64]
        for h in range(H):
            s = qq[:, h] @ kk[:, h // 8].T * SCALE  # [8, n]
            absq = ctx + torch.arange(8, device=dev)[:, None]
            m = (pos[None, :] <= absq) & (absq - pos[None, :] < WINDOW)
            s = torch.where(m, s, float("-inf"))
            out[i * 8:(i + 1) * 8, h] = torch.softmax(s, -1) @ vv[:, h // 8]
    return out


def run_inc(q, lens, table, out):
    bs = lens.numel()
    cu = torch.arange(0, bs * 8 + 1, 8, device=dev, dtype=torch.int32)
    inc.gqa_verify_splitkv(q, Kp, Vp, out, cu, lens, table, SCALE, WINDOW, k_desc, v_desc,
                           splits=16 if bs <= 16 else 8, bn=64, num_warps=4, num_stages=2)


def run_cand(q, lens, table, out, cfg=None):
    if cfg and cfg[0] == 0:
        # fused one-program-per-request variant (research copy only): 0:BN:W:num_warps:num_stages:nonk
        cand.kf2_swa_fused(q, Kp, Vp, out, lens, table, SCALE, WINDOW, k_desc, v_desc, bn=cfg[1], w=cfg[2],
                           num_warps=cfg[3], num_stages=cfg[4], nonk=cfg[5])
        return
    kw = {}
    if cfg:
        kw = dict(nprog=cfg[0], bn=cfg[1], num_warps=cfg[2], num_stages=cfg[3], nonk=cfg[4], pf=cfg[5], kt=cfg[6] if len(cfg) > 6 else 0, probe=cfg[7] if len(cfg) > 7 else 0)
    cand.kf2_swa_verify(q, Kp, Vp, out, lens, table, SCALE, WINDOW, k_desc, v_desc, **kw)


def run_wrapper(q, lens, table, out):
    bs = lens.numel()
    cu = torch.arange(0, bs * 8 + 1, 8, device=dev, dtype=torch.int32)
    cand.gqa_verify_splitkv(q, Kp, Vp, out, cu, lens, table, SCALE, WINDOW, k_desc, v_desc,
                            splits=16 if bs <= 16 else 8, bn=64, num_warps=4, num_stages=2)


def snr(x, ref):
    e = (x.float() - ref).pow(2).sum().item()
    return 10 * torch.log10(torch.tensor(ref.pow(2).sum().item() / max(e, 1e-30))).item()


CHECK_CFG = tuple(int(v) for v in a.configs.split(",")[0].split(":")) if (a.mode == "check" and a.configs) else None
res = []
perm = torch.randperm(POOL_PAGES, generator=torch.Generator().manual_seed(1)).to(torch.int32)
bss = [int(x) for x in a.bs.split(",")]
if a.mode == "check":
    for kind in ("served", "shortmix", "equal", "edge"):
        for bs in bss:
            gen = torch.Generator().manual_seed(bs * 7 + len(kind))
            q, lens, table, _ = make_case(bs, kind, gen, perm, 0)
            ref = reference(q, lens, table)
            o_i = torch.empty(q.shape, dtype=torch.bfloat16, device=dev)
            o_c = torch.empty_like(o_i)
            o_w = torch.empty_like(o_i)
            run_inc(q, lens, table, o_i)
            run_cand(q, lens, table, o_c, cfg=CHECK_CFG)
            run_wrapper(q, lens, table, o_w)
            torch.cuda.synchronize()
            rec = {"kind": kind, "bs": bs, "snr_inc": snr(o_i, ref), "snr_cand": snr(o_c, ref),
                   "maxerr_inc": (o_i.float() - ref).abs().max().item(),
                   "maxerr_cand": (o_c.float() - ref).abs().max().item(),
                   "finite_cand": bool(torch.isfinite(o_c).all()),
                   "wrapper_equals_cand": bool(torch.equal(o_w, o_c))}
            # switch off -> the overlay's entry point is the incumbent, bitwise; window 0 (full layers) stays the
            # incumbent with the switch on; NaN-poisoned scratch leaves the candidate output unchanged
            o_off = torch.empty_like(o_i)
            cand._KF2_SWA = False
            run_wrapper(q, lens, table, o_off)
            cand._KF2_SWA = True
            cu = torch.arange(0, bs * 8 + 1, 8, device=dev, dtype=torch.int32)
            f_i = torch.empty_like(o_i)
            f_w = torch.empty_like(o_i)
            fl = torch.clamp(lens, max=table.shape[1] * PAGE)
            ftab = torch.where(table == BAD, torch.zeros_like(table), table)
            inc.gqa_verify_splitkv(q, Kp, Vp, f_i, cu, fl, ftab, SCALE, 0, k_desc, v_desc, splits=8, bn=64,
                                   num_warps=4, num_stages=2)
            cand.gqa_verify_splitkv(q, Kp, Vp, f_w, cu, fl, ftab, SCALE, 0, k_desc, v_desc, splits=8, bn=64,
                                    num_warps=4, num_stages=2)
            o_p = torch.empty_like(o_i)
            cand._KF2_SWA_POISON = True
            run_cand(q, lens, table, o_p, cfg=CHECK_CFG)
            cand._KF2_SWA_POISON = False
            torch.cuda.synchronize()
            rec["off_equals_pristine"] = bool(torch.equal(o_off, o_i))
            rec["full_window0_equals_pristine"] = bool(torch.equal(f_w, f_i))
            rec["poison_equal"] = bool(torch.equal(o_p, o_c))
            rec["gate"] = (rec["finite_cand"] and rec["snr_cand"] >= rec["snr_inc"] - 0.5 and rec["off_equals_pristine"]
                           and rec["full_window0_equals_pristine"] and rec["poison_equal"])
            print(json.dumps(rec), flush=True)
            res.append(rec)
elif a.mode == "compile":
    # compile one config on a small case (run in a subprocess by sweep: a Triton/LLVM abort kills only this)
    gen = torch.Generator().manual_seed(0)
    q, lens, table, _ = make_case(int(a.bs.split(",")[0]), "served", gen, perm, 0)
    o = torch.empty(q.shape, dtype=torch.bfloat16, device=dev)
    run_cand(q, lens, table, o, cfg=tuple(int(v) for v in a.configs.split(":")))
    torch.cuda.synchronize()
elif a.mode in ("time", "sweep"):
    import subprocess
    cfgs = [None] if not a.configs else [tuple(int(v) for v in c.split(":")) for c in a.configs.split(",")]
    good = []
    for c in cfgs:
        if c is None:
            good.append(c)
            continue
        rc = subprocess.run([sys.executable, os.path.abspath(__file__), "--mode", "compile", "--bs", a.bs.split(",")[0],
                             "--configs", ":".join(map(str, c)), "--output", a.output],
                            capture_output=True, text=True)
        if rc.returncode == 0:
            good.append(c)
        else:
            err = (rc.stderr or "")[-300:]
            print(json.dumps({"arm": f"cand{c}", "compile_error": err}), flush=True)
            res.append({"arm": f"cand{c}", "compile_error": err})
    cfgs = good
    for bs in bss:
        gen = torch.Generator().manual_seed(bs)
        sets, off = [], 0
        for _ in range(a.rot):
            q, lens, table, off = make_case(bs, "served", gen, perm, off)
            sets.append((q, lens, table, torch.empty(q.shape, dtype=torch.bfloat16, device=dev)))
        arms = [("inc", lambda s: run_inc(*s))] + [
            (f"cand{c if c else cand._KF2_SWA_CONFIG}", (lambda c: (lambda s: run_cand(*s, cfg=c)))(c)) for c in cfgs]
        graphs = {}
        ok_arms = []
        for name, fn in arms:
            try:
                for s in sets:
                    fn(s)  # compile / warm
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    for s in sets:
                        fn(s)
                graphs[name] = g
                ok_arms.append((name, fn))
            except Exception as e:  # e.g. Triton OutOfResources for a config: report and skip
                print(json.dumps({"bs": bs, "arm": name, "error": repr(e)[:300]}), flush=True)
                res.append({"bs": bs, "arm": name, "error": repr(e)[:300]})
        arms = ok_arms
        times = {n: [] for n, _ in arms}
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(a.reps):
            for name, _ in arms:
                st.record()
                graphs[name].replay()
                en.record()
                en.synchronize()
                times[name].append(st.elapsed_time(en) * 1000 / a.rot)
        kv_bytes = sum(int(((s[1] - torch.clamp(s[1] - 8 - WINDOW + 1, min=0))).sum()) for s in sets) / a.rot * 256
        base = sorted(times["inc"])[a.reps // 2]
        for name, _ in arms:
            med = sorted(times[name])[a.reps // 2]
            rec = {"bs": bs, "arm": name, "us_median": med, "us_min": min(times[name]), "ratio_vs_inc": med / base,
                   "kv_MB_per_call": kv_bytes / 1e6, "TBps": kv_bytes / med / 1e6}
            print(json.dumps(rec), flush=True)
            res.append(rec)
        del graphs
if a.mode == "prof":
    # per-kernel device times (torch.profiler), each arm called 10x on rotated sets, after warmup
    cfgs = [None] if not a.configs else [tuple(int(v) for v in c.split(":")) for c in a.configs.split(",")]
    for bs in bss:
        gen = torch.Generator().manual_seed(bs)
        sets, off = [], 0
        for _ in range(a.rot):
            q, lens, table, off = make_case(bs, "served", gen, perm, off)
            sets.append((q, lens, table, torch.empty(q.shape, dtype=torch.bfloat16, device=dev)))
        arms = [("inc", lambda s: run_inc(*s))] + [
            (f"cand{c}", (lambda c: (lambda s: run_cand(*s, cfg=c)))(c)) for c in cfgs]
        for name, fn in arms:
            for s_ in sets:
                fn(s_)
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                for _ in range(2):
                    for s_ in sets:
                        fn(s_)
                torch.cuda.synchronize()
            agg = {}
            for e in prof.events():
                if e.device_type == torch.autograd.DeviceType.CUDA:
                    agg.setdefault(e.name, []).append(e.device_time)
            rec = {"bs": bs, "arm": name, "kernels": {k: [len(v), sorted(v)[len(v) // 2]] for k, v in agg.items()}}
            print(json.dumps(rec), flush=True)
            res.append(rec)
if a.mode not in ("none", "compile"):
    json.dump(res, open(os.path.join(a.output, f"swa_{a.mode}_{a.label}.json"), "w"), indent=1)
    print("DONE", flush=True)
