#!/usr/bin/env python3
"""Test of instr/d_topk_single.py (vllm#65742 backport: DSV4 routed top-k as the Triton dsv4_topk on gfx950).

One GPU, engine image (scripts/decode_backport_test.sh <name> d_topk_single_test.py). Decode shapes: 384 experts, top-6,
renormalize, routed_scaling_factor RSF (default 1.5), fp32 logits + fp32 correction bias, M rows = requests x 5 (k=4)
per rank: 1 .. 4096 (our c896 steady state ~1,300 local rows; 2,600 if routing sees both DP ranks' rows).

  A. patch: d_topk_single loaded, dsv4_topk module has the kernel, fused_topk_bias is the wrapper and takes the fast
     path with VLLM_ROCM_USE_AITER_MOE=1 (call counter), hash / 128-expert top-3 calls stay on the original.
  B. numerics vs the current kernel (vllm_topk_softplus_sqrt -> HIP topkGatingSoftplusSqrt) and an fp64 torch reference,
     for N(0,2^2), N(0,12^2) and near-tie 0.5+N(0,1e-3^2) logits, int32 and int64 ids: rows with the same expert set;
     rows whose set differs must only swap experts whose fp64 selection scores are within TIE_REL (default 5e-7,
     ~4 fp32 ulp); weights (aligned by expert id) max abs diff <= 2e-6. FAIL on any non-tie difference.
  C. padding rows (is_padding mask, as get_moe_padding_mask gives under graphs): -1 / 0 from both kernels.
  D. graph: fused_topk_bias captured in a CUDA graph, replay == eager (torch.equal), on fresh inputs copied in place.
  E. timing: one graph of LAYERS (40) calls with their own logits per M in TIME_MS, best of ROUNDS x REPS replays,
     us per call, HIP vs Triton; the step saving estimate = 40 x delta.
Env: MS, TIME_MS, RSF, TIE_REL, LAYERS, REPS, ROUNDS.
"""
import os
import sys

os.environ.update(VLLM_ROCM_USE_AITER="1", VLLM_ROCM_USE_AITER_MOE="1", VPD_D_TOPK1="1")
sys.path.insert(0, "/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/instr")
import d_topk_single  # noqa: E402,F401  (installs the import hook before vLLM's router modules load)

import torch  # noqa: E402

E, TOPK = 384, 6
RSF = float(os.environ.get("RSF", "1.5"))
TIE_REL = float(os.environ.get("TIE_REL", "5e-7"))
MS = [int(s) for s in os.environ.get("MS", "1,5,40,260,520,1300,1500,2048,2600,4096").split(",")]
TIME_MS = [int(s) for s in os.environ.get("TIME_MS", "260,1300,2600").split(",")]
LAYERS = int(os.environ.get("LAYERS", "40"))
REPS = int(os.environ.get("REPS", "20"))
ROUNDS = int(os.environ.get("ROUNDS", "7"))
dev = torch.device("cuda")
fails = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        fails.append(msg)


from vllm.model_executor.layers.fused_moe.router import dsv4_topk as dmod  # noqa: E402
from vllm.model_executor.layers.fused_moe.router import fused_topk_bias_router as rmod  # noqa: E402
from vllm._aiter_ops import rocm_aiter_ops  # noqa: E402
import vllm._custom_ops as ops  # noqa: E402

print(f"device {torch.cuda.get_device_name()}  torch {torch.__version__}", flush=True)
# ---- A
check(getattr(dmod, "_dsv4_topk_kernel", None) is not None, "A: _dsv4_topk_kernel defined on this platform")
check(getattr(dmod, "_vpd_orig_can_use_dsv4_topk", None) is not None, "A: can_use_dsv4_topk patched")
check(hasattr(rmod.fused_topk_bias, "_vpd_orig"), "A: fused_topk_bias is the d_topk_single wrapper")
check(rocm_aiter_ops.is_fused_moe_enabled(), "A: AITER fused MoE enabled (the branch our decode takes)")
st = d_topk_single._st


def current(logits, bias, idt):
    m = logits.shape[0]
    w = torch.empty(m, TOPK, dtype=torch.float32, device=dev)
    i = torch.empty(m, TOPK, dtype=idt, device=dev)
    t = torch.empty(m, TOPK, dtype=torch.int32, device=dev)
    return rmod.vllm_topk_softplus_sqrt(w, i, t, logits, True, bias, None, None, RSF)


def new(logits, bias, idt):
    return rmod.fused_topk_bias(logits, logits, "sqrtsoftplus", bias, TOPK, True, indices_type=idt,
                                routed_scaling_factor=RSF)


def ref64(logits, bias):
    x = logits.double()
    s = torch.sqrt(torch.nn.functional.softplus(x))
    sel = s + bias.double()
    return sel


f0 = st["fast"]
x = torch.randn(64, E, device=dev)
b = torch.randn(E, device=dev) * 0.1
new(x, b, torch.int32)
check(st["fast"] == f0 + 1, "A: AITER-branch sqrtsoftplus call went to dsv4_topk")
o0 = st["orig"]
xs = torch.randn(64, 128, device=dev)
try:
    rmod.fused_topk_bias(xs, xs, "sqrtsoftplus", torch.randn(128, device=dev), 3, True, routed_scaling_factor=RSF)
except Exception as e:  # noqa: BLE001
    print(f"     (128-expert top-3 original path raised {e!r}; only the routing decision is checked)")
check(st["orig"] == o0 + 1, "A: 128-expert top-3 (DSpark draft gate shape) stays on the original function")

# ---- B
torch.manual_seed(0)
for dist in ("n2", "n12", "tie"):
    for idt in (torch.int32, torch.int64):
        tot = same = reorder = tie = bad = 0
        wmax = 0.0
        for m in MS:
            if dist == "n2":
                logits = torch.randn(m, E, device=dev) * 2
            elif dist == "n12":
                logits = torch.randn(m, E, device=dev) * 12
            else:
                logits = 0.5 + torch.randn(m, E, device=dev) * 1e-3
            bias = (torch.randn(E, device=dev) * 0.05).contiguous()
            wc, ic = current(logits, bias, idt)
            wn, inn = new(logits, bias, idt)
            torch.cuda.synchronize()
            sel = ref64(logits, bias)
            sc, pc = ic.long().sort(dim=1)
            sn, pn = inn.long().sort(dim=1)
            eq_set = (sc == sn).all(dim=1)
            eq_ord = (ic.long() == inn.long()).all(dim=1)
            tot += m
            same += int(eq_ord.sum())
            reorder += int((eq_set & ~eq_ord).sum())
            for r in (~eq_set).nonzero().flatten().tolist():
                a = set(sc[r].tolist()) ^ set(sn[r].tolist())
                vals = sel[r, list(a)]
                kth = torch.topk(sel[r], TOPK).values[-1]
                rel = float((vals - kth).abs().max() / kth.abs().clamp_min(1e-30))
                if rel <= TIE_REL:
                    tie += 1
                else:
                    bad += 1
                    if bad <= 3:
                        print(f"     M {m} row {r}: cur {sc[r].tolist()} new {sn[r].tolist()} rel gap {rel:.3g}")
            if eq_set.any():
                wcs = wc.gather(1, pc)[eq_set]
                wns = wn.gather(1, pn)[eq_set]
                wmax = max(wmax, float((wcs - wns).abs().max()))
        print(f"     B {dist} {str(idt)[6:]}: rows {tot}, identical {same}, same set other order {reorder}, "
              f"near-tie swaps {tie}, other swaps {bad}, max |dw| {wmax:.3g}")
        check(bad == 0, f"B: {dist} {str(idt)[6:]} ids differ only at near-ties (<= {TIE_REL:g} rel)")
        check(wmax <= 2e-6, f"B: {dist} {str(idt)[6:]} weights within 2e-6")

# ---- C
m = 1300
logits = torch.randn(m, E, device=dev) * 2
bias = (torch.randn(E, device=dev) * 0.05).contiguous()
pad = torch.zeros(m, dtype=torch.bool, device=dev)
pad[1000:] = True
w1 = torch.empty(m, TOPK, dtype=torch.float32, device=dev)
i1 = torch.empty(m, TOPK, dtype=torch.int32, device=dev)
t1 = torch.empty(m, TOPK, dtype=torch.int32, device=dev)
ops.topk_hash_softplus_sqrt(w1, i1, t1, logits, True, RSF, bias, None, None, is_padding=pad)
w2, i2 = dmod.dsv4_topk(logits, bias, torch.int32, RSF, is_padding=pad)
torch.cuda.synchronize()
check(bool((i1[pad] == -1).all() and (w1[pad] == 0).all()), "C: HIP kernel padding rows -1 / 0")
check(bool((i2[pad] == -1).all() and (w2[pad] == 0).all()), "C: dsv4_topk padding rows -1 / 0")
check(bool((i1[~pad].sort(1).values == i2[~pad].sort(1).values).float().mean() > 0.999), "C: live rows agree")

# ---- D
for m in (5, 1300, 2600):
    logits = torch.randn(m, E, device=dev) * 2
    bias = (torch.randn(E, device=dev) * 0.05).contiguous()
    new(logits, bias, torch.int32)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        wg, ig = new(logits, bias, torch.int32)
    logits.copy_(torch.randn(m, E, device=dev) * 2)
    g.replay()
    we, ie = new(logits, bias, torch.int32)
    torch.cuda.synchronize()
    check(torch.equal(wg, we) and torch.equal(ig, ie), f"D: graph replay == eager at M {m}")


# ---- E
def bench(fn, m):
    xs = [torch.randn(m, E, device=dev) * 2 for _ in range(LAYERS)]
    bs = [(torch.randn(E, device=dev) * 0.05).contiguous() for _ in range(LAYERS)]
    for x, b in zip(xs, bs):
        fn(x, b, torch.int32)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for x, b in zip(xs, bs):
            fn(x, b, torch.int32)
    g.replay()
    torch.cuda.synchronize()
    best = 1e30
    for _ in range(ROUNDS):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(REPS):
            g.replay()
        e.record()
        e.synchronize()
        best = min(best, s.elapsed_time(e) * 1e3 / REPS / LAYERS)
    return best


for m in TIME_MS:
    tc, tn = bench(current, m), bench(new, m)
    print(f"     E M {m}: HIP {tc:.2f} us, dsv4_topk {tn:.2f} us per call -> {LAYERS} calls/step save "
          f"{LAYERS * (tc - tn) / 1e3:.3f} ms", flush=True)

print(f"stats {st}")
print("RESULT", "PASS" if not fails else f"FAIL ({len(fails)}): " + "; ".join(fails))
sys.exit(1 if fails else 0)
