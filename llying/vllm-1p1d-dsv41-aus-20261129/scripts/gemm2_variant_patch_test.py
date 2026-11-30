"""Check instr/p_gemm2_variant.py end to end in the engine image (one GPU, ~1 min).

1. Fresh interpreter (subprocess): VPD_P_GEMM2_VARIANT=1, import p_gemm2_variant before aiter -> the import hook must
   patch aiter.fused_moe on import.
2. This process: fused_moe at several token counts unpatched, then patched (module imported after aiter, which patches
   sys.modules directly); prints the gemm1/gemm2 GPU kernel names and times (torch.profiler, 10 iterations), total
   fused_moe time (CUDA events), and the max relative output diff patched vs unpatched.
"""
import os
import statistics
import subprocess
import sys

INSTR = "/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/instr"
code = ("import os,sys; os.environ['VPD_P_GEMM2_VARIANT']='1'; sys.path.insert(0, %r); import p_gemm2_variant; "
        "import aiter.fused_moe as fm; print('hook patched:', getattr(fm._make_mxfp4_metadata, '_p_gemm2_variant', False))"
        % INSTR)
r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
print("[subprocess]", r.stdout.strip(), "|", " ".join(l for l in r.stderr.splitlines() if "p_gemm2_variant" in l))

import torch  # noqa: E402
import aiter.fused_moe as fm  # noqa: E402
from aiter import ActivationType, QuantType, dtypes  # noqa: E402
from aiter.ops.shuffle import shuffle_scale, shuffle_weight  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

dev = torch.device("cuda")
torch.manual_seed(0)
E, H, I, TOPK = 384, 5120, 1152, 6
u8 = lambda shape, lo=0, hi=255: torch.randint(lo, hi + 1, shape, dtype=torch.uint8, device=dev)  # noqa: E731
w13 = shuffle_weight(u8((E, 2 * I, H // 2)).view(dtypes.fp4x2), is_guinterleave=False, gate_up=True)
w2 = shuffle_weight(u8((E, H, I // 2)).view(dtypes.fp4x2), is_guinterleave=False, gate_up=False)
w13_s = shuffle_scale(u8((E * 2 * I, H // 32), 119, 121).view(dtypes.fp8_e8m0), E, False, True)
w2_s = shuffle_scale(u8((E * H, I // 32), 119, 121).view(dtypes.fp8_e8m0), E, False, False)
w13.is_shuffled = w2.is_shuffled = True
SKEW = float(os.environ.get("SKEW", "0.6"))
TOKENS = [int(t) for t in os.environ.get("TOKENS", "32768,20000,16384,12000").split(",")]


def run(x, ids, w):
    return fm.fused_moe(x, w13, w2, w, ids, None, ActivationType.Silu, QuantType.per_1x32, False, w13_s, w2_s,
                        gate_mode="separated", quant_dtype_a=dtypes.fp4x2, swiglu_limit=10.0)


def measure(x, ids, w):
    out = run(x, ids, w).clone()
    for _ in range(3):
        run(x, ids, w)
    torch.cuda.synchronize()
    ts = []
    for _ in range(20):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); run(x, ids, w); b.record(); b.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(10):
            run(x, ids, w)
        torch.cuda.synchronize()
    k = {}
    for e in prof.events():
        if ("gemm1" in e.name or "gemm2" in e.name) and e.device_time_total > 0:
            k[e.name] = k.get(e.name, 0.0) + e.device_time_total / 10
    return out, statistics.median(ts), k


cases = {}
for M in TOKENS:
    pop = torch.exp(SKEW * torch.randn(E, device=dev)) if SKEW > 0 else torch.ones(E, device=dev)
    ids = torch.multinomial(pop.expand(M, E), TOPK, replacement=False).to(torch.int32)
    w = torch.softmax(torch.randn(M, TOPK, device=dev), dim=-1).float()
    cases[M] = (torch.randn(M, H, dtype=torch.bfloat16, device=dev), ids, w)

base = {M: measure(*c) for M, c in cases.items()}
os.environ["VPD_P_GEMM2_VARIANT"] = os.environ.get("VARIANT", "1")
sys.path.insert(0, INSTR)
import p_gemm2_variant  # noqa: E402,F401

for M, c in cases.items():
    out, t, k = measure(*c)
    out0, t0, k0 = base[M]
    d = (out.float() - out0.float()).abs()
    g2 = sum(v for n, v in k.items() if "gemm2" in n)
    g20 = sum(v for n, v in k0.items() if "gemm2" in n)
    print(f"M={M} skew={SKEW}: fused_moe {t0:.0f} -> {t:.0f} us; gemm2 {g20:.0f} -> {g2:.0f} us (x{g20 / g2:.3f}); "
          f"maxrel {(d.max() / out0.float().abs().max()).item():.2e} l2rel {(d.norm() / out0.float().norm()).item():.2e}")
    print("   before:", ", ".join(f"{n} {v:.0f}" for n, v in k0.items()))
    print("   after: ", ", ".join(f"{n} {v:.0f}" for n, v in k.items()))
