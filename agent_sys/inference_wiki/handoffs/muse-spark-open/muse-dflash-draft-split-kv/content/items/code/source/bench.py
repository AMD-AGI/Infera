"""DFlash draft attention at serving batch sizes (KF2 target, 2026-11-02).

Production: triton backend -> extend_attention_fwd (effective tree, extend_attention.py:923). A DFlash draft block is
8 query rows x 8 heads per request on 1 KV head (TP8 rank of 64 Q / 8 KV heads), HD 128, non-causal, BF16 block K/V
plus an FP8 compact prefix cache (<= window + page tokens, sliding window 2048). For batch_size <= 8 production runs
dflash_block_splitkv (BM 16, 16 splits, BF16 P.V); above 8 the generic `_fwd_kernel` (one program per (request, head),
BLOCK_M 64 with 8 real rows, FP8 Q.K and FP8 P.V).

Arms: prod (extend_attention_fwd as called by the backend), split16 (existing dflash_block_splitkv kernel as is, any bs),
and gqa<S> (the same partials kernel with BM 64 = all 8 rows x 8 heads per program, S splits). Timing: CUDA-graph
replay (the draft forward is graph-captured), 5 rotated KV pools (5 draft layers). Correctness: SNR vs an fp32
reference (fp8 prefix dequantized, BF16 q / block K/V). Output results/bench.json.
"""
import argparse
import json
import os
import sys
import traceback

import torch

p = argparse.ArgumentParser()
p.add_argument("--output", default="/agent-sys-workspace/runtime/results")
p.add_argument("--candidate", default="")
p.add_argument("--bs", default="1,8,16,32,64,96,111,128")
p.add_argument("--arms", default="prod,split16,gqa4,gqa8,gqa16")
p.add_argument("--short-frac", type=float, default=0.0, help="fraction of requests with a short prefix")
p.add_argument("--calls", type=int, default=20)
a = p.parse_args()
os.makedirs(a.output, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from sglang.kernels.ops.attention import dflash_block_splitkv as dbs  # noqa: E402
from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd  # noqa: E402

if a.candidate and os.path.exists(a.candidate) and a.candidate.endswith(".py"):
    import importlib.util
    spec = importlib.util.spec_from_file_location("kf2_cand", a.candidate)
    cand = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cand)
else:
    cand = None

F8 = torch.float8_e4m3fn
H, D, WIN, POOLS = 8, 128, 2048, 5
SCALE = D ** -0.5


def make(bs, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    gc = torch.Generator().manual_seed(seed)
    pref = torch.randint(WIN, WIN + 16, (bs,), generator=gc)
    if a.short_frac > 0:
        short = torch.rand(bs, generator=gc) < a.short_frac
        pref[short] = torch.randint(0, 600, (int(short.sum()),), generator=gc)
    cuk = torch.zeros(bs + 1, dtype=torch.int64)
    cuk[1:] = torch.cumsum(pref, 0)
    total = int(cuk[-1])
    pools = []
    for r in range(POOLS):
        kb = (torch.randn(total + 64, 1, D, generator=g, device="cuda")).to(F8)
        vb = (torch.randn(total + 64, 1, D, generator=g, device="cuda")).to(F8)
        # compact draft cache: each request's window is contiguous, requests at shuffled offsets
        order = torch.randperm(bs, generator=gc)
        starts = torch.zeros(bs, dtype=torch.int64)
        off = 0
        for i in order.tolist():
            starts[i] = off
            off += int(pref[i])
        ids = torch.cat([torch.arange(int(starts[i]), int(starts[i]) + int(pref[i])) for i in range(bs)])
        pools.append((kb, vb, ids.to(torch.int64).cuda()))
    q = torch.randn(bs * 8, H, D, generator=g, device="cuda").to(torch.bfloat16)
    ke = torch.randn(bs * 8, 1, D, generator=g, device="cuda").to(torch.bfloat16)
    ve = torch.randn(bs * 8, 1, D, generator=g, device="cuda").to(torch.bfloat16)
    cuq = torch.arange(0, bs * 8 + 1, 8, dtype=torch.int32, device="cuda")
    return dict(bs=bs, pref=pref, cuk=cuk.to(torch.int32).cuda(), pools=pools, q=q, ke=ke, ve=ve, cuq=cuq)


def ref(c, r):
    kb, vb, ids = c["pools"][r]
    outs = []
    cuk = c["cuk"].cpu()
    for s in range(c["bs"]):
        sl = ids[int(cuk[s]):int(cuk[s + 1])]
        P = len(sl)
        K = torch.cat([kb[sl, 0].float(), c["ke"][s * 8:(s + 1) * 8, 0].float()])
        V = torch.cat([vb[sl, 0].float(), c["ve"][s * 8:(s + 1) * 8, 0].float()])
        q = c["q"][s * 8:(s + 1) * 8].float()                          # (8 rows, 8 heads, D)
        sc = torch.einsum("rhd,td->rht", q, K) * SCALE
        pos = torch.arange(P + 8, device="cuda")
        rows = torch.arange(8, device="cuda")
        allowed = (pos[None, :] >= P) | (P + rows[:, None] <= pos[None, :] + WIN)
        sc = sc.masked_fill(~allowed[:, None, :], float("-inf"))
        outs.append(torch.einsum("rht,td->rhd", torch.softmax(sc, -1), V))
    return torch.cat(outs)


def snr(ref_, x):
    err = (x.float() - ref_).pow(2).sum()
    return float(10 * torch.log10(ref_.pow(2).sum() / err.clamp_min(1e-30)))


def run_prod(c, r, out, fn=None):
    kb, vb, ids = c["pools"][r]
    (fn or extend_attention_fwd)(c["q"], c["ke"], c["ve"], out, kb, vb, c["cuq"], c["cuk"], ids, None, False, None, 8,
                         1.0, 1.0, sm_scale=SCALE, sliding_window_size=WIN)


def run_split(c, r, out, bm, splits, bn=128, nw=4, reduce=True, partials=True, ns=1):
    kb, vb, ids = c["pools"][r]
    q = c["q"]
    rows = q.shape[0] * 8
    part = torch.empty((rows, splits, 128), device="cuda", dtype=torch.float32)
    mx = torch.empty((rows, splits), device="cuda", dtype=torch.float32)
    dn = torch.empty_like(mx)
    if partials:
        dbs._partials[(8 // (bm // 8), c["bs"], splits)](
            q, c["ke"], c["ve"], kb, vb, c["cuq"], c["cuk"], ids, part, mx, dn,
            q.stride(0), q.stride(1), c["ke"].stride(0), c["ve"].stride(0), kb.stride(0), vb.stride(0),
            1.0, 1.0, SCALE, splits, True, WIN, bm, bn, num_warps=nw, num_stages=ns, matrix_instr_nonkdim=16)
    if reduce:
        dbs._reduce[(rows,)](part, mx, dn, out, splits, num_warps=4)


def arm_fn(name):
    if name == "prod":
        return run_prod
    if name == "split16":
        return lambda c, r, out: run_split(c, r, out, 16, 16)
    if name.startswith("gqa"):
        # gqa<S>[_bn<BN>][_w<W>][_noreduce|_reduceonly]
        parts = name[3:].split("_")
        s = int(parts[0])
        kw = {}
        for t in parts[1:]:
            if t.startswith("bn"):
                kw["bn"] = int(t[2:])
            elif t.startswith("w"):
                kw["nw"] = int(t[1:])
            elif t.startswith("s") and t[1:].isdigit():
                kw["ns"] = int(t[1:])
            elif t == "noreduce":
                kw["reduce"] = False
            elif t == "reduceonly":
                kw["partials"] = False
        return lambda c, r, out: run_split(c, r, out, 64, s, **kw)
    if name in ("ovoff", "ovon") and cand is not None:
        def f(c, r, out, on=(name == "ovon")):
            cand._KF2_DRAFT_ON = on
            run_prod(c, r, out, cand.extend_attention_fwd)
        return f
    raise ValueError(name)


def graph_time(fn, c, out):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for r in range(POOLS):
            fn(c, r, out)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(a.calls):
            fn(c, i % POOLS, out)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(7):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) / a.calls * 1000.0)
    ts.sort()
    return ts[len(ts) // 2]


res = []
for bs in [int(x) for x in a.bs.split(",")]:
    c = make(bs)
    rf = ref(c, 0)
    rec = {"bs": bs}
    outs = {}
    for name in a.arms.split(","):
        out = torch.empty_like(c["q"])
        try:
            fn = arm_fn(name)
            fn(c, 0, out)
            torch.cuda.synchronize()
            rec[name + "_snr"] = snr(rf, out)
            outs[name] = out.clone()
            if name != "prod" and "prod" in outs:
                rec[name + "_bitwise_vs_prod"] = bool(torch.equal(outs[name], outs["prod"]))
            rec[name + "_us"] = graph_time(fn, c, out)
        except Exception:
            rec[name + "_err"] = traceback.format_exc()[-600:]
    print(json.dumps(rec), flush=True)
    res.append(rec)
    json.dump(res, open(os.path.join(a.output, "bench.json"), "w"), indent=1)
if cand is not None:
    print(json.dumps({"log_lines": sorted([list(x) for x in cand._kf2_draft_state["logged"]]),
                      "disabled": cand._kf2_draft_state["disabled"]}), flush=True)
print("DONE", flush=True)
