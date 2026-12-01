#!/usr/bin/env python3
"""SGLang P trace (4 DP ranks) comm per call, aligned across ranks by ordinal (verified by end-time spread).
Usage: sglang_comm.py <TP-0.gz> <TP-1.gz> <TP-2.gz> <TP-3.gz> [steps e.g. 2,3,4,5,6]"""
import sys, collections, statistics
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from load import load, enclosing, assign_steps
files = sys.argv[1:5]; want = [int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "2,3,4,5,6").split(",")]
R = []
for f in files:
    d, ev, rt, ops, starts, kern, ua = load(f, r"step\[")
    st = assign_steps(kern, rt, ua)
    nccl = [k for k in kern if "nccl" in k["name"] or "cross_device" in k["name"] or "all_gather" in k["name"].lower()]
    ks = {id(k): i for i, v in st.items() for k in v}
    R.append(dict(rt=rt, ops=ops, starts=starts, ua=ua, st=st, nccl=nccl, ks=ks))
print("comm kernels per rank:", [len(r["nccl"]) for r in R])
# align steps by GPU-annotation-independent CPU start time: rank r step matched to rank0 step with nearest start
def step_calls(r, si):
    return [k for k in R[r]["nccl"] if R[r]["ks"].get(id(k)) == si]
def match(r, si0):
    t = R[0]["ua"][si0]["ts"]
    return min(range(len(R[r]["ua"])), key=lambda i: abs(R[r]["ua"][i]["ts"] - t))
me = R[0]
for si in want:
    idx = step_calls(0, si)
    per = [step_calls(r, match(r, si)) for r in range(4)]
    assert all(len(x) == len(idx) for x in per), [len(x) for x in per]
    sp = [max(x[j]["ts"] + x[j]["dur"] for x in per) - min(x[j]["ts"] + x[j]["dur"] for x in per) for j in range(len(idx))]
    print(f"\n=== step {si} {me['ua'][si]['name'][:60]}  calls={len(idx)}  matched rank steps {[match(r, si) for r in range(4)]}  end-spread median {statistics.median(sp):.1f} us max {max(sp):.1f}")
    print(f"  {'#':>3} {'launch (rank0 innermost cpu ops)':60} " + " ".join(f"r{r}_us".rjust(7) for r in range(4)) + "   min_us  skew_us")
    agg = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    tot_own = [0.0] * 4; tot_min = 0.0
    for c in range(len(idx)):
        ds = [per[r][c]["dur"] for r in range(4)]
        k = idx[c]; rr = me["rt"].get(k["args"]["correlation"])
        enc = [e for e in enclosing(me["ops"], me["starts"], rr["tid"], rr["ts"]) if not e.startswith("step[")] if rr else []
        key = " > ".join(enc[-2:])[:60] if enc else (rr["name"] if rr else "?")
        mn = min(ds)
        print(f"  {c:3d} {key:60} " + " ".join(f"{x:7.0f}" for x in ds) + f"  {mn:7.0f} {max(ds)-mn:8.0f}")
        g = agg[(c % 2, key)]; g[0] += 1; g[1] += ds[0]; g[2] += mn; g[3] += max(ds) - mn
        for r in range(4): tot_own[r] += ds[r]
        tot_min += mn
    print("  group (parity, launch)                                               calls  r0_ms  min_ms  sum(max-min)_ms")
    for kk in sorted(agg):
        g = agg[kk]; print(f"  {str(kk)[:70]:70} {g[0]:5d} {g[1]/1e3:6.1f} {g[2]/1e3:7.1f} {g[3]/1e3:7.1f}")
    print(f"  TOTAL own per rank ms: " + " ".join(f"{x/1e3:.1f}" for x in tot_own) + f" ; sum(min) {tot_min/1e3:.1f}")
