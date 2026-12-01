#!/usr/bin/env python3
"""Lens B: vLLM P trace comm decomposition (2 DP ranks). Usage: vllm_comm.py <rank0.gz> <rank1.gz>
Per full step (CPU annotation execute_context_N(T), T>=16000) on either rank: every nccl kernel, launching runtime/cpu op,
duration, partner duration (ordinal pairing of nccl kernels across ranks, verified: equal counts, end-times within +-60us),
min (transfer estimate) and max-min (skew), AG/RS role, layer index, and bytes per call from the code path."""
import sys, re, collections, statistics
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from load import load, enclosing, assign_steps, busy_union

HROW_AG = 5120 * 2 + 6 * 4 + 6 * 4   # bf16 hidden + fp32 topk_weights + int32 topk_ids per token (naive_dp_ep.prepare)
HROW_RS = 5120 * 2                   # bf16 combine rows (naive_dp_ep.finalize -> reduce_scatterv)
R = []
for f in sys.argv[1:3]:
    d, ev, rt, ops, starts, kern, ua = load(f, r"execute_context_")
    st = assign_steps(kern, rt, ua)
    nccl = [k for k in kern if "nccl" in k["name"]]
    kstep = {}
    for i, ks in st.items():
        for k in ks: kstep[id(k)] = i
    R.append(dict(rt=rt, ops=ops, starts=starts, kern=kern, ua=ua, st=st, nccl=nccl, kstep=kstep))
assert len(R[0]["nccl"]) == len(R[1]["nccl"])
ends = [abs((a["ts"] + a["dur"]) - (b["ts"] + b["dur"])) for a, b in zip(R[0]["nccl"], R[1]["nccl"])]
print(f"nccl kernels per rank: {len(R[0]['nccl'])}; ordinal pairing end-time |diff| median {statistics.median(ends):.1f} us max {max(ends):.1f} us")

def tok(name):
    m = re.match(r"execute_context_(\d+)\((\d+)\)", name); return (int(m.group(1)), int(m.group(2))) if m else (0, 0)

# partner step tokens: the partner step that contains the paired nccl kernel
def step_of(r, k):
    i = R[r]["kstep"].get(id(k)); return None if i is None else R[r]["ua"][i]["name"]

summary = []
for r in (0, 1):
    p = 1 - r
    me = R[r]
    for i, u in enumerate(me["ua"]):
        nreq, T = tok(u["name"])
        if T < 16000: continue
        ks = sorted(me["st"].get(i, []), key=lambda k: k["ts"])
        g0 = min(k["ts"] for k in ks); g1 = max(k["ts"] + k["dur"] for k in ks)
        idx = [j for j, k in enumerate(me["nccl"]) if me["kstep"].get(id(k)) == i]
        pk0 = R[p]["nccl"][idx[0]]; pname = step_of(p, pk0) or "dummy execute_context_0(0) (kernels launched outside annotation)"
        P = tok(pname)[1] if step_of(p, pk0) else 0
        print(f"\n=== rank{r} step{i} {u['name']}  partner rank{p}: {pname[:45]}  T={T} P={P}")
        print(f"    gpu span {(g1-g0)/1e3:.1f} ms, busy {busy_union(ks)/1e3:.1f} ms, kernel-sum {sum(k['dur'] for k in ks)/1e3:.1f} ms, n_kernels {len(ks)}")
        rows = []; layer = 0
        for n, j in enumerate(idx):
            k = me["nccl"][j]; kp = R[p]["nccl"][j]
            rr = me["rt"][k["args"]["correlation"]]
            enc = enclosing(me["ops"], me["starts"], rr["tid"], rr["ts"])
            enc = [e for e in enc if not e.startswith("execute_context")]
            role = "AG" if n % 2 == 0 else "RS"
            lay = n // 2
            launch = rr["name"] + (":" + enc[-1] if enc else "")
            if rr["name"] == "hipGraphLaunch":
                mb = "graph (tail rows, size unknown)"
                mbv = None
            else:
                if role == "AG": out_b, in_b = T * HROW_AG, P * HROW_AG
                else: out_b, in_b = P * HROW_RS, T * HROW_RS
                mbv = max(out_b, in_b) / 1e6
                mb = f"send {out_b/1e6:.1f} MB / recv {in_b/1e6:.1f} MB"
            mn = min(k["dur"], kp["dur"]); mx = max(k["dur"], kp["dur"])
            rows.append((lay, role, launch, k["dur"], kp["dur"], mn, mx - mn, mb, mbv))
        print(f"    {'L':>2} {'role':4} {'launch':38} {'own_us':>8} {'peer_us':>8} {'min_us':>8} {'skew_us':>8}  bytes / eff GB/s (max-dir bytes / min)")
        for (lay, role, launch, a, b, mn, sk, mb, mbv) in rows:
            gbs = f"{mbv*1e6/(mn*1e-6)/1e9:6.1f}" if mbv else "   -  "
            print(f"    {lay:2d} {role:4} {launch[:38]:38} {a:8.0f} {b:8.0f} {mn:8.0f} {sk:8.0f}  {mb} / {gbs}")
        agg = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0])
        for (lay, role, launch, a, b, mn, sk, mb, mbv) in rows:
            key = ("eager-encoder" if "graph" not in mb else "graph-decoder") + " " + role
            g = agg[key]; g[0] += 1; g[1] += a; g[2] += mn; g[3] += sk
        print("    group                 calls  own_ms  min_ms  skew_ms")
        for kk in sorted(agg):
            g = agg[kk]; print(f"    {kk:20s} {g[0]:6d} {g[1]/1e3:7.1f} {g[2]/1e3:7.1f} {g[3]/1e3:7.1f}")
        tot = [sum(x[3] for x in rows), sum(x[5] for x in rows), sum(x[6] for x in rows)]
        print(f"    TOTAL comm own {tot[0]/1e3:.1f} ms = min {tot[1]/1e3:.1f} + skew-on-this-rank {(tot[0]-tot[1])/1e3:.1f}; sum(max-min) {tot[2]/1e3:.1f}")
        summary.append((r, i, T, P, (g1 - g0) / 1e3, busy_union(ks) / 1e3, tot[0] / 1e3, tot[1] / 1e3, (tot[0] - tot[1]) / 1e3,
                        sum(x[3] for x in rows if "graph" not in x[7]) / 1e3, sum(x[3] for x in rows if "graph" in x[7]) / 1e3))
print("\nSUMMARY (ms): rank step T partnerT span busy comm_own comm_min own-min eager_comm graph_comm")
for s in summary: print("  " + " ".join(f"{x:.1f}" if isinstance(x, float) else str(x) for x in s))
