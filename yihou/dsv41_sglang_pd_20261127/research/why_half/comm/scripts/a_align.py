#!/usr/bin/env python3
"""Lens A: per-call decomposition of SGLang P comm (ncclDevKernel_Generic_1) across the 4 DP ranks.
Usage: a_align.py <trace_dir>   (expects *TP-{0..3}*.trace.json.gz)
For each step: index every nccl kernel in order, record ts/dur/end, previous/next non-nccl kernel, the CPU op ending just
before the launch on the launching thread. Aligns call i across ranks: min dur (~transfer), max-min (skew wait), end spread."""
import gzip, json, glob, sys, bisect, collections, statistics as st
d = sys.argv[1]
ranks = {}
for r in range(4):
    f = glob.glob(f"{d}/*TP-{r}-*.trace.json.gz")[0]
    ev = json.load(gzip.open(f))["traceEvents"]
    rt = {e["args"]["correlation"]: e for e in ev if e.get("cat") == "cuda_runtime"}
    steps = sorted([e for e in ev if e.get("cat") == "gpu_user_annotation" and e["name"].startswith("step[")], key=lambda e: e["ts"])
    kern = sorted([e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")], key=lambda e: e["ts"])
    cpu = sorted([e for e in ev if e.get("cat") == "cpu_op"], key=lambda e: e["ts"] + e["dur"])
    ends = [e["ts"] + e["dur"] for e in cpu]
    out = []
    for s in steps:
        t0, t1 = s["ts"], s["ts"] + s["dur"]
        ks = [k for k in kern if t0 <= k["ts"] < t1]
        calls = []
        for i, k in enumerate(ks):
            if "nccl" not in k["name"]: continue
            r_ = rt.get(k["args"].get("correlation"))
            pc = []
            if r_:
                j = bisect.bisect_right(ends, r_["ts"])
                pc = [c["name"] for c in cpu[max(0, j - 4):j] if c["tid"] == r_["tid"]]
            prv = next((ks[x]["name"] for x in range(i - 1, -1, -1) if "nccl" not in ks[x]["name"]), "")
            nxt = next((ks[x]["name"] for x in range(i + 1, len(ks)) if "nccl" not in ks[x]["name"]), "")
            calls.append(dict(ts=k["ts"], dur=k["dur"], end=k["ts"] + k["dur"], rel=k["ts"] - t0, grid=k["args"].get("grid", [0])[0],
                              prev=prv, next=nxt, cpu=pc))
        out.append(dict(name=s["name"], t0=t0, dur=s["dur"], calls=calls))
    ranks[r] = out
# Align steps across ranks by absolute start time (rank 3's profile window starts one step earlier).
for r in range(1, 4):
    al = []
    for s0 in ranks[0]:
        best = min(ranks[r], key=lambda x: abs(x["t0"] - s0["t0"]))
        al.append(best)
    print(f"rank {r}: step t0 offsets vs rank0 (ms):", [round((a["t0"] - b["t0"]) / 1e3, 2) for a, b in zip(al, ranks[0])])
    ranks[r] = al
nsteps = min(len(v) for v in ranks.values())
def kind(i, c):
    if i == 0: return "ids_gather_pre"          # dp_gather_replicate(input_ids) deepseek_v4.py:4600
    if i == 41: return "ids_gather_tail"        # _gather_late_layer_ids deepseek_v4.py:3640
    enc = 1 <= i <= 40
    ag = (i % 2 == 1) if enc else (i % 2 == 0)
    return ("enc_" if enc else "dec_") + ("moe_AG" if ag else "moe_RSv")
print("steps per rank", {r: len(v) for r, v in ranks.items()}, "calls/step", [len(s["calls"]) for s in ranks[0]])
STEADY = [2, 3, 4, 5, 6]
agg = collections.defaultdict(lambda: collections.defaultdict(list))
per_call = collections.defaultdict(list)
for si in STEADY:
    n = min(len(ranks[r][si]["calls"]) for r in range(4))
    for i in range(n):
        cs = [ranks[r][si]["calls"][i] for r in range(4)]
        durs = [c["dur"] for c in cs]; endsr = [c["end"] for c in cs]; starts = [c["ts"] for c in cs]
        k = kind(i, cs[0])
        rec = dict(step=si, i=i, kind=k, min=min(durs), max=max(durs), mean=st.mean(durs), sum4=sum(durs),
                   end_spread=max(endsr) - min(endsr), start_spread=max(starts) - min(starts),
                   last_arriver=starts.index(max(starts)), durs=durs)
        per_call[i].append(rec)
        a = agg[k]
        for f in ("min", "max", "mean", "end_spread", "start_spread"): a[f].append(rec[f])
        a["skew_mean"].append(rec["mean"] - rec["min"])
        a["skew_max"].append(rec["max"] - rec["min"])
        a["last"].append(rec["last_arriver"])
        for r in range(4): a[f"r{r}"].append(durs[r])
print("\n== per collective type, steady steps 2-6, values in ms per step (sum over calls of that type, averaged over 5 steps) ==")
print(f"{'kind':18s} {'n/step':>6s} {'mean_dur':>9s} {'sum_mean':>9s} {'sum_min':>8s} {'sum_max':>8s} {'skew(mean-min)':>14s} {'skew(max-min)':>13s} {'end_spread':>10s} {'start_spread':>12s}  per-rank sum r0..r3   last-arriver counts")
T = collections.Counter()
for k, a in agg.items():
    n = len(a["min"]) / len(STEADY)
    s = lambda f: sum(a[f]) / len(STEADY) / 1e3
    T["mean"] += s("mean"); T["min"] += s("min"); T["max"] += s("max"); T["skm"] += s("skew_mean")
    lc = collections.Counter(a["last"])
    print(f"{k:18s} {n:6.0f} {st.mean(a['mean'])/1e3:9.3f} {s('mean'):9.2f} {s('min'):8.2f} {s('max'):8.2f} {s('skew_mean'):14.2f} {s('skew_max'):13.2f} {s('end_spread'):10.3f} {s('start_spread'):12.2f}  "
          + " ".join(f"{s('r%d'%r):6.1f}" for r in range(4)) + "   " + str(dict(sorted(lc.items()))))
print(f"TOTAL mean-over-ranks {T['mean']:.1f} ms/step; sum of per-call min (transfer floor) {T['min']:.1f}; per-call max {T['max']:.1f}; skew (mean-min) {T['skm']:.1f}")
print("\n== per call index (steady mean over steps 2-6), ms ==")
print(f"{'i':>3s} {'kind':16s} {'min':>6s} {'mean':>6s} {'max':>6s} {'endspr':>7s}  r0..r3 mean dur   last-arriver")
for i, recs in sorted(per_call.items()):
    m = lambda f: st.mean(x[f] for x in recs) / 1e3
    rd = [st.mean(x["durs"][r] for x in recs) / 1e3 for r in range(4)]
    print(f"{i:3d} {recs[0]['kind']:16s} {m('min'):6.2f} {m('mean'):6.2f} {m('max'):6.2f} {m('end_spread'):7.3f}  " + " ".join(f"{v:5.2f}" for v in rd)
          + "   " + str(collections.Counter(x["last_arriver"] for x in recs).most_common()))
print("\n== context of call (rank0, step 3) ==")
for i, c in enumerate(ranks[0][3]["calls"]):
    if i in (0, 1, 2, 41, 42, 43, 81):
        print(i, f"rel={c['rel']/1e3:.1f}ms grid={c['grid']} prev={c['prev'][:50]} | next={c['next'][:50]} | cpu={[x[:30] for x in c['cpu']]}")
print("\n== whole steps: wall per rank, comm sum per rank ==")
for si in range(nsteps):
    print(si, [f"{ranks[r][si]['dur']/1e3:.0f}/{sum(c['dur'] for c in ranks[r][si]['calls'])/1e3:.0f}" for r in range(4)], ranks[0][si]["name"][:90])
