#!/usr/bin/env python3
"""Lens A: per-rank compute segments between synchronised collective ends. Usage: a_segments.py <trace_dir>
Segment 'moe'  = RSv start - AG end (same layer)      : per-rank routed-MoE work between the two collectives.
Segment 'attn' = AG start - previous RSv end          : per-rank attention + mHC + everything else before the MoE gather.
Collective ends are aligned across ranks to <0.1 ms (see a_align.out), so per-rank differences are compute imbalance."""
import gzip, json, glob, sys, statistics as st, collections
d = sys.argv[1]
R = {}
for r in range(4):
    ev = json.load(gzip.open(glob.glob(f"{d}/*TP-{r}-*.trace.json.gz")[0]))["traceEvents"]
    steps = sorted([e for e in ev if e.get("cat") == "gpu_user_annotation" and e["name"].startswith("step[")], key=lambda e: e["ts"])
    nc = sorted([e for e in ev if e.get("cat") == "kernel" and "nccl" in e["name"]], key=lambda e: e["ts"])
    R[r] = [(s, [k for k in nc if s["ts"] <= k["ts"] < s["ts"] + s["dur"]]) for s in steps]
for r in range(1, 4):
    R[r] = [min(R[r], key=lambda x: abs(x[0]["ts"] - s0["ts"])) for s0, _ in R[0]]
tot = collections.defaultdict(lambda: collections.defaultdict(list))
for si in [2, 3, 4, 5, 6]:
    for L in range(20):
        ag, rs = 1 + 2 * L, 2 + 2 * L
        moe = [(R[r][si][1][rs]["ts"] - (R[r][si][1][ag]["ts"] + R[r][si][1][ag]["dur"])) / 1e3 for r in range(4)]
        prev = 0 if L == 0 else rs - 2
        attn = [(R[r][si][1][ag]["ts"] - (R[r][si][1][prev]["ts"] + R[r][si][1][prev]["dur"])) / 1e3 for r in range(4)]
        tot[L]["moe"].append(moe); tot[L]["attn"].append(attn)
print("layer  attn r0..r3 (ms, mean steps 2-6)        max-min | moe r0..r3                    max-min")
S = collections.Counter()
for L in range(20):
    a = [st.mean(x[r] for x in tot[L]["attn"]) for r in range(4)]
    m = [st.mean(x[r] for x in tot[L]["moe"]) for r in range(4)]
    for r in range(4): S[f"a{r}"] += a[r]; S[f"m{r}"] += m[r]
    S["a_skew"] += st.mean(max(x) - min(x) for x in tot[L]["attn"]); S["m_skew"] += st.mean(max(x) - min(x) for x in tot[L]["moe"])
    print(f"L{L:<3d} " + " ".join(f"{v:6.2f}" for v in a) + f"   {st.mean(max(x)-min(x) for x in tot[L]['attn']):6.2f} | " + " ".join(f"{v:6.2f}" for v in m) + f"   {st.mean(max(x)-min(x) for x in tot[L]['moe']):6.2f}")
print("sum L1-19 attn per rank (L0 includes pre-forward):", [round(S[f'a{r}'], 1) for r in range(4)], "sum per-layer max-min", round(S["a_skew"], 1))
print("sum L0-19 moe per rank:", [round(S[f'm{r}'], 1) for r in range(4)], "sum per-layer max-min", round(S["m_skew"], 1))
