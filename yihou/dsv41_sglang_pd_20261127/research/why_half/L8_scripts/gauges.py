#!/usr/bin/env python3
"""Summarise gauges.txt (<epoch> <engine> <metric line>) per engine / DP rank / window. Read-only, stdout only.
usage: gauges.py <gauges.txt>
"""
import re, sys, collections, statistics as st
WIN = {
    "W1_c1536_tail": (1795904097, 1795905657),   # 22:14:57 -> 22:40:57
    "W2_c2048_warm": (1795906246, 1795908141),   # 22:51:46 -> 23:22:21
    "W3_c2048_prof": (1795908150, 1795911771),   # 23:22:30 -> 00:22:51
}
G = {"num_queue_reqs": "wait", "num_running_reqs": "run", "num_prefill_inflight_queue_reqs": "infl",
     "num_decode_prealloc_queue_reqs": "prea", "num_decode_transfer_queue_reqs": "xfer", "token_usage": "tok",
     "gen_throughput": "gen"}
pat = re.compile(r'^(\d+) (\S+) sglang:(\w+)\{([^}]*)\} (\S+)')
data = collections.defaultdict(dict)  # (eng, metric, rank) -> {t: v}
for ln in open(sys.argv[1]):
    m = pat.match(ln)
    if not m:
        continue
    t, e, n, labs, v = m.groups()
    if n not in G:
        continue
    r = re.search(r'dp_rank="(\d+)"', labs)
    r = r.group(1) if r else '-'
    data[(e, G[n], r)][int(t)] = float(v)

def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float('nan')

engs = ["p0", "p1", "p2", "p3", "d0", "d1"]
for w, (a, b) in WIN.items():
    print(f"########## {w}")
    for e in engs:
        ms = ["wait", "run", "infl"] if e[0] == 'p' else ["run", "xfer", "prea", "wait", "tok", "gen"]
        for mname in ms:
            rows = []
            for r in "0123":
                s = data.get((e, mname, r), {})
                xs = [v for t, v in s.items() if a <= t <= b]
                if xs:
                    rows.append(f"r{r} mean={st.mean(xs):.1f} p50={pct(xs,.5):.0f} p95={pct(xs,.95):.0f} max={max(xs):.0f}")
            print(f"  {e} {mname}: " + " | ".join(rows))
        # rank imbalance on waiting for P, on run for D
        key = "wait" if e[0] == 'p' else "run"
        ts = sorted(t for t in data.get((e, key, '0'), {}) if a <= t <= b)
        spreads, zeros_with_others, cnt = [], 0, 0
        idle_with_wait = 0
        for t in ts:
            vals = [data.get((e, key, r), {}).get(t) for r in "0123"]
            if None in vals:
                continue
            cnt += 1
            spreads.append(max(vals) - min(vals))
            if min(vals) == 0 and max(vals) >= 5:
                zeros_with_others += 1
            if e[0] == 'p':
                runs = [data.get((e, "run", r), {}).get(t) for r in "0123"]
                if None not in runs and any(runs[i] == 0 and vals[i] > 0 for i in range(4)):
                    idle_with_wait += 1
        if cnt:
            print(f"  {e} {key} rank-spread(max-min) mean={st.mean(spreads):.1f} p95={pct(spreads,.95):.0f}; "
                  f"samples with a rank at 0 while another >=5: {zeros_with_others}/{cnt}; "
                  + (f"samples with some rank run==0 & wait>0: {idle_with_wait}/{cnt}" if e[0] == 'p' else ""))
    # engine sums
    for e in engs:
        for mname in (["wait", "run", "infl"] if e[0] == 'p' else ["run", "xfer", "prea", "gen"]):
            ts = sorted(t for t in data.get((e, mname, '0'), {}) if a <= t <= b)
            sums = []
            for t in ts:
                vals = [data.get((e, mname, r), {}).get(t) for r in "0123"]
                if None in vals:
                    continue
                sums.append(sum(vals))
            if sums:
                print(f"  SUM {e} {mname}: mean={st.mean(sums):.1f} p50={pct(sums,.5):.0f} p95={pct(sums,.95):.0f} max={max(sums):.0f} n={len(sums)}")
# per-minute engine-sum series for W3 (P wait, P infl, D xfer, D run)
print("########## per-minute W3 (engine sums, minute mean)")
a, b = WIN["W3_c2048_prof"]
hdr = ["min"] + [f"{e}.{m}" for e in ["p0", "p1", "p2", "p3"] for m in ["wait", "infl"]] + [f"{e}.{m}" for e in ["d0", "d1"] for m in ["xfer", "run"]]
print(" ".join(hdr))
for m0 in range(a, b, 60):
    row = [str((m0 - a) // 60)]
    for e, m in [(e, m) for e in ["p0", "p1", "p2", "p3"] for m in ["wait", "infl"]] + [(e, m) for e in ["d0", "d1"] for m in ["xfer", "run"]]:
        vs = []
        for t in sorted(data.get((e, m, '0'), {})):
            if m0 <= t < m0 + 60:
                vals = [data.get((e, m, r), {}).get(t) for r in "0123"]
                if None not in vals:
                    vs.append(sum(vals))
        row.append(f"{st.mean(vs):.0f}" if vs else "-")
    print(" ".join(row))
