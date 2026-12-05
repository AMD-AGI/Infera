"""Per request: new tokens vs previous request of the same trajectory (what a D that kept the previous turn holds),
vs any earlier request of the session (upper bound for P cache), and think_time gap. Weighted by request."""
import json, sys
CAP = 300.0
rows = []  # (in, new_prev, new_any, gap, kind, first)
def traj(reqs, seen, kind):
    prev = None
    for r in reqs:
        if 'requests' in r:
            traj(r['requests'], seen, 'sub'); continue
        if 'in' not in r: continue
        h = r['hash_ids']; n = r['in']
        lp = 0
        if prev is not None:
            for a, b in zip(prev, h):
                if a != b: break
                lp += 1
        la = 0
        for x in h:
            if x not in seen: break
            la += 1
        bs = 64
        new_prev = max(0, n - lp * bs) if prev is not None else n
        new_any = max(0, n - la * bs)
        gap = min(float(r.get('think_time', 0.0) or 0.0), CAP)
        rows.append((n, new_prev, new_any, gap, kind, prev is None, r.get('out', 0)))
        seen.update(h); prev = h
for line in open(sys.argv[1]):
    d = json.loads(line)
    traj(d['requests'], set(), 'main')
import statistics as st
def q(v, p): v = sorted(v); return v[min(len(v)-1, int(p*len(v)))]
N = len(rows); tin = sum(r[0] for r in rows)
print(f"requests {N}  mean in {tin/N:,.0f}  mean out {sum(r[6] for r in rows)/N:,.0f}")
for name, idx in (("new_vs_prev_turn", 1), ("new_vs_any_earlier", 2)):
    v = [r[idx] for r in rows]
    print(f"{name}: mean {sum(v)/N:,.0f}  p50 {q(v,.5):,} p75 {q(v,.75):,} p90 {q(v,.9):,} p99 {q(v,.99):,}  share of in {sum(v)/tin:.2%}")
cont = [r for r in rows if not r[5]]
print(f"continuations (not first of trajectory): {len(cont)/N:.1%} of requests")
gaps = [r[3] for r in cont]
print(f"think_time gap (cap {CAP}s) continuations: mean {sum(gaps)/len(gaps):.2f} p25 {q(gaps,.25):.2f} p50 {q(gaps,.5):.2f} p75 {q(gaps,.75):.2f} p90 {q(gaps,.9):.2f} p99 {q(gaps,.99):.1f}")
for g in (1, 2, 5, 10, 30):
    print(f"  gap <= {g:>2}s: {sum(x <= g for x in gaps)/len(gaps):.1%}")
# P work by bucket of new tokens (vs any earlier = what P computes with a perfect cache)
tot_any = sum(r[2] for r in rows)
tot_prev = sum(r[1] for r in rows)
print(f"P work share: firsts-of-trajectory {sum(r[2] for r in rows if r[5])/tot_any:.1%} of new_any tokens")
for thr in (512, 1024, 2048, 4096, 8192, 16384):
    sel = [r for r in cont if r[1] <= thr]
    print(f"  continuation new_prev <= {thr:>5}: {len(sel)/N:.1%} of requests, {sum(r[2] for r in sel)/tot_any:.1%} of P (new_any) tokens, mean new {sum(r[1] for r in sel)/max(1,len(sel)):,.0f}")
for thr, gthr in ((4096, 2), (4096, 5), (4096, 10), (8192, 5), (8192, 10)):
    sel = [r for r in cont if r[1] <= thr and r[3] <= gthr]
    print(f"  new_prev <= {thr} and gap <= {gthr}s: {len(sel)/N:.1%} req, {sum(r[2] for r in sel)/tot_any:.1%} of P tokens")
print(f"by kind: main {sum(r[4]=='main' for r in rows)/N:.1%}  sub {sum(r[4]=='sub' for r in rows)/N:.1%}")
