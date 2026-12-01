#!/usr/bin/env python3
"""Where SGLang P's uncomputed-vs-computed prompt tokens come from, per request (P server.log, --log-requests-format json).
Buckets requests by cached fraction and reports the share of *computed* (uncached) prompt tokens each bucket holds, plus the
uncached-length distribution of partial hits. Usage: missmix.py <p0_server.log> [t_start_iso t_end_iso]"""
import json, sys, collections
log = sys.argv[1]; t0 = sys.argv[2] if len(sys.argv) > 3 else None; t1 = sys.argv[3] if len(sys.argv) > 3 else None
def find(d, k):
    if isinstance(d, dict):
        if k in d and d[k] is not None: return d[k]
        for v in d.values():
            r = find(v, k)
            if r is not None: return r
    return None
rows = []
for line in open(log, errors="replace"):
    i = line.find('{"timestamp"')
    if i < 0 or '"request.finished"' not in line: continue
    try: ev = json.loads(line[i:])
    except Exception: continue
    ts = str(ev.get("timestamp", ""))
    if t0 and not (t0 <= ts <= t1): continue
    p, c = find(ev, "prompt_tokens"), find(ev, "cached_tokens")
    det = find(ev, "cached_tokens_details") or {}
    if p is None: continue
    rows.append((int(p), int(c or 0), int((det or {}).get("host", 0) or 0)))
P = sum(r[0] for r in rows); Cc = sum(r[1] for r in rows); H = sum(r[2] for r in rows); U = P - Cc
print(f"requests {len(rows)} prompt {P:,} cached {Cc:,} ({Cc/P:.3f}) host {H:,} ({H/P:.4f}) computed {U:,} ({U/P:.3f}); mean ISL {P/len(rows):,.0f}")
B = collections.OrderedDict((k, [0, 0, 0]) for k in ("hit=0", "0<hit<0.5", "0.5<=hit<0.9", "0.9<=hit<0.99", "hit>=0.99"))
for p, c, h in rows:
    f = c / p if p else 0
    k = "hit=0" if c == 0 else "0<hit<0.5" if f < .5 else "0.5<=hit<0.9" if f < .9 else "0.9<=hit<0.99" if f < .99 else "hit>=0.99"
    B[k][0] += 1; B[k][1] += p; B[k][2] += p - c
for k, (n, p, u) in B.items():
    print(f"  {k:14s} req {n:6d} ({n/len(rows):6.1%})  prompt {p/P:6.1%}  computed-token share {u/U:6.1%}  mean computed/req {u/max(n,1):,.0f}")
part = sorted(p - c for p, c, h in rows if c > 0)
if part:
    q = lambda x: part[min(len(part) - 1, int(x * len(part)))]
    print(f"  partial hits: computed tokens p10 {q(.1):,} p50 {q(.5):,} p90 {q(.9):,} p99 {q(.99):,}")
