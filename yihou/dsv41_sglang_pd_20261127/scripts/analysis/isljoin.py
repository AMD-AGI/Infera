#!/usr/bin/env python3
"""Join P request.finished events (dp_rank, prompt_tokens, cached_tokens) to aiperf records (conversation_id, turn_index, ISL) by
prompt length (+ constant offset found automatically, unique keys only), when rid != client id. Reports, for turns > 0: zero-hit
rate and computed-token share split by same-rank vs rank-switch relative to the previous turn of the same conversation.
Usage: isljoin.py <p0_server.log> <profile_export.jsonl>"""
import json, sys, collections
def find(d, k):
    if isinstance(d, dict):
        if k in d and d[k] is not None: return d[k]
        for v in d.values():
            r = find(v, k)
            if r is not None: return r
    return None
P = collections.defaultdict(list)
for line in open(sys.argv[1], errors="replace"):
    i = line.find('{"timestamp"')
    if i < 0 or '"request.finished"' not in line: continue
    try: ev = json.loads(line[i:])
    except Exception: continue
    p, r = find(ev, "prompt_tokens"), find(ev, "dp_rank")
    if p is None or r is None: continue
    P[int(p)].append((int(r), int(find(ev, "cached_tokens") or 0)))
C = []
for l in open(sys.argv[2]):
    d = json.loads(l); md, m = d["metadata"], d["metrics"]
    v = (m.get("input_sequence_length") or {}).get("value")
    if v: C.append((md.get("conversation_id"), md.get("turn_index", 0), int(v), md.get("benchmark_phase")))
cnt = collections.Counter()
for conv, t, v, ph in C[:3000]:
    for off in range(-64, 65):
        if len(P.get(v + off, ())) == 1: cnt[off] += 1
off = cnt.most_common(1)[0][0] if cnt else 0
print(f"P distinct lengths {len(P)}; client records {len(C)}; best offset {off} (votes {cnt.most_common(3)})")
J = {}
for conv, t, v, ph in C:
    e = P.get(v + off)
    if e and len(e) == 1: J[(conv, t)] = (e[0][0], e[0][1], v + off, ph)
print(f"joined uniquely: {len(J)}")
by = collections.defaultdict(dict)
for (conv, t), x in J.items(): by[conv][t] = x
g = {k: [0, 0, 0, 0] for k in ("same", "switch")}   # n, zero-hit n, prompt, computed
for conv, tt in by.items():
    for t, (r, c, p, ph) in tt.items():
        if ph != "profiling" or t == 0 or (t - 1) not in tt: continue
        k = "same" if tt[t - 1][0] == r else "switch"
        g[k][0] += 1; g[k][1] += c == 0; g[k][2] += p; g[k][3] += p - c
n = g["same"][0] + g["switch"][0]
for k, (a, z, p, u) in g.items():
    if a: print(f"  {k:6s} turns {a:5d} ({a/n:.1%})  zero-hit {z/a:6.1%}  token hit {1-u/p:.3f}  computed tokens {u:,}")
