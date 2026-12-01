#!/usr/bin/env python3
"""Session -> DP-rank affinity and per-turn prefix-cache hit, from P request logs (--log-requests-format json) joined to aiperf.

P side: JSON events in server.log ("request.finished" carries meta dp_rank, cached_tokens; prompt length from meta prompt_tokens or the
client ISL). Client side (profile_export.jsonl): x_correlation_id (= rid via router --request-id-headers x-correlation-id),
conversation_id, turn_index, ISL, TTFT, benchmark_phase.
Reports for the chosen phase: joined count, rank distribution; consecutive-turn same-rank fraction (chance 25% for 4 ranks); per-turn hit
= cached_tokens / ISL overall, for same-rank vs rank-switch turns, and for first turns; TTFT by those groups.
Usage: affinity2.py <p0_server.log> <profile_export.jsonl> [--phase profiling]
"""
import json, sys, collections, statistics as st

log, prof = sys.argv[1], sys.argv[2]
phase = sys.argv[sys.argv.index("--phase") + 1] if "--phase" in sys.argv else "profiling"


def find(d, key):  # first value of key anywhere in nested dicts
    if isinstance(d, dict):
        if key in d and d[key] is not None:
            return d[key]
        for v in d.values():
            r = find(v, key)
            if r is not None:
                return r
    return None


fin = {}
for line in open(log, errors="replace"):
    i = line.find('{"timestamp"')
    if i < 0 or '"request.finished"' not in line:
        continue
    try:
        ev = json.loads(line[i:])
    except Exception:
        continue
    rid = ev.get("rid")
    rank, cached = find(ev, "dp_rank"), find(ev, "cached_tokens")
    if rid is not None and rank is not None:
        fin[rid] = (int(rank), int(cached or 0), find(ev, "prompt_tokens"))
print(f"P finished events with dp_rank: {len(fin)}")
rows = []
for line in open(prof):
    d = json.loads(line); md, m = d["metadata"], d["metrics"]
    if md.get("benchmark_phase") != phase or md.get("x_correlation_id") not in fin:
        continue
    rank, cached, ptok = fin[md["x_correlation_id"]]
    isl = (m.get("input_sequence_length") or {}).get("value") or ptok or 0
    tt = (m.get("time_to_first_token") or {}).get("value")
    rows.append(dict(conv=md.get("conversation_id"), turn=md.get("turn_index", 0), rank=rank, cached=cached, isl=isl,
                     ttft=tt / 1e3 if tt else None))
print(f"joined {phase} requests: {len(rows)}; rank distribution: {dict(sorted(collections.Counter(r['rank'] for r in rows).items()))}")
if not rows:
    sys.exit(0)


def hit(rs):
    s = sum(r["isl"] for r in rs)
    return sum(r["cached"] for r in rs) / s if s else float("nan")


def ttft(rs):
    x = sorted(r["ttft"] for r in rs if r["ttft"] is not None)
    return f"TTFT mean {st.mean(x):.2f} p50 {x[len(x)//2]:.2f} p90 {x[int(.9*len(x))]:.2f}" if x else ""


print(f"overall token hit (cached/ISL): {hit(rows):.3f}")
by_conv = collections.defaultdict(list)
for r in rows:
    by_conv[r["conv"]].append(r)
first, same, switch = [], [], []
for v in by_conv.values():
    v.sort(key=lambda r: r["turn"])
    first.append(v[0])
    for a, b in zip(v, v[1:]):
        (same if b["rank"] == a["rank"] else switch).append(b)
n = len(same) + len(switch)
if n:
    print(f"consecutive-turn pairs (both in window): {n}; same rank {len(same)} ({len(same)/n:.1%}), switched {len(switch)} ({len(switch)/n:.1%});"
          f" chance for 4 ranks = 25%")
for name, g in (("first-in-window", first), ("same-rank", same), ("rank-switch", switch)):
    if g:
        print(f"  {name:16s} n={len(g):5d} hit={hit(g):.3f} {ttft(g)}")
