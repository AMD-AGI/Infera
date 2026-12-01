#!/usr/bin/env python3
"""(1) share of profiling-phase request-time held by requests with TTFT > X s; (2) per-DP-rank P num_queue_reqs from gauges.txt in a window.
Usage: tail.py <profile_export.jsonl> <gauges.txt> <t0_epoch> <t1_epoch>"""
import sys, json, re, collections, statistics as st
js, gz, t0, t1 = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
lat = []
for line in open(js):
    d = json.loads(line); m, md = d["metrics"], d["metadata"]
    if md.get("benchmark_phase") != "profiling": continue
    tt = (m.get("time_to_first_token") or {}).get("value"); rl = (m.get("request_latency") or {}).get("value")
    if tt is None or rl is None: continue
    lat.append((tt / 1e3, rl / 1e3))
tot = sum(r for _, r in lat)
for x in (10, 30, 60, 120):
    s = [(t, r) for t, r in lat if t > x]
    print(f"TTFT>{x:>3}s: n={len(s):5d} ({len(s)/len(lat):5.2%} of reqs) hold {sum(r for _, r in s)/tot:6.2%} of request-time; their TTFT sum = {sum(t for t,_ in s)/tot:6.2%} of request-time")
q = collections.defaultdict(list)
for line in open(gz):
    p = line.split(" ", 3)
    if len(p) < 4 or p[1] != "6100" or not p[2].startswith("sglang:num_queue_reqs{"): continue
    ts = float(p[0])
    if ts < t0 or ts > t1: continue
    r = re.search(r'dp_rank="(\d+)"', p[2]); q[r.group(1) if r else "?"].append(float(p[3].split()[0]))
for k in sorted(q): v = q[k]; print(f"P dp_rank {k}: num_queue_reqs mean={st.mean(v):6.1f} p90={sorted(v)[int(.9*len(v))]:6.1f} max={max(v):6.0f} n={len(v)}")
