#!/usr/bin/env python3
"""aiperf profile_export.jsonl -> profiling-phase TTFT / latency distribution, overall and by ISL bucket. Usage: ttft.py <jsonl>..."""
import sys, json, statistics as st
def q(v, p): v = sorted(v); return v[min(len(v) - 1, int(p * len(v)))] if v else float("nan")
for path in sys.argv[1:]:
    rows = []
    for line in open(path):
        d = json.loads(line); m, md = d.get("metrics", {}), d.get("metadata", {})
        if md.get("benchmark_phase") != "profiling" or md.get("was_cancelled"): continue
        g = lambda k: (m.get(k) or {}).get("value")
        if g("time_to_first_token") is None: continue
        rows.append((g("input_sequence_length") or 0, g("time_to_first_token") / 1e3, (g("request_latency") or 0) / 1e3, g("output_sequence_length") or 0))
    t = [r[1] for r in rows]
    print(f"== {path.split('/runs/')[-1].split('/')[0]} n={len(rows)} TTFT mean={st.mean(t):.2f}s p50={q(t,.5):.2f} p90={q(t,.9):.2f} p99={q(t,.99):.2f} max={max(t):.1f}  "
          f"latency mean={st.mean(r[2] for r in rows):.2f}s  ISL mean={st.mean(r[0] for r in rows):.0f}  OSL mean={st.mean(r[3] for r in rows):.0f}")
    edges = [0, 2000, 8000, 32000, 64000, 128000, 1e9]
    for lo, hi in zip(edges, edges[1:]):
        b = [r for r in rows if lo <= r[0] < hi]
        if b: bt = [r[1] for r in b]; print(f"   ISL [{lo:>6.0f},{hi:>7.0f}) n={len(b):5d} share={len(b)/len(rows):5.1%} TTFT mean={st.mean(bt):6.2f} p50={q(bt,.5):6.2f} p90={q(bt,.9):6.2f}")
