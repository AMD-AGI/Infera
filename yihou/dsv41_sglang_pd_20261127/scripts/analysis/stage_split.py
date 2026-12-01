#!/usr/bin/env python3
"""Per-stage request time split from an aiperf server_metrics_export.csv (histogram section).

Usage: stage_split.py <csv> <label> <out.json>
For every histogram metric (+stage/engine_type label) it sums count/sum over dp ranks and reports
mean = sum/count plus the per-rank p50/p90 estimates (aiperf bucket estimates; ranges only).
"""
import collections, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smx import load


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


rows = [d for d in load(sys.argv[1]) if d.get("Type") == "histogram"]
agg = collections.OrderedDict()
for d in rows:
    c, s = f(d.get("count")), f(d.get("sum"))
    if not c:
        continue
    key = (d["Endpoint"].split(":")[-1], d["Metric"], d.get("stage", ""), d.get("engine_type", "") or d.get("engine", ""))
    a = agg.setdefault(key, {"count": 0, "sum": 0.0, "p50": [], "p90": [], "ranks": 0})
    a["count"] += c
    a["sum"] += s
    a["ranks"] += 1
    for q in ("p50", "p90"):
        v = f(d.get(f"{q}_estimate"))
        if v is not None:
            a[q].append(v)
out = []
for (port, m, stage, et), a in agg.items():
    r = {"port": port, "metric": m, "stage": stage, "engine": et, "count": int(a["count"]), "mean": a["sum"] / a["count"],
         "p50_rank_range": [min(a["p50"]), max(a["p50"])] if a["p50"] else None,
         "p90_rank_range": [min(a["p90"]), max(a["p90"])] if a["p90"] else None, "ranks": a["ranks"]}
    out.append(r)
    print(f"{sys.argv[2]} {port} {m}{'['+stage+']' if stage else ''}{'('+et+')' if et else ''} n={r['count']} mean={r['mean']:.4g} p50~{r['p50_rank_range']} p90~{r['p90_rank_range']}")
json.dump(out, open(sys.argv[3], "w"), indent=1)
