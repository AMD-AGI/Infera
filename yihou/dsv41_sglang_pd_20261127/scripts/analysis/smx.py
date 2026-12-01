#!/usr/bin/env python3
"""Parse an aiperf server_metrics_export.csv (3 sections: gauge, counter, histogram) into dict rows.

Usage: smx.py <csv> [regex-on-metric] [--type gauge|counter|histogram]
Prints Endpoint-port, type, metric, labels (dp_rank/stage/...) and the main stats.
"""
import csv
import re
import sys


def load(path):
    out = []
    header = None
    for row in csv.reader(l for l in open(path) if not l.startswith("#")):
        if not row or not any(row):
            header = None
            continue
        if row[0] == "Endpoint":
            header = row
            continue
        if header is None:
            continue
        d = dict(zip(header, row))
        out.append(d)
    return out


LABELS = ("engine", "reason", "dp_rank", "stage", "phase", "le", "cache_source", "cache_type", "kind", "mode", "category", "outcome", "rank_state", "engine_type")
STATS = {"gauge": ("avg", "p50", "p90", "max"), "counter": ("total", "rate"), "histogram": ("count", "sum", "avg", "p50_estimate", "p90_estimate")}


def fmt(d):
    lab = ",".join(f"{k}={d[k]}" for k in LABELS if d.get(k))
    st = " ".join(f"{k}={d.get(k)}" for k in STATS.get(d["Type"], ()))
    return f"{d['Endpoint'].split(':')[-1]} {d['Type'][:4]} {d['Metric']} [{lab}] {st}"


if __name__ == "__main__":
    rows = load(sys.argv[1])
    pat = re.compile(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else None
    typ = sys.argv[sys.argv.index("--type") + 1] if "--type" in sys.argv else None
    for d in rows:
        if "Type" not in d or (typ and d["Type"] != typ):
            continue
        if pat and not pat.search(d["Metric"]):
            continue
        print(fmt(d))
