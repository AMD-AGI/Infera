#!/usr/bin/env python3
"""Parse an aiperf server_metrics_export.csv (gauge / counter / histogram sections) into JSON,
and print a compact view of selected metrics.

Usage: aiperf_server_metrics.py CSV --label NAME --out-json OUT [--grep REGEX ...]
The CSV covers the aiperf profiling phase only (aiperf scrapes /metrics during profiling).
Columns are taken from each section's own header row.
"""
import argparse, csv, json, re, sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv"); ap.add_argument("--label", required=True); ap.add_argument("--out-json", required=True)
    ap.add_argument("--grep", action="append", default=[])
    a = ap.parse_args()
    rows = []
    header = None
    with open(a.csv, newline="") as f:
        for rec in csv.reader(f):
            if not rec or (rec[0].startswith("#")):
                header = None if not rec else header
                continue
            if rec[0] == "Endpoint":
                header = rec; continue
            if header is None: continue
            d = {k: v for k, v in zip(header, rec) if v != ""}
            d.pop("Description", None)
            rows.append(d)
    with open(a.out_json, "w") as f:
        json.dump({"label": a.label, "csv": a.csv, "rows": rows}, f, indent=0)
    pats = [re.compile(g) for g in a.grep]
    skip = {"Endpoint", "Type", "Metric", "Unit", "buckets", "model_name", "pp_rank", "moe_ep_rank", "tp_rank"}
    for d in rows:
        if pats and not any(p.search(d.get("Metric", "")) for p in pats): continue
        lab = {k: v for k, v in d.items() if k not in skip and not re.match(r"^(avg|min|max|std|p\d+|p\d+_estimate|total|rate|rate_.*|count|count_rate|sum|sum_rate)$", k)}
        t = d.get("Type", "?")
        if t == "gauge":
            vals = f"avg={d.get('avg')} p50={d.get('p50')} p90={d.get('p90')} max={d.get('max')}"
        elif t == "counter":
            vals = f"total={d.get('total')} rate={d.get('rate')}"
        else:
            vals = f"count={d.get('count')} avg={d.get('avg')} p50~{d.get('p50_estimate')} p90~{d.get('p90_estimate')} p99~{d.get('p99_estimate')} sum={d.get('sum')}"
        print(f"{d['Endpoint']} {t} {d['Metric']} {lab} {vals}")

if __name__ == "__main__":
    main()
