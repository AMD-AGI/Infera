#!/usr/bin/env python3
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
# hist - summarize SGLang Prometheus histograms from an aiperf server_metrics_export.csv (profiling window), per role.
# Purpose : per (role, metric, stage): count, count-weighted average, p50 / p90 (p50/p90 = mean of the per-DP-rank
#           estimates, an approximation). Metrics: kv_transfer_{latency_ms,total_mb,speed_gb_s,bootstrap_ms,alloc_ms},
#           per_stage_req_latency_seconds, queue_time_seconds, dp_attention_sync_wait_seconds,
#           time_to_first_token_seconds. Used by llsum.py (handoff:analysis-toolkit; gauge traps: handoff:measurement-discipline node metric-semantics).
# Inputs  : argv[1] = label (free text), argv[2] = server_metrics_export.csv.
# Outputs : stdout: one JSON object {"label": ..., "<role>|<metric>|<stage>": {n, avg, p50, p90}, ...}.
# Origin  : pack-up v0521-baseline-xnode-g3g4 (2026-10-22), scripts/tools/hist (identical in g4tune-xfer and
#           dcpx-xnode-dcp4decode pack-ups); logic unchanged.
# Caveat  : when the CSV has no engine_type column, the role falls back to the endpoint port: port 29101 = prefill in
#           that harness. Change the port for your harness.
# usage   : python3 -I hist.py <label> <server_metrics_export.csv>
import collections as co
import csv
import json
import sys

lab, fp = sys.argv[1], sys.argv[2]
want = {
    "kv_transfer_latency_ms",
    "kv_transfer_total_mb",
    "kv_transfer_speed_gb_s",
    "kv_transfer_bootstrap_ms",
    "kv_transfer_alloc_ms",
    "per_stage_req_latency_seconds",
    "queue_time_seconds",
    "dp_attention_sync_wait_seconds",
    "time_to_first_token_seconds",
}
agg = co.defaultdict(lambda: [0, 0.0, [], []])
hdr = None
with open(fp, newline="") as f:
    for row in csv.reader(f):
        if not row or row[0].startswith("#"):
            continue
        if row[0] == "Endpoint":
            hdr = row
            continue
        if hdr is None or "count" not in hdr or row[1] != "histogram":
            continue
        d = dict(zip(hdr, row))
        m = d["Metric"].split(":", 1)[-1]
        if m not in want:
            continue
        role = d.get("engine_type") or ("prefill" if d["Endpoint"].endswith("29101") else "decode")
        key = (role, m, d.get("stage", ""))
        try:
            c = float(d["count"])
            s = float(d["sum"])
        except ValueError:
            continue
        a = agg[key]
        a[0] += c
        a[1] += s
        for col, i in (("p50_estimate", 2), ("p90_estimate", 3)):
            try:
                a[i].append(float(d[col]))
            except (ValueError, KeyError):
                pass
out = {"label": lab}
for (role, m, st), (c, s, p50, p90) in sorted(agg.items()):
    if c == 0:
        continue
    out[f"{role}|{m}|{st}"] = {
        "n": int(c),
        "avg": round(s / c, 3),
        "p50": round(sum(p50) / len(p50), 3) if p50 else None,
        "p90": round(sum(p90) / len(p90), 3) if p90 else None,
    }
print(json.dumps(out))
