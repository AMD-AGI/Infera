#!/usr/bin/env python3
"""Scheduler-loop wall-time split per engine role / DP rank from an aiperf server-metrics JSON
written by aiperf_server_metrics.py (sglang:scheduler_stage_seconds, scheduler_idle_seconds,
scheduler_iterations counters; totals over the aiperf profiling window).

Usage: ef_sched_stage.py research/data/ef_srvmetrics_<label>.json
"""
import collections, json, sys

def main():
    d = json.load(open(sys.argv[1]))
    agg = collections.defaultdict(float); idle = collections.defaultdict(float); it = collections.defaultdict(float)
    for row in d["rows"]:
        m = row.get("Metric"); key = (row.get("engine_type"), row.get("dp_rank"))
        if m == "sglang:scheduler_stage_seconds":
            name = row.get("kind") or row.get("category") or row.get("rank_state") or "?"
            agg[(key, name)] += float(row.get("total", 0))
        elif m == "sglang:scheduler_idle_seconds":
            idle[key] += float(row.get("total", 0))
        elif m == "sglang:scheduler_iterations":
            it[key] += float(row.get("total", 0))
    for k in sorted({kk[0] for kk in agg}):
        tot = sum(v for kk, v in agg.items() if kk[0] == k)
        parts = sorted(((kk[1], v) for kk, v in agg.items() if kk[0] == k), key=lambda x: -x[1])
        print(k, f"sum={tot:.0f}s idle={idle[k]:.0f}s iters={it[k]:.0f}",
              " ".join(f"{n}={v / tot * 100:.1f}%" for n, v in parts if v / tot > 0.005))

if __name__ == "__main__":
    main()
