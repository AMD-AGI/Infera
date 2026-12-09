#!/usr/bin/env python3
"""Compare scored runs on what the engine controls, not on tok/s alone.

tok/s/GPU is ~99% input tokens, and the mean input of completed requests moves by ~2% between runs, so compare qps
(throughput = qps x tokens per request) and split each session's cycle (= concurrency / qps) into client idle time,
TTFT and decode time. Also prints the server-side per-stage p50 / mean (prefill forward, KV transfer).

    cycle_breakdown.py RUN_DIR [RUN_DIR ...]      # results/<item>
"""
import csv, glob, json, sys

print(f"{'run':44s} {'tok/s':>7s} {'qps':>6s} {'in_k':>6s} {'cycle':>6s} {'idle':>6s} {'TTFT':>5s} {'dec':>6s} {'dec tok/s':>9s}  fwd p50/avg  xfer p50/avg")
for run in sys.argv[1:]:
    p = glob.glob(f"{run}/agentx/agentx_conc*.json")
    if not p: continue
    j = json.load(open(p[0])); conc = j["conc"]; m = j["request_metrics"]; L = m["latency"]
    qps = m["qps"]["mean"]; e2e = L["e2el"]["mean"]; ttft = L["ttft"]["mean"]; out = m["tokens"]["output_actual"]["mean"]
    stage = {}
    for f in glob.glob(f"{run}/agentx/aiperf_artifacts/server_metrics_export.csv"):
        hdr = None
        for row in csv.reader(open(f)):
            if row and row[0] == "Endpoint": hdr = row; continue
            if not hdr or "count" not in hdr or len(row) < len(hdr) or row[2] != "sglang:per_stage_req_latency_seconds": continue
            r = dict(zip(hdr, row))
            if r.get("pp_rank", "0") in ("0", "") and r.get("stage") in ("prefill_forward", "prefill_transfer_kv_cache"):
                stage[r["stage"]] = (float(r["p50_estimate"]), float(r["avg"]))
    f = stage.get("prefill_forward", (0, 0)); x = stage.get("prefill_transfer_kv_cache", (0, 0))
    print(f"{run.rstrip('/').split('/')[-1][-44:]:44s} {m['throughput']['per_gpu']['total_tput_tps']:7.0f} {qps:6.3f} {m['tokens']['input']['mean'] / 1e3:6.1f}"
          f" {conc / qps:6.2f} {conc / qps - e2e:6.2f} {ttft:5.2f} {e2e - ttft:6.2f} {out / (e2e - ttft):9.1f}  {f[0]:4.2f}/{f[1]:4.2f}   {x[0]:4.2f}/{x[1]:4.2f}")
