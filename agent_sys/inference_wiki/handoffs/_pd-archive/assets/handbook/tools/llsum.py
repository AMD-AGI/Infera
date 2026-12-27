#!/usr/bin/env python3
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
# llsum - one comparable summary row per PD AgentX run.
# Purpose : put the AgentX score next to qps, ISL mean, TTFT p50/p90, TPOT mean, GPU/CPU cache hit, dropped errors
#           and four stage-histogram p50/p90 values (KV-transfer latency s, prefill transfer stage s, prefill queue s,
#           decode "transferred" stage s), so a run is judged on more than the score (handoff:analysis-toolkit,
#           handoff:measurement-discipline node judge-beyond-score).
# Inputs  : argv[1] = ${RUN_DIR} (one run directory) containing agentx/agentx_conc<C>.json and, optionally,
#           agentx/**/server_metrics_export.csv (aiperf server-metrics scrape). Needs hist.py next to this file.
# Outputs : stdout: a header line and one row (space separated).
# Origin  : pack-up llrepro-c104-tail (2026-10-28), scripts/llsum (identical in all llrepro pack-ups 10-24 .. 10-28).
#           Desensitized: the hist.py path (was a shared-filesystem path) now resolves next to this file; logic unchanged.
# usage   : python3 -I llsum.py ${RUN_DIR}
import glob
import json
import os
import subprocess
import sys

rd = sys.argv[1]
hist = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hist.py")
d = json.load(open(glob.glob(f"{rd}/agentx/agentx_conc*.json")[0]))
reqm = d["request_metrics"]
cache = d["server_metrics"]["cache"]
lat = reqm["latency"]
row = [
    rd.rstrip("/").split("/")[-1],
    "{:.0f}".format(reqm["throughput"]["per_gpu"]["total_tput_tps"]),
    "{:.3f}".format(reqm["qps"]["mean"]),
    "{:.0f}".format(reqm["tokens"]["input"]["mean"]),
    "{:.2f}".format(lat["ttft"]["p50"]),
    "{:.2f}".format(lat["ttft"]["p90"]),
    "%.1f" % (lat["tpot"]["mean"] * 1e3),
    "{:.3f}".format(cache["gpu_cache_hit_rate"]),
    "{:.3f}".format(cache["cpu_cache_hit_rate"]),
    str(d["request_accounting"]["records_error_dropped"]),
]
csvs = glob.glob(f"{rd}/agentx/**/server_metrics_export.csv", recursive=True)
h = {}
if csvs:
    try:
        h = json.loads(
            subprocess.run(
                ["python3", "-I", hist, "llr", csvs[0]], capture_output=True, text=True
            ).stdout
        )
    except ValueError:
        pass
for k, s in [
    ("prefill|kv_transfer_latency_ms|", 1e-3),
    ("prefill|per_stage_req_latency_seconds|prefill_transfer_kv_cache", 1),
    ("prefill|queue_time_seconds|", 1),
    ("decode|per_stage_req_latency_seconds|decode_transferred", 1),
]:
    v = h.get(k)
    row += ["{:.2f}/{:.2f}".format(v["p50"] * s, v["p90"] * s) if v else "-"]
print(
    "round score qps isl ttft_p50 ttft_p90 tpot gpu_hit cpu_hit err kvlat xfer_stage pqueue dtransferred"
)
print(" ".join(row))
