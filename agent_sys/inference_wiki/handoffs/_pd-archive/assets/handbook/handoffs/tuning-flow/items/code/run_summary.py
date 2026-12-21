#!/usr/bin/env python3
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""One summary row per AgentX run (the row used for every one-variable comparison in the GLM-5.2 campaign).

Usage: run_summary.py <run_dir> [<run_dir> ...]
Reads <run_dir>/agentx/agentx_conc*.json (AIPerf/AgentX result) and prints:
round score qps isl ttft_p50 ttft_p90 tpot_ms gpu_hit cpu_hit err
score = total tok/s per GPU over all P+D GPUs (check the GPU denominator under PP/DCP).
"""

import glob
import json
import sys

COLS = "round score qps isl ttft_p50 ttft_p90 tpot_ms gpu_hit cpu_hit err"


def row(rd: str) -> str:
    files = glob.glob(f"{rd}/agentx/agentx_conc*.json")
    if not files:
        return f"{rd.rstrip('/').split('/')[-1]} no-result"
    d = json.load(open(files[0]))
    reqm = d["request_metrics"]
    lat = reqm["latency"]
    cache = d.get("server_metrics", {}).get("cache", {})
    vals = [
        rd.rstrip("/").split("/")[-1],
        "{:.0f}".format(reqm["throughput"]["per_gpu"]["total_tput_tps"]),
        "{:.3f}".format(reqm["qps"]["mean"]),
        "{:.0f}".format(reqm["tokens"]["input"]["mean"]),
        "{:.2f}".format(lat["ttft"]["p50"]),
        "{:.2f}".format(lat["ttft"]["p90"]),
        "%.1f" % (lat["tpot"]["mean"] * 1e3),
        "{:.3f}".format(cache.get("gpu_cache_hit_rate", float("nan"))),
        "{:.3f}".format(cache.get("cpu_cache_hit_rate", float("nan"))),
        str(d["request_accounting"]["records_error_dropped"]),
    ]
    return " ".join(vals)


if __name__ == "__main__":
    print(COLS)
    for a in sys.argv[1:]:
        print(row(a))
