#!/usr/bin/env python3
"""Build the side-by-side client table (per GPU / per role) from aiperf profile_export_aiperf.json files.

Usage: side_by_side.py <out.json>   (paths below are relative to the dsv41_sglang_pd_20261127 workspace)
"""
import json, sys
RUNS = [
    # label, aiperf json, total GPUs, P GPUs, D GPUs (colocated: P=D=all)
    ("vLLM PD R4 c640 (crusoe v3-033)", "debug/raw/crusoe/llying_repro/w/logs/pd1p1d-c640-r4-a4w4p-1124T1544/agentx-c640/result/conc_640/aiperf_artifacts/profile_export_aiperf.json", 4, 2, 2),
    ("SGLang #5034 CI c256", "/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_vllm_pd_20261119/notes/ix/pr5034/art/14426021305/x/t/logs/agentic/aiperf_artifacts/profile_export_aiperf.json", 4, 4, 4),
    ("SGLang #5034 repro crusoe c256", "debug/raw/crusoe/runs/s2-sgl-tp4dpa4ep4-c256/bench/aiperf_artifacts/profile_export_aiperf.json", 4, 4, 4),
    ("SGLang #5034 repro openai c256", "debug/raw/openai/s2o-sgl-tp4dpa4ep4-c256/bench/aiperf_artifacts/profile_export_aiperf.json", 4, 4, 4),
    ("SGLang PD-A P4D4 c256 FAST1200", "debug/raw/openai/s3a10f-p4d4-c256/bench/aiperf_artifacts/profile_export_aiperf.json", 8, 4, 4),
]
out = []
for label, path, g, p, d in RUNS:
    j = json.load(open(path))
    v = lambda k, s="avg": (j.get(k) or {}).get(s)
    dur = v("benchmark_duration")
    inp = v("total_isl") / dur
    outp = v("total_osl") / dur
    r = {
        "run": label, "gpus": g, "p_gpus": p, "d_gpus": d, "duration_s": round(dur),
        "total_tok_s_per_gpu": round((inp + outp) / g), "input_tok_s_per_gpu": round(inp / g), "output_tok_s_per_gpu": round(outp / g),
        "output_tok_s_per_D_gpu": round(outp / d), "qps": round(v("request_count") / dur, 3), "qps_per_gpu": round(v("request_count") / dur / g, 3),
        "isl_mean": round(v("input_sequence_length")), "osl_mean": round(v("output_sequence_length")),
        "ttft_p50_s": round(v("time_to_first_token", "p50") / 1000, 2), "ttft_p90_s": round(v("time_to_first_token", "p90") / 1000, 2),
        "itl_p50_ms": round(v("inter_token_latency", "p50"), 2), "itl_p90_ms": round(v("inter_token_latency", "p90"), 2),
        "e2el_mean_s": round(v("request_latency") / 1000, 2), "eff_concurrency": round(v("effective_concurrency"), 1),
        "eff_decode_conc": round(v("effective_decode_concurrency"), 1), "eff_prefill_conc": round(v("effective_prefill_concurrency"), 1),
        "err_pct": round(v("request_error_rate") or 0, 2), "theo_prefix_hit_pct": round(v("theoretical_prefix_cache_hit"), 2),
    }
    out.append(r)
json.dump(out, open(sys.argv[1], "w"), indent=1)
keys = list(out[0].keys())[1:]
print("| metric | " + " | ".join(r["run"] for r in out) + " |")
print("|---|" + "---|" * len(out))
for k in keys:
    print(f"| {k} | " + " | ".join(str(r[k]) for r in out) + " |")
