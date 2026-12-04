"""compare.py name=path ...: the AgentX result table (InferenceX inferencex_result.json) of several runs."""
import json, sys
rows = [("tok/s/GPU", "throughput.per_gpu.total_tput_tps", 1), ("out tok/s/GPU", "throughput.per_gpu.output_tput_tps", 1),
        ("TPOT p50 ms", "latency.tpot.p50", 1e3), ("TPOT p90 ms", "latency.tpot.p90", 1e3), ("ITL p50 ms", "latency.itl.p50", 1e3),
        ("ITL p90 ms", "latency.itl.p90", 1e3), ("intvty p50", "latency.e2e_norm_intvty.p50", 1), ("TTFT p50 s", "latency.ttft.p50", 1),
        ("TTFT p90 s", "latency.ttft.p90", 1), ("qps mean", "qps.mean", 1), ("OSL mean", "tokens.output_actual.mean", 1),
        ("duration s", "throughput.duration_seconds", 1)]
runs = [a.split("=", 1) for a in sys.argv[1:]]
data = {n: json.load(open(p))["request_metrics"] for n, p in runs}
def get(d, k):
    for p in k.split("."): d = d[p]
    return d
print("| metric | " + " | ".join(n for n, _ in runs) + " |"); print("|---" * (len(runs) + 1) + "|")
for label, k, s in rows:
    print(f"| {label} | " + " | ".join(f"{get(data[n], k) * s:,.2f}" for n, _ in runs) + " |")
