"""summarize_e2e.py <results/runs dir>: headline table (markdown + csv) from the copied inferencex_result.json of the
three 12-04 v3-182 runs (k5a182 = A native, k5x182 = X1 overlay inactive, k5q182 = X2 overlay5q active). Written at packup."""
import json, sys, os
R = sys.argv[1] if len(sys.argv) > 1 else "."
RUNS = [("A k5a182 (native)", "k5a182"), ("X1 k5x182 (overlay5, NOT active)", "k5x182"), ("X2 k5q182 (overlay5q, active)", "k5q182")]
KEYS = [("tok/s/GPU", "throughput.per_gpu.total_tput_tps", 1), ("out tok/s/GPU", "throughput.per_gpu.output_tput_tps", 1),
        ("ITL p50 ms", "latency.itl.p50", 1000), ("ITL p90 ms", "latency.itl.p90", 1000), ("TPOT p50 ms", "latency.tpot.p50", 1000),
        ("intvty p50", "latency.intvty.p50", 1), ("intvty p90", "latency.intvty.p90", 1), ("TTFT p50 s", "latency.ttft.p50", 1),
        ("TTFT p90 s", "latency.ttft.p90", 1), ("OSL mean", "tokens.output_actual.mean", 1)]
rows = {}
for name, t in RUNS:
    d = json.load(open(os.path.join(R, f"s16-{t}-2p1d4-stickyp2-mr1024-m085d084-c320/bench/inferencex_result.json")))
    m = d["request_metrics"]
    def g(path):
        x = m
        for p in path.split("."):
            x = x[p]
        return x
    rows[name] = {k: g(p) * s for k, p, s in KEYS}
    rows[name]["requests ok/total"] = f'{d["num_requests_successful"]}/{d["num_requests_total"]}'
    rows[name]["errors dropped"] = d["request_accounting"]["records_error_dropped"]
names = [n for n, _ in RUNS]; a = rows[names[0]]
print("| metric | " + " | ".join(names) + " | X2 vs A |"); print("|---" * (len(names) + 2) + "|")
for k, _, _ in KEYS:
    print(f"| {k} | " + " | ".join(f"{rows[n][k]:.3f}" for n in names) + f" | {100.0 * (rows[names[2]][k] / a[k] - 1):+.1f}% |")
for k in ("requests ok/total", "errors dropped"):
    print(f"| {k} | " + " | ".join(str(rows[n][k]) for n in names) + " | |")
