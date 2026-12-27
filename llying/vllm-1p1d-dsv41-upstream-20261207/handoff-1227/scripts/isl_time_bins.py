"""ISL distribution of an AgentX run by time bin of the scored window (does a shorter DURATION shift it?).
    python3 isl_time_bins.py profile_export.jsonl [BIN_S=1200]
Per bin of request_start (profiling phase): requests, mean / p50 / p90 / p99 input tokens, share > 128K / 256K / 512K,
mean output tokens, mean turn_index, and the prompt-token-weighted mean ISL (what P actually processes). Warmup listed apart."""
import json, sys
path, bin_s = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1200
rows = []
for line in open(path):
    d = json.loads(line); m, md = d.get("metrics", {}), d.get("metadata", {})
    if "input_sequence_length" not in m: continue
    rows.append((md.get("benchmark_phase"), md["request_start_ns"] / 1e9, m["input_sequence_length"]["value"],
                 m.get("output_sequence_length", {}).get("value", 0), md.get("turn_index", 0)))
prof = [r for r in rows if r[0] == "profiling"]; t0 = min(r[1] for r in prof)
def q(v, p): return v[min(len(v) - 1, int(p * len(v)))]
def show(name, rs):
    v = sorted(r[2] for r in rs); n = len(v)
    if not n: return
    print(f"{name:>14}: n {n:6d}  ISL mean {sum(v)/n:9,.0f} p50 {q(v,.5):9,.0f} p90 {q(v,.9):9,.0f} p99 {q(v,.99):9,.0f}  "
          f">128K {sum(x>131072 for x in v)/n:5.1%} >256K {sum(x>262144 for x in v)/n:5.1%} >512K {sum(x>524288 for x in v)/n:5.1%}  "
          f"tok-weighted ISL {sum(x*x for x in v)/sum(v):9,.0f}  OSL mean {sum(r[3] for r in rs)/n:6.0f}  turn mean {sum(r[4] for r in rs)/n:5.1f}")
show("warmup", [r for r in rows if r[0] == "warmup"])
k = 0
while True:
    rs = [r for r in prof if t0 + k * bin_s <= r[1] < t0 + (k + 1) * bin_s]
    if not rs: break
    show(f"{k*bin_s//60}-{(k+1)*bin_s//60} min", rs); k += 1
show("whole scored", prof)
