"""Steady-window metrics from an AgentX run's profile_export.jsonl, so screening rounds (2400 s) and formal rounds
(3600 s) compare on the same part of the replay (12-02: the first 20 scored minutes have 13% shorter contexts).
    python3 window_metrics.py profile_export.jsonl [FROM_S=1200] [TO_S=2400] [GPUS=4]
Profiling-phase requests that END inside [T0+FROM_S, T0+TO_S) (T0 = first profiling request start): count,
(input + output) tok/s/GPU and output tok/s/GPU over the window (the AgentX "total" metric's definition), TTFT and
ISL p50 / p90, mean output tokens per user second (interactivity proxy)."""
import json, sys
path = sys.argv[1]; a = float(sys.argv[2]) if len(sys.argv) > 2 else 1200; b = float(sys.argv[3]) if len(sys.argv) > 3 else 2400
gpus = int(sys.argv[4]) if len(sys.argv) > 4 else 4
rows = []; t0 = None
for line in open(path):
    d = json.loads(line); md, m = d.get("metadata", {}), d.get("metrics", {})
    if md.get("benchmark_phase") != "profiling" or "input_sequence_length" not in m: continue
    s, e = md["request_start_ns"] / 1e9, md["request_end_ns"] / 1e9
    t0 = s if t0 is None else min(t0, s)
    rows.append((s, e, m["input_sequence_length"]["value"], m.get("output_sequence_length", {}).get("value", 0),
                 m.get("time_to_first_token", {}).get("value"), m.get("output_token_throughput_per_user", {}).get("value")))
w = [r for r in rows if t0 + a <= r[1] < t0 + b]; span = b - a
def q(v, p): v = sorted(x for x in v if x is not None); return v[min(len(v) - 1, int(p * len(v)))] if v else float("nan")
tot = sum(r[2] + r[3] for r in w); out = sum(r[3] for r in w)
print(f"window {a:.0f}-{b:.0f} s: n {len(w)}  total tok/s/GPU {tot / span / gpus:,.0f}  output tok/s/GPU {out / span / gpus:,.0f}  "
      f"TTFT p50 {q([r[4] for r in w], .5) / 1000:.2f} p90 {q([r[4] for r in w], .9) / 1000:.2f} s  ISL p50 {q([r[2] for r in w], .5):,.0f} "
      f"p90 {q([r[2] for r in w], .9):,.0f}  interactivity p50 {q([r[5] for r in w], .5):.1f}")
