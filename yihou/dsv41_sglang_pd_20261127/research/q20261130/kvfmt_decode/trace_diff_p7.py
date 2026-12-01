"""Kernel-time diff of two tool2 --trace chrome traces (rank 0, one eager decode step): per kernel name, total us and
count, sorted by |delta|. GPU kernels only (cat 'kernel'). Usage: python3 trace_diff_p7.py A/trace.json B/trace.json [N]"""
import collections, json, sys


def load(p):
    d = json.load(open(p))
    ev = d["traceEvents"] if isinstance(d, dict) else d
    tot, cnt = collections.Counter(), collections.Counter()
    for e in ev:
        if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"):
            tot[e["name"]] += e.get("dur", 0.0)
            cnt[e["name"]] += 1
    return tot, cnt


(ta, ca), (tb, cb) = load(sys.argv[1]), load(sys.argv[2])
n = int(sys.argv[3]) if len(sys.argv) > 3 else 20
print(f"total GPU us: A {sum(ta.values()):.1f}  B {sum(tb.values()):.1f}  delta {sum(tb.values()) - sum(ta.values()):+.1f}")
names = sorted(set(ta) | set(tb), key=lambda k: -abs(tb[k] - ta[k]))
for k in names[:n]:
    print(f"{tb[k] - ta[k]:+9.1f}  A {ta[k]:8.1f} x{ca[k]:<4d} B {tb[k]:8.1f} x{cb[k]:<4d} {k[:110]}")
