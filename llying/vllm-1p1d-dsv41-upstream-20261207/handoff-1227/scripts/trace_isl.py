"""Context-length distribution of the AgentX trace (semianalysisai/cc-traces-weka-062126): per request in, out and
in + out tokens -> max, p99.9, p99, p50 and how many requests exceed 256K / 384K / 512K / 768K. Decides whether
--max-model-len can drop from the 1M default (vllm-feature-survey #2c). Streams the file (run on a compute node).
    python3 trace_isl.py traces.jsonl"""
import json, sys
ins, tot = [], []
other = {}
def walk(reqs):
    # Subagent groups carry their own nested "requests" instead of in / out.
    for r in reqs:
        if "in" in r:
            ins.append(r["in"]); tot.append(r["in"] + r.get("out", 0))
        elif isinstance(r.get("requests"), list):
            walk(r["requests"])
        else:
            k = tuple(sorted(r)); other[k] = other.get(k, 0) + 1
for line in open(sys.argv[1]):
    walk(json.loads(line)["requests"])
if other: print("entries without in / requests:", other)
def q(v, p): return v[min(len(v) - 1, int(p * len(v)))]
for name, v in (("in", sorted(ins)), ("in+out", sorted(tot))):
    print(f"{name}: n {len(v)} max {v[-1]:,} p99.9 {q(v, .999):,} p99 {q(v, .99):,} p50 {q(v, .5):,} | "
          + " ".join(f">{k // 1024}K {sum(x > k for x in v)}" for k in (262144, 393216, 524288, 786432)))
