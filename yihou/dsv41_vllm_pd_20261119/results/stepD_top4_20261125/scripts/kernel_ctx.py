"""For kernels matching a regex: stream, dur, and the launching CPU op / python stack via correlation id (step D)."""
import gzip, json, sys, re, collections
p, pat = sys.argv[1], re.compile(sys.argv[2])
ev = json.load(gzip.open(p))["traceEvents"]
k = [e for e in ev if e.get("ph") == "X" and e.get("cat") == "kernel" and pat.search(e["name"])]
corr = {e["args"].get("correlation") for e in k}
rt = {e["args"]["correlation"]: e for e in ev if e.get("cat") == "cuda_runtime" and e.get("args", {}).get("correlation") in corr}
cpu = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("cpu_op", "python_function", "user_annotation")]
def parents(t):
    return sorted([e for e in cpu if e["ts"] <= t <= e["ts"] + e["dur"]], key=lambda e: -e["ts"])[:6]
st = collections.Counter((e["args"].get("stream"), round(e["dur"] / 1000, 2)) for e in k)
print("stream,dur_ms counts:", st.most_common(6))
for e in k[:2]:
    r = rt.get(e["args"].get("correlation"))
    print("--", e["name"][:80], "stream", e["args"].get("stream"), "dur_ms", e["dur"] / 1000, "grid", e["args"].get("grid"))
    if r:
        for c in parents(r["ts"]): print("   ", c["cat"], c["name"][:120])
