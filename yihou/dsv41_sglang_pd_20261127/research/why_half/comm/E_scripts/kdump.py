#!/usr/bin/env python3
"""Per-kernel ms/step and calls/step inside step windows of a torch trace.
Usage: kdump.py <sglang|vllm> <trace.json.gz> [skip_first] [max_steps]
sglang: step = gpu_user_annotation 'step[EXTEND ...' ; vllm: 'execute_context_N(T)_generation_0(0)' with T>=16000."""
import gzip, json, re, sys, collections
eng, path = sys.argv[1], sys.argv[2]
skip = int(sys.argv[3]) if len(sys.argv) > 3 else 0
d = json.load(gzip.open(path)); ev = d.get("traceEvents", d)
X = [e for e in ev if e.get("ph") == "X"]
if eng == "sglang":
    st = [e for e in X if str(e.get("name","")).startswith("step[") and e.get("cat") == "gpu_user_annotation"]
else:
    st = []
    for e in X:
        if e.get("cat") != "gpu_user_annotation": continue
        m = re.match(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)", str(e.get("name","")))
        if m and int(m.group(2)) >= 16000 and int(m.group(4)) == 0: st.append(e)
st.sort(key=lambda e: e["ts"])
st = st[skip:]
if eng == "sglang": st = [s for s in st if s["dur"] < 1.5e6]
else: st = [s for s in st if s["dur"] > 1e5]
kern = sorted([e for e in X if e.get("cat") in ("kernel","gpu_memcpy","gpu_memset")], key=lambda e: e["ts"])
agg = collections.defaultdict(lambda: [0.0, 0])
walls = []
for s in st:
    t0, t1 = s["ts"], s["ts"] + s["dur"]; walls.append(s["dur"]/1e3)
    for k in kern:
        if t0 <= k["ts"] < t1:
            a = agg[k["name"]]; a[0] += k["dur"]; a[1] += 1
n = len(st)
print(f"# {path}\n# steps={n} names={[s['name'][:60] for s in st][:3]} wall_ms={['%.1f'%w for w in walls]}")
tot = sum(v[0] for v in agg.values())
print(f"# kernel_sum_ms_per_step={tot/1e3/n:.1f}")
for name, (t, c) in sorted(agg.items(), key=lambda x: -x[1][0]):
    if t/1e3/n < 0.05: continue
    print(f"{t/1e3/n:8.2f} ms  {c/n:7.1f} calls  {t/c:9.1f} us/call  {name[:200]}")
