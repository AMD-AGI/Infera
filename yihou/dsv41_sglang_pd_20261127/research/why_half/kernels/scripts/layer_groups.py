#!/usr/bin/env python3
"""Per-step sparse-MLA full-layer calls split into the first 2 (ratio-0 L0-1) and the rest (ratio-2 L2-19).
Usage: layer_groups.py <sglang|vllm> <trace.json.gz>"""
import gzip, json, re, sys, statistics as S
eng, path = sys.argv[1], sys.argv[2]
ev = json.load(gzip.open(path)); ev = ev.get("traceEvents", ev)
X = [e for e in ev if e.get("ph") == "X"]
if eng == "sglang":
    st = [e for e in X if str(e.get("name","")).startswith("step[") and e.get("cat") == "gpu_user_annotation" and e["dur"] < 1.5e6]
    full = re.compile(r"opus_mla_v4_prefill")
else:
    st = [e for e in X if e.get("cat") == "gpu_user_annotation" and (m := re.match(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)", str(e.get("name","")))) and int(m.group(2)) >= 16000 and int(m.group(4)) == 0 and e["dur"] > 1e5]
    full = re.compile(r"_sparse_mla_fp8_BLOCK_H_64")
K = sorted([e for e in X if e.get("cat") == "kernel" and full.search(str(e.get("name","")))], key=lambda e: e["ts"])
g01, g2, tot = [], [], []
for s in sorted(st, key=lambda e: e["ts"]):
    d = [k["dur"] for k in K if s["ts"] <= k["ts"] < s["ts"] + s["dur"]]
    if len(d) < 20: continue
    g01 += d[:2]; g2 += d[2:20]; tot.append(sum(d) / 1e3)
    print(f"{s['name'][:50]:50s} calls={len(d)} sum={sum(d)/1e3:.2f} ms L0-1={d[0]:.0f},{d[1]:.0f} us L2-19 mean={S.mean(d[2:20]):.0f} us")
print(f"# steps={len(tot)} L0-1 mean {S.mean(g01):.0f} us, L2-19 mean {S.mean(g2):.0f} us (min {min(g2):.0f} max {max(g2):.0f}), per-step sum mean {S.mean(tot):.2f} ms")
