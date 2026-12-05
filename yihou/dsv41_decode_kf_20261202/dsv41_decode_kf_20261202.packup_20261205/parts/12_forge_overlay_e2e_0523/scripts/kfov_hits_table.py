"""kfov_hits_table.py <kfov dir> [label]: per-op hit totals of a Forge-overlay run (stdlib only, read-only).
Written for packup_20261205 part 12. Two snapshots per process:
  report = kfov_<pid>.json (written at activation-report time; this is what the overlay's summarize.py totals)
  state  = kfov_state_<pid>.json (periodic dump every KFOV_DUMP_S s; the LAST dump before shutdown)
Counters are Python-level calls of the shim. Under CUDA-graph replay the shim is not called, so the numbers count
graph-capture forwards plus eager calls, not served decode steps (see notes.md)."""
import glob, json, os, re, sys
d = sys.argv[1]; label = sys.argv[2] if len(sys.argv) > 2 else d
def grp(k):
    if k.startswith("smla_orig"):
        m = re.match(r"smla_orig_([a-z_]+?)(?:_n\d+)?$", k); return ("smla", "orig:" + (m.group(1) if m else k))
    if k.startswith("smla"): return ("smla", "kf")
    if k.startswith("topk_orig"): return ("topk", "orig:" + k[len("topk_orig_"):])
    if k == "topk": return ("topk", "kf")
    if k.startswith("idx_orig") or k.startswith("indexer_orig"): return ("indexer", "orig:" + k)
    if k.startswith("idx"): return ("indexer", "kf:" + k[4:])
    if k.startswith("mhc_orig"): return ("mhc", "orig:" + k)
    if k.startswith("mhc"): return ("mhc", "kf:" + k[4:])
    if k.startswith("gemm_orig"): return ("gemm", "orig:" + k)
    if k.startswith("gemm"): return ("gemm", "kf")
    return ("other", k)
for kind, pat in (("report", "kfov_[0-9]*.json"), ("state(last dump)", "kfov_state_*.json")):
    tot = {}; nproc = 0
    for f in sorted(glob.glob(os.path.join(d, pat))):
        try: j = json.load(open(f))
        except Exception: continue
        h = j.get("hits") or {}
        if not isinstance(h, dict) or not h: continue
        nproc += 1
        for k, v in h.items():
            g = grp(k); tot.setdefault(g[0], {}); tot[g[0]][g[1]] = tot[g[0]].get(g[1], 0) + v
    print(f"## {label}: {kind}, processes with hits: {nproc}")
    print("| op | kf hits | orig (fallback) hits | breakdown |"); print("|---|---|---|---|")
    for op in sorted(tot):
        kf = sum(v for k, v in tot[op].items() if k.startswith("kf")); og = sum(v for k, v in tot[op].items() if k.startswith("orig"))
        br = ", ".join(f"{k}={v}" for k, v in sorted(tot[op].items()))
        print(f"| {op} | {kf} | {og} | {br} |")
    print()
