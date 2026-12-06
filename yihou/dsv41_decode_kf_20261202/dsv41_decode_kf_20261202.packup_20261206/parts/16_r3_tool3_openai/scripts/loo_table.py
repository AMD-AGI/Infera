"""LOO table for r3_loo_oai.sh runs (forge2 12-05): per run the median decode-step ms (steps after the first 3, as
ab_table.py), per (B, L, arm) the mean / min / max over its reps, and the LOO contribution of the left-out op =
step(X minus op) - step(X) in ms and % of X (positive = the op saves time). Arms: X = all 6 ops, Xi = no indexer,
Xt = no topk. usage: python3 loo_table.py <iterations dir> <TAG>   (read-only)"""
import glob
import json
import os
import re
import statistics
import sys

it, tag = sys.argv[1], sys.argv[2]
ARMS = {"moe-indexer-smla-mhc-gemm-topk": "X", "moe-smla-mhc-gemm-topk": "Xi", "moe-indexer-smla-mhc-gemm": "Xt"}
runs = {}
print("| run | rc | step ms p50 | accept | idx_* hits | topk hits (covered / orig) | arm check |")
print("|---|---|---|---|---|---|---|")
for d in sorted(glob.glob(os.path.join(it, f"ab{tag}_b*"))):
    n = os.path.basename(d)
    m = re.match(rf"ab{tag}_b(\d+)_l(\d+)k_(\d+)_(.+)$", n)
    if not m:
        continue
    B, L, K, arm = int(m.group(1)), int(m.group(2)), int(m.group(3)), ARMS.get(m.group(4), m.group(4))
    try:
        rc = json.load(open(os.path.join(d, "launch_status.json")))["exit_code"]
    except Exception:
        rc = "?"
    st, acc = [], None
    try:
        for line in open(os.path.join(d, "steps_yihou.jsonl")):
            r = json.loads(line)
            if r["iteration"] > 3:
                st.append(r["seconds"] * 1e3)
        acc = json.load(open(os.path.join(d, "result_yihou.json")))["realized_accept_length"]
    except Exception:
        pass
    p50 = statistics.median(st) if st else None
    idx = topk = topk_o = 0
    for f in glob.glob(os.path.join(d, "kfov", "kfov_*.json")):
        if os.path.basename(f).startswith("kfov_state_"):
            continue
        h = json.load(open(f)).get("hits") or {}
        idx += sum(v for k, v in h.items() if k.startswith("idx_"))
        topk += h.get("topk", 0)
        topk_o += sum(v for k, v in h.items() if k.startswith("topk_orig"))
    # proof the arm is what its name says: Xi must show no idx_* hits, Xt no topk hits; X must show both
    ok = {"X": idx > 0 and topk > 0, "Xi": idx == 0 and topk > 0, "Xt": idx > 0 and topk == 0}.get(arm)
    print(f"| {n} | {rc} | {p50 and round(p50, 3)} | {acc and round(acc, 3)} | {idx} | {topk} / {topk_o} | "
          f"{'OK' if ok else ('MISMATCH' if ok is not None else '-')} |")
    if ok is False:
        p50 = None   # a run whose hits contradict its arm is not used
    if p50 and rc == 0:
        runs.setdefault((B, L), {}).setdefault(arm, []).append(p50)
print()
print("| B | L | X ms (n, min-max) | Xi ms (n) | Xt ms (n) | indexer saves ms (%) | topk saves ms (%) |")
print("|---|---|---|---|---|---|---|")
for (B, L), a in sorted(runs.items()):
    def s(k):
        v = a.get(k)
        return (statistics.mean(v), len(v), min(v), max(v)) if v else None
    x, xi, xt = s("X"), s("Xi"), s("Xt")
    def contrib(o):
        return f"{o[0] - x[0]:+.3f} ({100 * (o[0] - x[0]) / x[0]:+.2f}%)" if o and x else "-"
    fx = f"{x[0]:.3f} ({x[1]}, {x[2]:.3f}-{x[3]:.3f})" if x else "-"
    print(f"| {B} | {L}k | {fx} | {xi and f'{xi[0]:.3f} ({xi[1]})' or '-'} | {xt and f'{xt[0]:.3f} ({xt[1]})' or '-'} | "
          f"{contrib(xi)} | {contrib(xt)} |")
