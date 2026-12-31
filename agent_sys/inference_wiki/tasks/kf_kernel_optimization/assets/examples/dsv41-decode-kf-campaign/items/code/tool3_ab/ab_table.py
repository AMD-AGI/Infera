"""Summarise ab_t3.sh runs: per run median step ms (steps after the first 3), realized accept, overlay hits; per B and
arm the mean of its two mirrored runs, delta vs arm A. Usage: python3 ab_table.py WORK_DIR/iterations TAG"""
import glob
import json
import os
import re
import statistics
import sys

it, tag = sys.argv[1], sys.argv[2]
rows = {}
print("| run | rc | step ms p50 | mean | accept | overlay hits (rank-0 pid sample) |")
print("|---|---|---|---|---|---|")
for d in sorted(glob.glob(os.path.join(it, f"ab{tag}_b*")), key=lambda p: (int(re.search(r"_b(\d+)_", p).group(1)),
                                                                          int(re.search(r"_b\d+_(\d+)_", p).group(1)))):
    n = os.path.basename(d)
    m = re.match(rf"ab{tag}_b(\d+)_(\d+)_(.+)$", n)
    B, arm = int(m.group(1)), m.group(3)
    try:
        rc = json.load(open(os.path.join(d, "launch_status.json")))["exit_code"]
    except Exception:
        rc = "?"
    st = []
    try:
        for line in open(os.path.join(d, "steps_maintainer.jsonl")):
            r = json.loads(line)
            if r["iteration"] > 3:
                st.append(r["seconds"] * 1e3)
        acc = json.load(open(os.path.join(d, "result_maintainer.json")))["realized_accept_length"]
    except Exception:
        acc = None
    hits = {}
    for f in glob.glob(os.path.join(d, "kfov", "*.json")):
        for k, v in json.load(open(f))["hits"].items():
            hits[k] = max(hits.get(k, 0), v)
    p50 = statistics.median(st) if st else None
    mean = statistics.mean(st) if st else None
    print(f"| {n} | {rc} | {p50 and round(p50, 3)} | {mean and round(mean, 3)} | {acc and round(acc, 3)} | "
          f"{json.dumps(hits) if hits else '-'} |")
    if p50:
        rows.setdefault(B, {}).setdefault(arm, []).append(p50)
print()
print("| B/rank | arm | runs | step ms (mean of mirrored p50) | delta vs A |")
print("|---|---|---|---|---|")
for B in sorted(rows):
    a = statistics.mean(rows[B]["A"]) if "A" in rows[B] else None
    for arm, v in rows[B].items():
        m = statistics.mean(v)
        d = f"{(m / a - 1) * 100:+.2f}%" if a else "-"
        print(f"| {B} | {arm} | {len(v)} | {m:.3f} | {d} |")
