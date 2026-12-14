# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""KF2 phase3: EP-imbalance metrics from 4-rank TP4 traces (VERIFY steps, compute stream 7).
Per (step, layer): compact-A4 expert time per rank (_expert_a4 pair); spread = max - min; wait = max - mean;
per rank: muse_finalize_allreduce median; VERIFY window median; bs from the step annotation.
Usage: python3 ep_trace_cmp.py DIR [DIR...] (each DIR holds tp{0..3}.trace.json.gz)"""

import gzip
import json
import re
import statistics as st
import sys

for d in sys.argv[1:]:
    per, fin, win, bs = {}, {}, [], []
    for r in range(4):
        ev = json.load(gzip.open(f"{d}/tp{r}.trace.json.gz", "rt"))["traceEvents"]
        steps = sorted(
            (e["ts"], e["ts"] + e["dur"], e["name"])
            for e in ev
            if e.get("cat") == "gpu_user_annotation" and e["name"].startswith("step[VERIFY")
        )
        ks = sorted(
            (e["ts"], e["dur"], e["name"])
            for e in ev
            if e.get("cat") == "kernel" and e["args"].get("stream") == 7
        )
        S, F = [], []
        for a, b, n in steps:
            ea = [x for t, x, k in ks if a <= t < b and k.startswith("_expert_a4")]
            S.append([ea[2 * i] + ea[2 * i + 1] for i in range(len(ea) // 2)])
            F += [x for t, x, k in ks if a <= t < b and k.startswith("muse_finalize_allreduce")]
            if r == 0:
                win.append((b - a) / 1e3)
                bs.append(int(re.search(r"bs=(\d+)", n).group(1)))
        per[r], fin[r] = S, F
    ns = min(len(per[r]) for r in per)
    spread, wait, mean_ = [], 0.0, 0.0
    for s in range(ns):
        for launch_index in range(min(len(per[r][s]) for r in per)):
            m = [per[r][s][launch_index] for r in range(4)]
            spread.append(max(m) - min(m))
            wait += max(m) - st.mean(m)
            mean_ += st.mean(m)
    print(
        f"== {d.split('/')[-1]}: VERIFY steps {ns}, bs {sorted(set(bs))}, VERIFY median {st.median(win):.2f} ms"
    )
    print(
        f"   per-layer _expert_a4 spread (max-min) median {st.median(spread):.1f} us, mean {st.mean(spread):.1f} us"
    )
    print(
        f"   per step: sum(max-mean) {wait / ns / 1e3:.2f} ms, sum(mean) {mean_ / ns / 1e3:.2f} ms"
    )
    print(
        "   finalize_AR median per rank: "
        + " ".join(f"TP{r} {st.median(fin[r]):.1f}" for r in range(4))
        + f" us; sum/step TP0 {sum(fin[0]) / ns / 1e3:.2f} ms"
    )
