# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""KF2 phase3: prefill / prefix-hit statistics from SGLang TP0 scheduler logs (FOOWW vs base). Window = from the first
TP0 Decode line + --skip minutes to the last TP0 Decode line. Usage: python3 prefill_stats.py [--skip 10] LOG..."""

import argparse
import gzip
import re
import statistics as st
from datetime import datetime, timedelta

p = argparse.ArgumentParser()
p.add_argument("--skip", type=float, default=10)
p.add_argument("logs", nargs="+")
a = p.parse_args()
RP = re.compile(
    r"\[(\S+ \S+) TP0[^\]]*\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+),.*#running-req: (\d+), #queue-req: (\d+)"
)
RD = re.compile(
    r"\[(\S+ \S+) TP0[^\]]*\] Decode batch, #running-req: (\d+), #full token: (\d+),.*gen throughput \(token/s\): ([\d.]+)"
)
for f in a.logs:
    op = gzip.open if f.endswith(".gz") else open
    P, D = [], []
    for line in op(f, "rt", errors="replace"):
        m = RP.search(line)
        if m:
            P.append((m.group(1),) + tuple(int(x) for x in m.groups()[1:]))
            continue
        m = RD.search(line)
        if m:
            D.append((m.group(1), int(m.group(2)), int(m.group(3)), float(m.group(4))))
    if not D:
        print(f, "no decode lines")
        continue
    t0 = (datetime.fromisoformat(D[0][0]) + timedelta(minutes=a.skip)).isoformat(sep=" ")
    t1 = D[-1][0]
    P = [x for x in P if t0 <= x[0] <= t1]
    D = [x for x in D if t0 <= x[0] <= t1]
    h = (datetime.fromisoformat(t1) - datetime.fromisoformat(t0)).total_seconds() / 3600
    new = sum(x[2] for x in P)
    cached = sum(x[3] for x in P)
    seqs = sum(x[1] for x in P)
    big = [x for x in P if x[2] >= 16000]
    print(f"== {f.split('/')[-2] if '/' in f else f}  window {t0[11:16]}-{t1[11:16]} ({h:.2f} h)")
    print(
        f"   prefill batches/h {len(P) / h:.0f} | new-seq/h {seqs / h:.0f} | new tok/h {new / h / 1e6:.2f}M | cached tok/h {cached / h / 1e6:.1f}M"
        f" | hit {cached / (cached + new):.3f} | >=16k batches/h {len(big) / h:.0f} | cached=0 share {sum(1 for x in P if x[3] == 0) / len(P):.2f}"
        f" | cached per new-seq {cached / max(1, seqs) / 1e3:.1f}k | queue mean {st.mean(x[5] for x in P):.2f}"
        f" | running median {st.median(x[1] for x in D)} | ctx/req median {st.median(x[2] / max(1, x[1]) for x in D) / 1e3:.0f}k"
    )
