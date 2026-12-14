# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""KF2 phase3: summarize kf2-swamid-r0 `[kf2-match]` counters (SGLANG_YIHOU_KF2_MATCH_STATS) of one or more server logs.
Counters are cumulative per scheduler; per log the TP0 lines are differenced between the first line at/after
(first TP0 Decode line + --skip minutes) and the last line. Reports per 'all' and 'first' (first match of a request):
matches, requested / matched / full-KV-hit tokens, how often the full-KV hit was cut (truncated by SWA: split = match
ended inside an inserted span, node_end = at a node end) and the tokens lost, host hits, SWA host tokens.
Usage: python3 match_stats.py [--skip 10] LOG...
"""

import argparse
import ast
import gzip
import re
from datetime import datetime, timedelta

p = argparse.ArgumentParser()
p.add_argument("--skip", type=float, default=10)
p.add_argument("logs", nargs="+")
a = p.parse_args()
RM = re.compile(
    r"\[(\S+ \S+) TP0[^\]]*\].*\[kf2-match\] all=(\{.*?\}) first=(\{.*?\}) mid=(\{.*?\})(.*)$"
)
RD = re.compile(r"\[(\S+ \S+) TP0[^\]]*\] Decode batch")
for f in a.logs:
    op = gzip.open if f.endswith(".gz") else open
    M, d0 = [], None
    for line in op(f, "rt", errors="replace"):
        if d0 is None:
            m = RD.search(line)
            if m:
                d0 = m.group(1)
        m = RM.search(line)
        if m:
            M.append(
                (
                    m.group(1),
                    ast.literal_eval(m.group(2)),
                    ast.literal_eval(m.group(3)),
                    m.group(5).strip(),
                )
            )
    name = f.split("/")[-2] if "/" in f else f
    if not M or d0 is None:
        print(f"== {name}: no [kf2-match] lines ({len(M)}) or no decode")
        continue
    t0 = (datetime.fromisoformat(d0) + timedelta(minutes=a.skip)).isoformat(sep=" ")
    i0 = next((i for i, x in enumerate(M) if x[0] >= t0), 0)
    s, e = M[i0], M[-1]
    print(f"== {name}: {s[0][11:19]} -> {e[0][11:19]}  pools at end: {e[3]}")
    for k, tag in ((1, "all"), (2, "first")):
        dl = {key: e[k][key] - s[k].get(key, 0) for key in e[k]}
        n = max(1, dl["n"])
        trunc = dl["trunc_split"] + dl["trunc_node_end"]
        print(
            f"   {tag:5s} n={dl['n']} req_tok={dl['req_tok'] / 1e6:.1f}M matched={dl['matched_tok'] / 1e6:.1f}M "
            f"({dl['matched_tok'] / max(1, dl['req_tok']):.3f}) full_hit={dl['full_tok'] / 1e6:.1f}M | no_full {dl['no_full'] / n:.3f} "
            f"full_bound {dl['full_bound'] / n:.3f} truncated {trunc / n:.3f} (split {dl['trunc_split']}, node_end "
            f"{dl['trunc_node_end']}) lost={dl['trunc_lost_tok'] / 1e6:.2f}M | host_hit {dl['host_hit'] / n:.3f} "
            f"host_tok={dl['host_tok'] / 1e6:.1f}M swa_host_tok={dl['swa_host_tok'] / 1e6:.2f}M"
        )
    print(f"   mid at end: {e[2]}")
