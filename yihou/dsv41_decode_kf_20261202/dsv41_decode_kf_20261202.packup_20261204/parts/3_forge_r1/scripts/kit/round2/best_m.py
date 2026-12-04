"""Per op: the best re-measured commit by bin M (cumulative vs production) from a REMEASURE.log; also prints the S-best.
usage: best_m.py REMEASURE.log"""
import re
import sys
best = {}
for line in open(sys.argv[1]):
    m = re.match(r"\S+ (\S+) (\S+) .*?\| compare: correctness (\w+).*? S: ([\d.]+)x.*? M: ([\d.]+)x", line)
    if not m or m.group(3) != "True":
        continue
    op, sha, s, mm = m.group(1), m.group(2), float(m.group(4)), float(m.group(5))
    b = best.setdefault(op, {"M": (0, ""), "S": (0, "")})
    if mm > b["M"][0]:
        b["M"] = (mm, sha)
    if s > b["S"][0]:
        b["S"] = (s, sha)
for op, b in sorted(best.items()):
    print(f"{op} M-best {b['M'][1]} {b['M'][0]:.4f} | S-best {b['S'][1]} {b['S'][0]:.4f}")
