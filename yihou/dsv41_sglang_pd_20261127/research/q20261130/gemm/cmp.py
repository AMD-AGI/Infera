"""Compare tool2 prefill report .md files: TTFT and hotspot rows. Usage: cmp.py DIR1 DIR2 ..."""
import glob, re, sys
def parse(d):
    md = glob.glob(f"{d}/*prefill*.md")[0]; t = open(md).read()
    ttft = float(re.search(r"\| TTFT\s+\|\s+([\d.]+) ms", t).group(1))
    hot = t.split("## Hotspots")[1].split("\n## ")[0]
    rows = {}
    for line in hot.splitlines():
        m = re.match(r"\|\s*`([^`]+)`\s*\|\s*(-?[\d.]+)\s*\|", line)
        if m:
            rows[m.group(1).split(" ::")[0]] = float(m.group(2))
    return ttft, rows
ds = sys.argv[1:]; P = [parse(d) for d in ds]
print("op\t" + "\t".join(d.rstrip("/").split("/")[-1] for d in ds))
print("TTFT\t" + "\t".join(f"{p[0]:.2f}" for p in P))
for k in P[0][1]:
    print(k + "\t" + "\t".join(f"{p[1].get(k, float('nan')):.2f}" for p in P))
