import sys, re, datetime
f, t0, t1 = sys.argv[1], sys.argv[2], sys.argv[3]
fmt = "%Y-%m-%d %H:%M:%S"; a = datetime.datetime.strptime(t0, fmt); b = datetime.datetime.strptime(t1, fmt)
prev = None; gaps = []; n = 0
for line in open(f, errors="replace"):
    if "DP0 TP0" not in line or "Prefill batch" not in line: continue
    m = re.match(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", line)
    if not m: continue
    t = datetime.datetime.strptime(m.group(1), fmt)
    if t < a or t > b: prev = t; continue
    n += 1
    if prev and (t - prev).total_seconds() > 20: gaps.append(((t - prev).total_seconds(), prev.strftime("%H:%M:%S")))
    prev = t
print(f"{f.split('/runs/')[1].split('/')[0]}: DP0 prefill batches in window={n}; gaps>20s: {len(gaps)}; total gap s={sum(g for g,_ in gaps):.0f}; top={sorted(gaps,reverse=True)[:5]}")
