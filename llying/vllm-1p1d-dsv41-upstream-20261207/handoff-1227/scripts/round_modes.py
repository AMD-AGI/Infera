"""round_modes.py RUNDIR... (12-26): one line per P/D round: prefill full-step median (8-11 requests) and decode clean FULL-step
median at 1,024-1,151 tokens, both over the whole AgentX part, to tell rounds whose leg started in a slow state."""
import glob, os, re, sys
from collections import defaultdict
from statistics import median
def rows(d, leg):
    files = defaultdict(list)
    for f in glob.glob(f"{d}/steplog-{leg}/steps-r*.csv"): files[os.path.basename(f).split("-")[1]].append(f)
    for fs in files.values():
        ix = None
        for l in open(max(fs, key=os.path.getsize), errors="replace"):
            if l.startswith("#S"): ix = {c: i for i, c in enumerate(l[1:].strip().split(","))}
            elif l.startswith("S,") and ix:
                v = l.rstrip("\n").split(",")
                if len(v) == len(ix): yield ix, v
log = open("/shared_nfs/liyingli/vllm-pd-dpsk/w-up/logs/summary.log", errors="replace").read()
for d in sys.argv[1:]:
    n = os.path.basename(d.rstrip("/")); p, q, prev = [], [], None
    for ix, v in rows(d, "p"):
        t = int(float(v[ix["toks"]]))
        if t == prev == 32768 and 8 <= float(v[ix["reqs"]]) < 12 and float(v[ix["dt_ms"]]) < 3000: p.append(float(v[ix["dt_ms"]]))
        prev = t
    prev = None
    for ix, v in rows(d, "d"):
        s = ("FULL" in v[ix["mode"]], v[ix["n_new"]], v[ix["reqs"]])
        if s[0] and s == prev and s[1] == "0" and 1024 <= float(v[ix["desc_toks"]] or 0) < 1152 and float(v[ix["dt_ms"]]) < 1000: q.append(float(v[ix["dt_ms"]]))
        prev = s
    node = re.findall(re.escape(n) + r": start on crsuse2-m2m-(v3-\d+)", log); r = re.findall(re.escape(n) + r": AgentX c1152 rc=0.*?total tok/s/GPU ([\d,]+)", log)
    f = lambda x: f"{median(x):5.1f} ({len(x)})" if len(x) > 30 else "-"
    print(f"{n[:52]:52} {node[-1] if node else '?':7} P {f(p):>14}  D {f(q):>14}  {r[-1] if r else '-'}", flush=True)
