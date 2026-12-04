"""decode_steps.py <run_dir> [<run_dir> ...]: D "Decode batch" lines inside the AgentX profiling window (start from the
client log, +duration), per run: lines, mean #running-req per rank, mean gen throughput per rank, and the implied step time
(running * accept_len / gen_tput, ms) overall and binned by #running-req."""
import re, sys, statistics as st
from datetime import datetime, timedelta
LINE = re.compile(r"^\[(\S+ \S+) DP(\d+).*Decode batch, #running-req: (\d+).*accept len: ([\d.]+).*gen throughput \(token/s\): ([\d.]+)")
BINS = [(1, 16), (17, 32), (33, 64), (65, 96), (97, 128), (129, 256), (257, 4096)]
for run in sys.argv[1:]:
    client = open(f"{run}-c320/bench/client.log", errors="replace").read()
    m = re.search(r"(\d\d:\d\d:\d\d\.\d+) NOTICE\s+Phase profiling \(profiling\) started.*?target: ([\d.]+)s", client)
    day = None; rows = []
    for line in open(f"{run}/d0/server.log", errors="replace"):
        g = LINE.match(line)
        if not g: continue
        t = datetime.strptime(g.group(1), "%Y-%m-%d %H:%M:%S")
        if day is None:
            day = t.date(); start = datetime.combine(day, datetime.strptime(m.group(1)[:8], "%H:%M:%S").time()); end = start + timedelta(seconds=float(m.group(2)))
        if not (start <= t <= end): continue
        run_, acc, tput = int(g.group(3)), float(g.group(4)), float(g.group(5))
        if tput > 0 and run_ > 0: rows.append((run_, acc, tput, 1000.0 * run_ * acc / tput))
    print(f"{run.rsplit('/', 1)[-1]}: window {start:%H:%M:%S}+{m.group(2)}s lines={len(rows)} running mean={st.mean(r[0] for r in rows):.1f} "
          f"gen_tput/rank mean={st.mean(r[2] for r in rows):.0f} accept mean={st.mean(r[1] for r in rows):.3f} step_ms median={st.median(r[3] for r in rows):.2f}")
    for lo, hi in BINS:
        b = [r[3] for r in rows if lo <= r[0] <= hi]
        if b: print(f"   running {lo:>3}-{hi:<4} n={len(b):>4} step_ms median={st.median(b):6.2f} mean={st.mean(b):6.2f}")
