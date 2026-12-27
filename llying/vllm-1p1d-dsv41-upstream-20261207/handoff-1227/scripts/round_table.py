"""round_table.py RUNDIR... (12-26): one markdown row per scored AgentX round, from logs/summary.log and the client's benchmark.log,
and the mean / spread of total tok/s/GPU against the u16 mean (847,824, six rounds 839,043-856,251)."""
import os, re, statistics as st, sys
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); S = open(W + "/logs/summary.log", errors="replace").read().splitlines()
U16 = 847824; tot = []
def one(pat, text, d="?"):
    m = re.search(pat, text); return m.group(1) if m else d
print("| round | total tok/s/GPU | output tok/s/GPU | interactivity p50 / p90 | TTFT p50 / p90 | prefix hit | steady window tok/s/GPU | GSM8K / needles | measured requests, errors |\n|---|---|---|---|---|---|---|---|---|")
for run in sys.argv[1:]:
    name = os.path.basename(run.rstrip("/")); L = [l for l in S if f" {name}: " in l]; g = lambda s: next((l for l in L if s in l), "")
    a, w, acc = g("AgentX c1152 rc="), g("steady window"), g("accuracy:")
    if "rc=0" not in a: print(f"| {name} | no result (rc) |"); continue
    t = int(one(r"total tok/s/GPU ([\d,]+)", a).replace(",", "")); tot.append(t)
    b = open(f"{run}/agentx-c1152/result/conc_1152/benchmark.log", errors="replace").read()
    p = re.search(r"Phase profiling \(profiling\) complete \| completed=([\d,]+), cancelled=(\d+), errors=(\d+)", b)
    needles = re.findall(r"needle@\w+: n=(\d+) correct=(\d+)", acc)
    print(f"| {name} | **{t:,}** | {one(r'output tok/s/GPU ([0-9,]+)', a)} | {one(r'interactivity p50/p90 ([0-9./]+)', a).replace('/', ' / ')} | {one(r'TTFT p50/p90 ([0-9./]+) s', a).replace('/', ' / ')} s"
          f" | {one(r'hit rate ([0-9.]+)', a)} | {one(r'total tok/s/GPU ([0-9,]+)', w)} | {one(r'gsm8k: n=200 correct=[0-9]+ accuracy=([0-9.]+)', acc)} / {sum(int(c) for _, c in needles)} of {sum(int(n) for n, _ in needles)}"
          f" | {p.group(1)}, {p.group(3)} ({p.group(2)} in flight at the end) |" if p else f"| {name} | {t:,} | no phase line |")
if tot:
    m = st.mean(tot); print(f"\nmean {m:,.0f} of {len(tot)} ({m / U16 - 1:+.1%} vs u16 {U16:,}); range {min(tot):,}-{max(tot):,} ({max(tot) / min(tot) - 1:.1%}); u16 rounds 839,043-856,251")
