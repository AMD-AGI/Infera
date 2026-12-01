# Per-request / per-conversation timing from aiperf profile_export.jsonl (profiling phase only). Read-only.
# usage: python3 lanes.py <profile_export.jsonl> <concurrency>
import sys, re, collections, statistics as st
R = {k: re.compile(r'"%s":\s*("?)([^",}]*)\1' % k) for k in
     ("session_num", "conversation_id", "turn_index", "credit_issued_ns", "request_start_ns", "request_end_ns", "benchmark_phase", "agent_depth", "was_cancelled")}
RISL = re.compile(r'"input_sequence_length":\s*\{"value":\s*([0-9.]+)')
RTTFT = re.compile(r'"time_to_first_token":\s*\{"value":\s*([0-9.]+)')
RLAT = re.compile(r'"request_latency":\s*\{"value":\s*([0-9.]+)')
conc = int(sys.argv[2])
recs = []
for line in open(sys.argv[1]):
    m = R["benchmark_phase"].search(line)
    if not m or m.group(2) != "profiling": continue
    g = {k: (R[k].search(line).group(2) if R[k].search(line) else None) for k in R}
    isl = RISL.search(line); tt = RTTFT.search(line); la = RLAT.search(line)
    recs.append((str(g["conversation_id"]), int(g["turn_index"] or 0), int(g["credit_issued_ns"]), int(g["request_start_ns"]),
                 int(g["request_end_ns"] or 0), int(g["agent_depth"] or 0), float(isl.group(1)) if isl else 0.0,
                 float(tt.group(1)) / 1e3 if tt else None, float(la.group(1)) / 1e3 if la else None, g["was_cancelled"]))
n = len(recs)
t0 = min(r[3] for r in recs); t1 = max(r[4] for r in recs if r[4])
win = (t1 - t0) / 1e9
busy = sum((r[4] - r[3]) / 1e9 for r in recs if r[4])
print(f"records={n} span={win:.1f}s busy_lane_s={busy:.0f} mean_inflight={busy/win:.1f} conc={conc} idle_lanes={conc-busy/win:.1f}")
print(f"turn0 frac={sum(1 for r in recs if r[1]==0)/n:.3f} turn0 ISL mean={st.mean([r[6] for r in recs if r[1]==0] or [0]):.0f} all ISL mean={st.mean(r[6] for r in recs):.0f}")
dep = collections.Counter(r[5] for r in recs); print("agent_depth counts", sorted(dep.items())[:8])
# inter-turn client gap: for turn k>0, latest end of (cid, k-1) that is <= this credit time
import bisect
ends = collections.defaultdict(list)
for r in recs:
    if r[4]: ends[(r[0], r[1])].append(r[4])
for k in ends: ends[k].sort()
gaps = []
for r in recs:
    if r[1] == 0: continue
    L = ends.get((r[0], r[1] - 1))
    if not L: continue
    i = bisect.bisect_right(L, r[2]) - 1
    if i >= 0: gaps.append((r[2] - L[i]) / 1e9)
gaps.sort()
q = lambda p: gaps[int(p * (len(gaps) - 1))] if gaps else float('nan')
print(f"turn>0 records={sum(1 for r in recs if r[1]>0)} matched gaps n={len(gaps)} mean={st.mean(gaps):.2f}s p10={q(.1):.3f} p50={q(.5):.3f} p90={q(.9):.2f} p99={q(.99):.1f} sum={sum(gaps):.0f} lane-s (={sum(gaps)/win:.1f} lanes)")

lat = sorted(r[8] for r in recs if r[8] is not None); ttft = sorted(r[7] for r in recs if r[7] is not None)
print(f"latency mean={st.mean(lat):.2f} p50={lat[len(lat)//2]:.2f}; TTFT mean={st.mean(ttft):.2f} p50={ttft[len(ttft)//2]:.2f}")
# TTFT tail contribution
big = [x for x in ttft if x > 60]; print(f"TTFT>60s: n={len(big)} ({len(big)/len(ttft):.4f}) sum={sum(big):.0f}s of total {sum(ttft):.0f}s")
big10 = [x for x in ttft if x > 10]; print(f"TTFT>10s: n={len(big10)} ({len(big10)/len(ttft):.4f}) sum={sum(big10):.0f}s")
# in-flight time series at 60 s resolution
ev = []
for r in recs:
    if r[4]: ev.append((r[3], 1)); ev.append((r[4], -1))
ev.sort(); cur = 0; area = collections.defaultdict(float); last = t0
for t, d in ev:
    b0 = int((last - t0) / 6e11)
    area[b0] += cur * (t - last) / 6e11
    cur += d; last = t
print("inflight per 10-min bin:", [round(area[i], 0) for i in sorted(area)])

# tail: requests with TTFT > 60 s
tail = [r for r in recs if r[7] is not None and r[7] > 60]
if tail:
    isl_t = sorted(r[6] for r in tail); isl_a = sorted(r[6] for r in recs)
    print(f"TTFT>60s ISL p10/p50/p90 = {isl_t[len(isl_t)//10]:.0f}/{isl_t[len(isl_t)//2]:.0f}/{isl_t[9*len(isl_t)//10]:.0f}; all ISL p50/p90 = {isl_a[len(isl_a)//2]:.0f}/{isl_a[9*len(isl_a)//10]:.0f}")
    print(f"TTFT>60s turn0 frac={sum(1 for r in tail if r[1]==0)/len(tail):.3f} depth1 frac={sum(1 for r in tail if r[5]==1)/len(tail):.3f}")
    tb = collections.Counter(int((r[3]-t0)/6e11) for r in tail); print("TTFT>60s by start 10-min bin", sorted(tb.items()))
# TTFT by ISL bucket
bk = collections.defaultdict(list)
for r in recs:
    if r[7] is None: continue
    b = 0 if r[6] < 50e3 else 1 if r[6] < 100e3 else 2 if r[6] < 200e3 else 3 if r[6] < 400e3 else 4
    bk[b].append(r[7])
for b in sorted(bk):
    L = sorted(bk[b]); print(f"ISL bucket {['<50k','50-100k','100-200k','200-400k','>=400k'][b]}: n={len(L)} TTFT mean={st.mean(L):.2f} p50={L[len(L)//2]:.2f} p99={L[int(.99*(len(L)-1))]:.1f} sum={sum(L):.0f}")
