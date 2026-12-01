#!/usr/bin/env python3
"""Session -> DP-rank affinity from a P server.log with --log-requests (any level/format) joined to aiperf profile_export.jsonl.

P side: every log line that carries a request id (rid=... / "rid": ...) and a DP rank field (data_parallel_rank / routed_dp_rank /
dp_rank) gives rid -> rank (first seen wins). Client side: x_correlation_id (= rid via router --request-id-headers x-correlation-id),
conversation_id, turn_index, benchmark_phase, TTFT.
Reports: how many requests were joined, rank distribution, for consecutive turns of the same conversation the fraction that landed on
the same DP rank (chance level for 4 uniform ranks = 0.25), and TTFT split by same-rank vs rank-switch turns.
Usage: affinity.py <p0_server.log> <profile_export.jsonl> [--phase profiling]
"""
import json, re, sys, collections, statistics as st

log, prof = sys.argv[1], sys.argv[2]
phase = sys.argv[sys.argv.index("--phase") + 1] if "--phase" in sys.argv else "profiling"
RID = re.compile(r"""["']?rid["']?\s*[:=]\s*["']?([0-9A-Za-z_\-:.]{8,})""")
RANK = re.compile(r"""["']?(?:data_parallel_rank|routed_dp_rank|dp_rank)["']?\s*[:=]\s*["']?(-?\d+)""")
rank_of, lines_rid, lines_both = {}, 0, 0
for line in open(log, errors="replace"):
    m = RID.search(line)
    if not m: continue
    lines_rid += 1
    r = RANK.search(line)
    if not r: continue
    lines_both += 1
    rank_of.setdefault(m.group(1), int(r.group(1)))
print(f"P log: lines with rid={lines_rid}, with rid+rank={lines_both}, distinct rids with rank={len(rank_of)}")
if not rank_of:
    print("no rank field found next to rid; print a sample line with rid to see the format:")
    for line in open(log, errors="replace"):
        if RID.search(line): print("   ", line[:400].rstrip()); break
    sys.exit(0)
rows = []
for line in open(prof):
    d = json.loads(line); md, m = d["metadata"], d["metrics"]
    if md.get("benchmark_phase") != phase: continue
    cid = md.get("x_correlation_id")
    if cid not in rank_of: continue
    tt = (m.get("time_to_first_token") or {}).get("value")
    rows.append((md.get("conversation_id"), md.get("turn_index", 0), rank_of[cid], tt / 1e3 if tt else None))
print(f"joined {phase} requests: {len(rows)}; rank distribution: {dict(collections.Counter(r[2] for r in rows))}")
by_conv = collections.defaultdict(list)
for c, t, r, tt in rows: by_conv[c].append((t, r, tt))
same = switch = 0; tt_same, tt_switch = [], []
for c, v in by_conv.items():
    v.sort()
    for (t0, r0, _), (t1, r1, tt1) in zip(v, v[1:]):
        if r1 == r0:
            same += 1
            if tt1 is not None: tt_same.append(tt1)
        else:
            switch += 1
            if tt1 is not None: tt_switch.append(tt1)
n = same + switch
if n:
    print(f"consecutive-turn pairs: {n}; same rank {same} ({same/n:.1%}), switched {switch} ({switch/n:.1%}); chance for 4 ranks = 25%")
    for name, x in (("same-rank", tt_same), ("rank-switch", tt_switch)):
        if x: xs = sorted(x); print(f"  TTFT {name}: n={len(x)} mean={st.mean(x):.2f}s p50={xs[len(xs)//2]:.2f} p90={xs[int(.9*len(xs))]:.2f}")
