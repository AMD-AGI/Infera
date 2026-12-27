#!/usr/bin/env python3
"""qsnap_analyze.py SERVER_LOG... (12-15 01:08; backlog and pipe fallback 01:29; expert-kernel test 02:39): read the HIP runtime queue snapshots of diagnostic copy v4
(overlay/diag-72394-v4, LYL_DIAG_QSNAP_EVERY) from vLLM server logs.

A snapshot is the runtime log (level 5, AQL packets + queue events + shader names) of one split layer's submission on
one DP rank, between "SPLIT-DIAG queue snapshot begin/end" lines. Runtime lines carry the process id ("[pid:N tid:..]"),
which matches the "(Worker_DPr pid=N)" prefix of that rank's Python lines. For each snapshot this prints the time,
split call, rank, and per HW queue (id, pipe = virtual_pipe_id if logged, else id % 4): RCCL kernels (shader name contains
"nccl"), other kernels, barrier packets, packets submitted but not yet read by the GPU (wptr - rptr) at the first
and last packet of the window; then SAME QUEUE if one queue ran both RCCL and expert kernels (EXPERT below), PIPE-MATE
if RCCL and expert kernels ran on different queues with the same pipe, and the queue events (selected / acquired /
released / created) in the window."""
import collections
import re
import sys

PY = re.compile(r"^\((?:Worker|EngineCore)_DP(\d+) pid=(\d+)\) \w+ (\d\d-\d\d \d\d:\d\d:\d\d) .*SPLIT-DIAG queue snapshot "
                r"(begin|end): split call (\d+), DP rank (\d+)(.*)$")
RT = re.compile(r"^:\d:.*?\[pid:(\d+) tid:[^\]]*\] (.*)$")
DISPATCH = re.compile(r"SWq=0x[0-9a-f]+, HWq=(0x[0-9a-f]+), id=(\d+), priority=(-?\d+),(?: virtual_pipe_id=(\d+),)? (\S+)")
SHADER = re.compile(r"^ShaderName : (.*)$")
PTRS = re.compile(r"rptr=(\d+), wptr=(\d+)")
# Expert-side kernels (MoE GEMMs, sorting, activation). The comm stream also runs non-RCCL kernels in the recipe's
# setting (FP8 combine _quant_kernel / _dequant_sum_kernel, FP4 dispatch quantization), so "RCCL and other kernels on
# one queue" alone does not mean the expert kernels are there.
EXPERT = re.compile(r"gemm|moe_sort|MoeSorting|flydsl|silu_and_mul", re.I)


def analyze(path):
    print("=== %s" % path)
    open_snaps = {}  # pid -> snapshot dict
    with open(path, errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            m = PY.match(line)
            if m:
                dp, pid, ts, what, n, rank, rest = m.groups()
                if what == "begin":
                    open_snaps[pid] = dict(ts=ts, n=int(n), rank=int(rank), streams=rest.strip("; "),
                                           queues=collections.defaultdict(lambda: [0, 0, 0, None, None]),
                                           events=collections.Counter(), pending=None, names=collections.Counter(),
                                           backlog={}, expert=collections.Counter())
                elif pid in open_snaps:
                    report(open_snaps.pop(pid), rest.strip())
                continue
            m = RT.match(line)
            if not m or m.group(1) not in open_snaps:
                continue
            s, body = open_snaps[m.group(1)], m.group(2)
            sm = SHADER.match(body)
            if sm:
                s["pending"] = sm.group(1)
                continue
            dm = DISPATCH.search(body)
            if dm:
                hwq, qid, prio, pipe, kind = dm.groups()
                q = s["queues"][int(qid)]
                q[3], q[4] = pipe, prio
                pm = PTRS.search(body)
                if pm:
                    s["backlog"].setdefault(int(qid), []).append(int(pm.group(2)) - int(pm.group(1)))
                if kind == "Dispatch":
                    name = s["pending"] or "?"
                    s["pending"] = None
                    if "nccl" in name.lower():
                        q[0] += 1
                    else:
                        q[1] += 1
                        s["names"][(int(qid), name.split("(")[0][-60:])] += 1
                        if EXPERT.search(name):
                            s["expert"][int(qid)] += 1
                else:
                    q[2] += 1
                continue
            for key in ("Selected queue", "Reusing preferred queue", "acquireQueue refCount", "releaseQueue refCount",
                        "Created SWq"):
                if body.startswith(key):
                    s["events"][key] += 1
    for s in open_snaps.values():
        report(s, "(no end line)")


def report(s, end):
    qs = s["queues"]
    comm_q = {q for q, v in qs.items() if v[0]}
    other_q = {q for q in qs if s["expert"][q]}
    flags = []
    if comm_q & other_q:
        flags.append("SAME QUEUE %s" % sorted(comm_q & other_q))
    if any(a != b and a % 4 == b % 4 for a in comm_q for b in other_q):
        flags.append("PIPE-MATE")
    print("%s split call %d rank %d: %s %s" % (s["ts"], s["n"], s["rank"], " ".join(flags) or "separate", end))
    for q in sorted(qs):
        v = qs[q]
        bl = s["backlog"].get(q)
        print("    queue id %d (pipe %s, priority %s): RCCL %d, other kernels %d (expert %d), barrier packets %d%s"
              % (q, v[3] if v[3] is not None else "%d by id %% 4" % (q % 4), v[4], v[0], v[1], s["expert"][q], v[2],
                 ", packets not yet read by the GPU %d..%d" % (bl[0], bl[-1]) if bl else ""))
    if s["events"]:
        print("    queue events: " + ", ".join("%s %d" % kv for kv in sorted(s["events"].items())))
    print("    streams: " + s["streams"])


if __name__ == "__main__":
    for p in sys.argv[1:]:
        analyze(p)
