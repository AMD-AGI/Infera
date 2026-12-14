#!/usr/bin/env python3
"""Per-step GPU timeline of prefill steps in torch-profiler traces (Chrome JSON, .json or .json.gz), for #72394's split
AG/RS (experiment E6, 12-14): which streams run what, and how much of the collectives' time is covered by compute.
  trace_split.py [--min-tokens N] [--top K] TRACE [TRACE ...]
Steps are the GPU-side "execute_context_C(T)_generation_G(..)" annotations with T >= --min-tokens (default 32768, the
full prefill steps). Within those steps, per trace:
  - step duration (annotation span), number of kernels;
  - per stream: kernel count, busy time (union of its kernels), RCCL kernel time; the main stream is the one with the
    most kernel time;
  - main-stream idle time within the steps (step time minus main-stream busy time);
  - RCCL kernels (name contains nccl / rccl): count, mean, p50 per stream, and the share of their time during which a
    main-stream kernel runs (for RCCL on the main stream itself this is 100% by definition and is not printed);
  - the top K kernel names by total time (name cut at the first "(" or "<"), count and mean.
"""
import argparse
import gzip
import json
import re
import statistics
from collections import defaultdict

STEP_RE = re.compile(r"^execute_context_\d+\((\d+)\)_generation_\d+\(")
RCCL_RE = re.compile(r"nccl|rccl", re.I)


def load(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return json.load(f)["traceEvents"]


def merge(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            if b > out[-1][1]:
                out[-1][1] = b
        else:
            out.append([a, b])
    return out


def covered(iv, merged):
    """Total length of intervals iv that lies inside the merged (sorted, disjoint) intervals."""
    tot, j = 0.0, 0
    for a, b in sorted(iv):
        while j < len(merged) and merged[j][1] <= a:
            j += 1
        k = j
        while k < len(merged) and merged[k][0] < b:
            tot += min(b, merged[k][1]) - max(a, merged[k][0])
            k += 1
    return tot


def short(name):
    return re.split(r"[(<]", name, 1)[0].replace("void ", "").strip()[:70] or name[:70]


def analyze(path, min_tokens, top):
    ev = load(path)
    steps = []
    for e in ev:
        if e.get("cat") == "gpu_user_annotation":
            m = STEP_RE.match(e.get("name", ""))
            if m and int(m.group(1)) >= min_tokens:
                steps.append((e["ts"], e["ts"] + e["dur"], int(m.group(1))))
    steps.sort()
    kern = [e for e in ev if e.get("cat") == "kernel" and "dur" in e]
    print(f"== {path.rsplit('/', 1)[-1]}")
    if not kern:
        print("  no GPU kernel events")
        return
    if not steps:
        print(f"  no GPU step annotation with >= {min_tokens} tokens; "
              f"{len(kern)} kernels on streams {sorted({e['args'].get('stream') for e in kern})}")
        return
    sm = merge([[a, b] for a, b, _ in steps])
    inside = []
    for e in kern:
        a, b = e["ts"], e["ts"] + e["dur"]
        if covered([(a, b)], sm) > 0.5 * e["dur"]:
            inside.append(e)
    step_time = sum(b - a for a, b in sm)
    durs = [b - a for a, b, _ in steps]
    print(f"  {len(steps)} steps of {sorted({t for _, _, t in steps})} tokens: mean {statistics.mean(durs) / 1e3:.1f} ms "
          f"(min {min(durs) / 1e3:.1f}, max {max(durs) / 1e3:.1f}); {len(inside)} kernels")
    by_stream = defaultdict(list)
    for e in inside:
        by_stream[e["args"].get("stream", e.get("tid"))].append(e)
    ktime = {s: sum(e["dur"] for e in es) for s, es in by_stream.items()}
    main = max(ktime, key=ktime.get)
    main_iv = merge([[e["ts"], e["ts"] + e["dur"]] for e in by_stream[main]])
    main_busy = sum(b - a for a, b in main_iv)
    print(f"  main stream {main}: busy {main_busy / 1e3:.1f} ms of {step_time / 1e3:.1f} ms step time, "
          f"idle {(step_time - main_busy) / 1e3:.1f} ms ({(step_time - main_busy) / step_time * 100:.1f}%)")
    for s in sorted(by_stream, key=lambda s: -ktime[s]):
        es = by_stream[s]
        busy = sum(b - a for a, b in merge([[e["ts"], e["ts"] + e["dur"]] for e in es]))
        rc = [e for e in es if RCCL_RE.search(e["name"])]
        line = f"  stream {s}{' (main)' if s == main else ''}: {len(es)} kernels, busy {busy / 1e3:.1f} ms"
        if rc:
            rd = [e["dur"] for e in rc]
            line += (f"; RCCL {len(rc)} kernels, {sum(rd) / 1e3:.1f} ms, mean {statistics.mean(rd):.0f} us, "
                     f"p50 {statistics.median(rd):.0f} us")
            if s != main:
                cov = covered([(e["ts"], e["ts"] + e["dur"]) for e in rc], main_iv)
                line += f", {cov / sum(rd) * 100:.1f}% of it under a main-stream kernel"
        print(line)
    names = defaultdict(list)
    for e in inside:
        names[short(e["name"])].append(e["dur"])
    print(f"  top {top} kernels by time (per step: total / count; mean per call):")
    n = len(steps)
    for name, ds in sorted(names.items(), key=lambda kv: -sum(kv[1]))[:top]:
        print(f"    {sum(ds) / n / 1e3:8.2f} ms / {len(ds) / n:6.1f}  mean {statistics.mean(ds):8.1f} us  {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-tokens", type=int, default=32768)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("traces", nargs="+")
    a = ap.parse_args()
    for t in a.traces:
        analyze(t, a.min_tokens, a.top)


if __name__ == "__main__":
    main()
