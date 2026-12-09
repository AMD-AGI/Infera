#!/usr/bin/env python3
"""Check that a torch-profiler GPU trace is complete before trusting it, then split GPU time into compute / NCCL / HiCache.

Completeness: every kernel / memcpy / memset launch on the host must have a matching GPU event (by correlation id),
no overlaps or zero durations on one stream. Per-layer kernel counts (printed) should be layers x steps.

    trace_validate.py TRACE.json.gz [STEPS]
"""
import collections, gzip, json, sys

path = sys.argv[1]; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 0
ev = json.load(gzip.open(path, "rt"))["traceEvents"]
gpu = [e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
rt = [e for e in ev if e.get("cat") == "cuda_runtime"]
launch = [e for e in rt if "aunch" in e["name"] or "Memcpy" in e["name"] or "Memset" in e["name"]]
corr = {e["args"].get("correlation") for e in gpu}
miss = collections.Counter(e["name"] for e in launch if e["args"].get("correlation") not in corr)
print(f"{path.split('/')[-1]}: launches {len(launch)}, GPU events {len(gpu)}, launches without GPU event {sum(miss.values())} {dict(miss)}")
by_stream = collections.defaultdict(list)
for e in gpu: by_stream[e.get("tid")].append(e)
ov = 0
for l in by_stream.values():
    l.sort(key=lambda e: e["ts"]); end = 0
    for e in l:
        ov += e["ts"] < end - 1; end = max(end, e["ts"] + e["dur"])
print(f"  same-stream overlaps {ov}, zero-duration {sum(e['dur'] <= 0 for e in gpu)}")


def union(evs):
    tot, s, t = 0, None, None
    for a, b in sorted((e["ts"], e["ts"] + e["dur"]) for e in evs):
        if s is None or a > t:
            tot += (t - s) if s is not None else 0; s, t = a, b
        else: t = max(t, b)
    return tot + ((t - s) if s is not None else 0)


nccl = lambda e: "nccl" in e["name"]
hic = lambda e: any(k in e["name"] for k in ("hicache", "BatchCopyBuffer", "transfer_kernel_impl"))
span = max(e["ts"] + e["dur"] for e in gpu) - min(e["ts"] for e in gpu)
n = steps or 1
print(f"  span {span / 1e3:.0f} ms ({span / n / 1e3:.1f}/step) | any kernel {union(gpu) / span:.1%} | non-NCCL {union([e for e in gpu if not nccl(e)]) / n / 1e3:.1f} ms/step"
      f" | compute (no NCCL, no HiCache) {union([e for e in gpu if not nccl(e) and not hic(e)]) / n / 1e3:.1f} ms/step | NCCL {sum(e['dur'] for e in gpu if nccl(e)) / n / 1e3:.1f} ms/step")
if steps:
    c = collections.Counter(e["name"][:80] for e in gpu if e.get("cat") == "kernel")
    print("  kernel counts that are multiples of the step count (per-layer kernels):")
    for name, k in c.most_common(30):
        if k % steps == 0: print(f"    {k:6d} = {k // steps:3d} x {steps}  {name}")
