"""Shared trace loader: steps (CPU annotation ranges), kernels mapped to launching runtime + enclosing cpu ops."""
import gzip, json, re, bisect, collections

def load(path, step_re):
    d = json.load(gzip.open(path))
    ev = d["traceEvents"]
    rt = {}
    for e in ev:
        if e.get("cat") == "cuda_runtime" and "correlation" in e.get("args", {}):
            rt[e["args"]["correlation"]] = e
    ops = collections.defaultdict(list)
    for e in ev:
        if e.get("ph") == "X" and e.get("cat") in ("cpu_op", "user_annotation"):
            ops[e["tid"]].append(e)
    for t in ops:
        ops[t].sort(key=lambda e: e["ts"])
    starts = {t: [e["ts"] for e in L] for t, L in ops.items()}
    kern = sorted([e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")],
                  key=lambda e: e["ts"])
    ua = sorted([e for e in ev if e.get("ph") == "X" and e.get("cat") == "user_annotation" and re.match(step_re, e["name"])],
                key=lambda e: e["ts"])
    return d, ev, rt, ops, starts, kern, ua

def enclosing(ops, starts, tid, ts, maxback=4000):
    """Names of cpu ops on tid that enclose ts (outer->inner)."""
    L = ops.get(tid, []); S = starts.get(tid, [])
    i = bisect.bisect_right(S, ts)
    out = []
    for j in range(i - 1, max(-1, i - 1 - maxback), -1):
        e = L[j]
        if e["ts"] <= ts <= e["ts"] + e["dur"]:
            out.append(e["name"])
    return out[::-1]

def assign_steps(kern, rt, ua):
    """Map each kernel to the CPU step annotation whose range contains its launching runtime call."""
    ust = [u["ts"] for u in ua]
    res = collections.defaultdict(list)
    for k in kern:
        r = rt.get(k.get("args", {}).get("correlation"))
        if r is None:
            continue
        i = bisect.bisect_right(ust, r["ts"]) - 1
        if i >= 0 and r["ts"] <= ua[i]["ts"] + ua[i]["dur"]:
            res[i].append(k)
    return res

def busy_union(ks):
    iv = sorted((k["ts"], k["ts"] + k["dur"]) for k in ks); busy = 0; cur = None
    for a, b in iv:
        if cur is None or a > cur[1]:
            if cur: busy += cur[1] - cur[0]
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    if cur: busy += cur[1] - cur[0]
    return busy
