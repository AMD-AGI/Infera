#!/usr/bin/env python3
"""Stream the GPU events (kernel / gpu_memcpy / gpu_memset) out of a large torch-profiler trace without loading it.

A CPU+GPU trace of a busy decode rank is ~1 GB gzipped (10+ GB of JSON, ~1M CPU ops); json.load on it exhausts the
login node. Events are written one object per block of lines; only blocks naming a GPU category are parsed.
Output: one compact JSON object per line {"cat", "name", "ts", "dur"}, gzipped, read by step_breakdown.py.

    trace_gpu_events.py TRACE.json.gz OUT.jsonl.gz
"""

import gzip
import json
import sys

GPU = ('"cat": "kernel"', '"cat": "gpu_memcpy"', '"cat": "gpu_memset"')


def main():
    src, dst = sys.argv[1:]
    n = 0
    with gzip.open(src, "rt", errors="ignore") as f, gzip.open(dst, "wt") as out:
        buf, depth, keep = [], 0, False
        in_events = False
        for line in f:
            if not in_events:
                if '"traceEvents"' in line:
                    in_events = True
                continue
            s = line.strip()
            if depth == 0:
                if not s.startswith("{"):
                    continue
                buf, keep = [], False
            buf.append(line)
            keep = keep or any(g in line for g in GPU)
            depth += line.count("{") - line.count("}")
            if depth == 0:
                if keep:
                    text = "".join(buf).strip().rstrip(",")
                    try:
                        e = json.loads(text)
                    except json.JSONDecodeError:
                        continue
                    if e.get("ph") == "X":
                        out.write(json.dumps({"cat": e["cat"], "name": e["name"], "ts": e["ts"], "dur": e["dur"]}) + "\n")
                        n += 1
    print(f"{src}: {n} GPU events -> {dst}")


if __name__ == "__main__":
    main()
