#!/usr/bin/env python3
"""Single-GPU smoke probe for the fork json-tool, mirroring what the Muse server window does.

Run with the same env as the server (ROCP_TOOL_LIBRARIES, ROCPROFILER_REGISTER_LIBRARY, ...) and
ROCPROFILER_TOOL_OUTPUT_FILE=<out>/trace-<mode>.json. Writes <out>/sidecar-<mode>.json.

  --mode window : capture is NOT traced (server mode "window"); tracing only around 20 replays + eager ops.
  --mode capture: capture is traced, tracing stopped, then restarted for the replays (open question 3:
                  does capture attribution survive stop/start?).
  --mode multiwin (v3b, 2026-12-09): like window, but --windows N (3) windows; between windows tracing is PAUSED
                  (json_tool_pause_until_graph, the server hook's between-window call) and 5 "gap" replays run that
                  must NOT appear; only the last window calls json_tool_stop. Writes sidecar-multiwin<k>.json per
                  window (other_windows = the other windows' [t0, t1], so G3 ignores them) into one trace-multiwin.json.
Sequence: pause -> eager warmup -> capture graph (5-6 kernel nodes) -> [start] -> 20 replays (each bracketed
by CLOCK_BOOTTIME host stamps and torch.cuda.Event) -> 10 eager matmuls -> sync -> [stop] -> 5 more replays
(must NOT appear) -> finalize.
"""
import argparse
import ctypes
import json
import os
import time
from pathlib import Path

import torch


def now():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["window", "capture", "multiwin"], required=True)
    p.add_argument("--sdk-build", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--replays", type=int, default=20)
    p.add_argument("--windows", type=int, default=3)
    a = p.parse_args()
    tool = ctypes.CDLL(str(Path(a.sdk_build) / "lib/rocprofiler-sdk/librocprofiler-sdk-json-tool.so"))
    tool.json_tool_pause_until_graph.restype = None
    tool.json_tool_finalize_idle_worker.restype = None
    side = {"mode": a.mode, "pid": os.getpid(), "clock": "CLOCK_BOOTTIME",
            "sdk_maps": sorted({l.split()[-1] for l in open("/proc/self/maps") if "rocprofiler-sdk" in l}),
            "torch": torch.__version__, "hip": torch.version.hip, "device": torch.cuda.get_device_name(0)}
    tool.json_tool_pause_until_graph()

    dev = torch.device("cuda:0")
    x = torch.randn(512, 1024, device=dev, dtype=torch.bfloat16)
    w = torch.randn(1024, 2048, device=dev, dtype=torch.bfloat16)
    w_ = w
    dst = torch.empty(512, 2048, device=dev, dtype=torch.bfloat16)
    acc = torch.empty((), device=dev, dtype=torch.float32)

    def body():
        y = x @ w
        y = y + 1.0
        y = torch.relu(y)
        dst.copy_(y)
        acc.copy_(y.float().sum())

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            body()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    if a.mode == "capture":
        side["capture_start_rc"] = tool.json_tool_start()
    side["capture_t0"] = now()
    with torch.cuda.graph(g):
        body()
    torch.cuda.synchronize()
    side["capture_t1"] = now()
    if a.mode == "capture":
        side["capture_stop_rc"] = tool.json_tool_stop()

    if a.mode == "multiwin":
        wins = []
        for k in range(a.windows):
            w = {"window_start_rc": tool.json_tool_start(), "window_t0": now()}
            reps = []
            for i in range(a.replays):
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                h0 = now()
                g.replay()
                h1 = now()
                e1.record()
                reps.append([h0, h1, e0, e1])
            torch.cuda.synchronize()
            eager_t0 = now()
            for _ in range(10):
                _ = x @ w_
            torch.cuda.synchronize()
            eager_t1 = now()
            w["window_t1"] = now()
            if k < a.windows - 1:
                tool.json_tool_pause_until_graph()
                w["window_stop_rc"] = "pause"
            else:
                w["window_stop_rc"] = tool.json_tool_stop()
            w["replays"] = [{"host_t0": h0, "host_t1": h1, "event_ms": e0.elapsed_time(e1)} for h0, h1, e0, e1 in reps]
            w["eager"] = {"host_t0": eager_t0, "host_t1": eager_t1, "count": 10}
            w["gap_t0"] = now()
            for _ in range(5):  # paused (or stopped after the last window): must not be traced
                g.replay()
            torch.cuda.synchronize()
            w["gap_t1"] = now()
            wins.append(w)
        a.out.mkdir(parents=True, exist_ok=True)
        for k, w in enumerate(wins, 1):
            d = dict(side, **w, mode="multiwin", window=k,
                     other_windows=[[o["window_t0"], o["window_t1"]] for o in wins if o is not w])
            (a.out / f"sidecar-multiwin{k}.json").write_text(json.dumps(d, indent=1))
        tool.json_tool_finalize_idle_worker()
        print(json.dumps({"mode": "multiwin", "windows": [{k: v for k, v in w.items() if k != "replays"} for w in wins]}, indent=1))
        return

    # window
    side["window_start_rc"] = tool.json_tool_start()
    side["window_t0"] = now()
    reps = []
    for i in range(a.replays):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        h0 = now()
        g.replay()
        h1 = now()
        e1.record()
        reps.append([h0, h1, e0, e1])
    torch.cuda.synchronize()
    eager_t0 = now()
    for _ in range(10):
        _ = x @ w
    torch.cuda.synchronize()
    eager_t1 = now()
    side["window_t1"] = now()
    side["window_stop_rc"] = tool.json_tool_stop()
    side["replays"] = [{"host_t0": h0, "host_t1": h1, "event_ms": e0.elapsed_time(e1)} for h0, h1, e0, e1 in reps]
    side["eager"] = {"host_t0": eager_t0, "host_t1": eager_t1, "count": 10}

    # after stop: must not be traced
    side["post_t0"] = now()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    side["post_t1"] = now()

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"sidecar-{a.mode}.json").write_text(json.dumps(side, indent=1))
    tool.json_tool_finalize_idle_worker()
    print(json.dumps({k: v for k, v in side.items() if k not in ("replays",)}, indent=1))


if __name__ == "__main__":
    main()
