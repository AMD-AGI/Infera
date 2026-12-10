"""(calib_site.py = sitecustomize.py without the sitecustomize chaining; loaded by calib_boot.pth.)
Bounded rocprofiler-sdk json-tool window for a running SGLang (Muse) server.

Loaded through PYTHONPATH in every Python process of the server container. Does nothing unless
CALIB_ENABLE=1. Derived from the team recipe
(rocm-systems fork, projects/rocprofiler-sdk/tests/graph-attribution-experiments/sitecustomize.py)
with three additions:
  * mode "window" (default): kernel/HIP-API tracing is paused for the whole startup, including CUDA-graph
    capture, and is only on for a bounded window of CALIB_STEPS VERIFY forwards per rank;
  * a per-forward step recorder (CLOCK_BOOTTIME, the rocprofiler-sdk timestamp domain) that labels each
    ModelRunner.forward as VERIFY / DRAFT / EXTEND / ... exactly like sglang build_step_span_name, so the
    analysis can attribute kernels to phases through the launching HIP call;
  * chaining of any sitecustomize.py that ours shadows.
Mode "capture" reproduces the team behaviour (trace from the first CUDAGraph.capture_begin, which gives
capture-site attribution), then pauses until the window.

Control files in CALIB_TRACE_DIR (host creates/touches them):
  start_window   -> every rank opens its window at its next forward
  finalize       -> every rank writes trace-<pid>.json and then finalized-<pid>
Outputs per process: trace-<pid>.json (json-tool), steps-<pid>.json (window + step labels),
calib-<pid>.log (state transitions).

Env:
  CALIB_ENABLE=1, CALIB_SDK_BUILD=<build dir>, CALIB_TRACE_DIR=<absolute dir>,
  CALIB_MODE=window|capture, CALIB_STEPS=20, CALIB_MAX_WINDOW_S=30, CALIB_CAPTURE_QUIET_S=60
"""
import os
import sys


def _chain_shadowed_sitecustomize():
    here = os.path.dirname(os.path.abspath(__file__))
    for entry in list(sys.path):
        try:
            if not entry or os.path.abspath(entry) == here:
                continue
            cand = os.path.join(entry, "sitecustomize.py")
            if os.path.isfile(cand):
                import runpy

                runpy.run_path(cand, run_name="sitecustomize_chained")
                return cand
        except Exception as exc:  # never break interpreter startup
            sys.stderr.write(f"[calib] chained sitecustomize {entry} failed: {exc!r}\n")
            return None
    return None


def _setup():
    import ctypes
    import json
    import threading
    import time
    from pathlib import Path

    root = Path(os.environ["CALIB_TRACE_DIR"])
    sdk = Path(os.environ["CALIB_SDK_BUILD"])
    mode = os.environ.get("CALIB_MODE", "window")
    steps_target = int(os.environ.get("CALIB_STEPS", "20"))
    max_window_s = float(os.environ.get("CALIB_MAX_WINDOW_S", "30"))
    capture_quiet_s = float(os.environ.get("CALIB_CAPTURE_QUIET_S", "60"))
    # v3b (2026-12-09): CALIB_WINDOWS=N windows of CALIB_STEPS VERIFY forwards each. Window 1 opens on <dir>/start_window,
    # window k >= 2 on <dir>/start_window_<k>. Between windows tracing is PAUSED (json_tool_pause_until_graph, the same
    # call used before window 1; code objects stay traced, so kernels JIT-loaded between windows keep their symbols);
    # only the last window calls json_tool_stop. N=1 is exactly the v2 behaviour.
    n_windows = max(1, int(os.environ.get("CALIB_WINDOWS", "1")))
    pid = os.getpid()
    root.mkdir(parents=True, exist_ok=True)
    os.environ["ROCPROFILER_TOOL_OUTPUT_FILE"] = str(root / f"trace-{pid}.json")
    logf = open(root / f"calib-{pid}.log", "a", buffering=1)

    def now():
        return time.clock_gettime_ns(time.CLOCK_BOOTTIME)

    def log(msg):
        logf.write(f"{now()} {msg}\n")

    import torch  # loads HIP -> rocprofiler-register -> json-tool tool_init (team recipe relies on this)

    tool_path = sdk / "lib/rocprofiler-sdk/librocprofiler-sdk-json-tool.so"
    tool = ctypes.CDLL(str(tool_path))
    tool.json_tool_pause_until_graph.restype = None
    tool.json_tool_finalize_idle_worker.restype = None
    tool.json_tool_start.restype = ctypes.c_int
    tool.json_tool_stop.restype = ctypes.c_int
    maps = [l.split()[-1] for l in open("/proc/self/maps") if "rocprofiler-sdk" in l]
    log(f"init mode={mode} argv={sys.argv[:3]} sdk_maps={sorted(set(maps))}")

    lock = threading.Lock()
    st = {"state": "pre", "t_open": None, "t_close": None, "n_verify": 0, "steps": [],
          "last_capture_end": None, "capture_started": False, "close_req": False, "tp_rank": None, "ranks": {},
          "win": 1, "windows": [], "t_first_open": None}
    tool.json_tool_pause_until_graph()

    if mode == "capture":
        orig_begin = torch.cuda.CUDAGraph.capture_begin
        orig_end = torch.cuda.CUDAGraph.capture_end

        def capture_begin(self, *a, **k):
            with lock:
                if not st["capture_started"]:
                    st["capture_started"] = True
                    st["state"] = "capturing"
                    rc = tool.json_tool_start()
                    log(f"capture tracing start rc={rc}")
            return orig_begin(self, *a, **k)

        def capture_end(self, *a, **k):
            r = orig_end(self, *a, **k)
            st["last_capture_end"] = time.monotonic()
            return r

        torch.cuda.CUDAGraph.capture_begin = capture_begin
        torch.cuda.CUDAGraph.capture_end = capture_end

    def close_window(reason, sync=True):
        # caller holds lock
        if sync:
            try:
                torch.cuda.synchronize()
            except Exception as exc:
                log(f"sync failed {exc!r}")
        last = st["win"] >= n_windows or reason == "finalize_requested"
        if last:
            rc = tool.json_tool_stop()
        else:
            tool.json_tool_pause_until_graph()  # v3b: between windows pause only (see n_windows)
            rc = 0
        st["t_close"] = now()
        st["windows"].append({"win": st["win"], "start_ns": st["t_open"], "end_ns": st["t_close"], "close_reason": reason,
                              "n_verify": st["n_verify"], "last": last})
        out = {"pid": pid, "tp_rank": st["tp_rank"], "mode": mode, "clock": "CLOCK_BOOTTIME",
               "ranks": st["ranks"],  # v2: gpu_id etc. of the ModelRunner that opened the window
               "window_start_ns": st["t_first_open"], "window_end_ns": st["t_close"], "close_reason": reason,
               "n_verify": sum(w["n_verify"] for w in st["windows"]), "steps": st["steps"],
               "windows": st["windows"], "n_windows_planned": n_windows}
        tmp = root / f".steps-{pid}.json.tmp"
        tmp.write_text(json.dumps(out))
        tmp.rename(root / f"steps-{pid}.json")
        log(f"window closed win={st['win']} last={int(last)} reason={reason} rc={rc} steps={len(st['steps'])} verify={st['n_verify']}")
        if last:
            st["state"] = "done"
        else:
            st["win"] += 1
            st["n_verify"] = 0
            st["close_req"] = False
            st["t_open"] = None
            st["state"] = "pre"

    def wrap_forward(orig):
        def forward(self, forward_batch, *a, **k):
            s = st["state"]
            if s == "capturing" and mode == "capture":
                lce = st["last_capture_end"]
                if lce is not None and time.monotonic() - lce > capture_quiet_s \
                        and not torch.cuda.is_current_stream_capturing():
                    with lock:
                        if st["state"] == "capturing":
                            torch.cuda.synchronize()
                            # pause dispatch + HIP API only: json_tool_stop() would also stop CODE_OBJECT, and
                            # kernels JIT-loaded before the window then have no symbol (v180p2: 372 window
                            # dispatches unnamed; json-tool write_perfetto derefs the missing symbol -> SIGSEGV)
                            tool.json_tool_pause_until_graph()
                            rc = 0
                            st["state"] = "pre"
                            log(f"capture tracing stop (pause, code objects still traced) rc={rc}")
            if s == "armed":
                with lock:
                    if st["state"] == "armed":
                        st["tp_rank"] = getattr(self, "tp_rank", None)
                        for _k in ("gpu_id", "tp_rank", "dp_rank", "moe_ep_rank", "attn_dp_rank"):
                            _v = getattr(self, _k, None)
                            if isinstance(_v, int):
                                st["ranks"][_k] = _v
                        rc = tool.json_tool_start()
                        st["t_open"] = now()
                        if st["t_first_open"] is None:
                            st["t_first_open"] = st["t_open"]
                        st["state"] = "open"
                        log(f"window open win={st['win']} rc={rc} tp_rank={st['tp_rank']}")
            if st["state"] != "open":
                return orig(self, forward_batch, *a, **k)
            t0 = now()
            r = orig(self, forward_batch, *a, **k)
            t1 = now()
            try:
                fm = forward_batch.forward_mode
                draft = bool(getattr(self, "is_draft_worker", False))
                stage = "DRAFT" if draft else ("VERIFY" if fm.name == "TARGET_VERIFY" else fm.name)
                st["steps"].append({"t0": t0, "t1": t1, "stage": stage, "mode": fm.name, "draft": draft,
                                    "bs": int(getattr(forward_batch, "batch_size", -1) or -1),
                                    "extend_tokens": int(getattr(forward_batch, "extend_num_tokens", 0) or 0),
                                    "win": st["win"]})
                if stage == "VERIFY":
                    st["n_verify"] += 1
            except Exception as exc:
                log(f"label failed {exc!r}")
            with lock:
                if st["state"] == "open" and (st["n_verify"] >= steps_target or st["close_req"]):
                    close_window("steps" if st["n_verify"] >= steps_target else "max_window_s")
            return r

        forward._calib_wrapped = True
        return forward

    def patch_model_runner(mod):
        cls = getattr(mod, "ModelRunner", None)
        if cls is None or getattr(cls.forward, "_calib_wrapped", False):
            return
        cls.forward = wrap_forward(cls.forward)
        log("patched ModelRunner.forward")

    import importlib.abc
    import importlib.machinery

    target = "sglang.srt.model_executor.model_runner"

    class _Loader(importlib.abc.Loader):
        def __init__(self, inner):
            self.inner = inner

        def create_module(self, spec):
            return self.inner.create_module(spec)

        def exec_module(self, module):
            self.inner.exec_module(module)
            try:
                patch_model_runner(module)
            except Exception as exc:
                log(f"patch failed {exc!r}")

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target_mod=None):
            if name != target:
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is not None and spec.loader is not None:
                spec.loader = _Loader(spec.loader)
            return spec

    if target in sys.modules:
        patch_model_runner(sys.modules[target])
    else:
        sys.meta_path.insert(0, _Finder())

    def control():
        last_pause = 0.0
        while True:
            time.sleep(0.2)
            s = st["state"]
            if s == "pre" and mode == "window" and time.monotonic() - last_pause > 2.0:
                # Safety net: if tool_init ran after our first pause, stop dispatch tracing again.
                tool.json_tool_pause_until_graph()
                last_pause = time.monotonic()
            if s == "pre" and (root / ("start_window" if st["win"] == 1 else f"start_window_{st['win']}")).exists():
                with lock:
                    if st["state"] == "pre":
                        st["state"] = "armed"
                        log(f"armed win={st['win']}")
            if s == "open" and st["t_open"] and (now() - st["t_open"]) / 1e9 > max_window_s:
                st["close_req"] = True
                time.sleep(5.0)
                with lock:
                    if st["state"] == "open":  # no forward arrived: close from this thread
                        close_window("max_window_s_idle", sync=False)
            if (root / "finalize").exists() and s in ("done", "pre", "armed"):
                with lock:
                    if st["state"] in ("armed", "open"):
                        close_window("finalize_requested", sync=False)
                    tool.json_tool_finalize_idle_worker()
                (root / f"finalized-{pid}").write_text("done\n")
                log("finalized")
                return

    threading.Thread(target=control, name="calib-control", daemon=True).start()


if os.environ.get("CALIB_ENABLE") == "1" and os.environ.get("CALIB_SKIP") != "1":
    try:
        _setup()
    except Exception as _exc:
        sys.stderr.write(f"[calib] setup failed, profiler window disabled: {_exc!r}\n")

