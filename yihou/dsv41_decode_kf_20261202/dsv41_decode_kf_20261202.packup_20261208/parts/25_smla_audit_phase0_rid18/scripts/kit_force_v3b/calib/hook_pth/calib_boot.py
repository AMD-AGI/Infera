"""Boot the calibrated-profiler hook from a .pth file (2026-12-02, dsv41 D engine on SGLang 5d521f0d2a).

v2 (2026-12-09, AKLR gap kit kit_force_v3, SGLang 0.5.23): loaded as zzz_calib_boot.pth (after the overlay's
zz_kfov6_0523.pth); additionally requires /proc/self/cmdline to contain "sglang" or "multiprocessing", so the AKLR
install step that runs in the D container before launch_server (pip, python -c ...) does not load the profiler.

Why: SGLang 1.0 starts its scheduler ranks with an exec environment that lacks the container's docker -e variables
(PYTHONPATH, CALIB_*, ROCP_TOOL_LIBRARIES were absent from /proc/<rank>/environ on v200cp) and restores them later in
Python, so a PYTHONPATH sitecustomize never runs in the ranks. A .pth file in site-packages runs in every interpreter
regardless of env. This module sets the profiler env from /calib/hook/calib_env.json (only when that file exists, i.e.
only in the container that mounts it) before torch is imported, then runs calib_site (the kit hook).
"""
import json
import os
import sys

_CFG = "/calib/hook_pth/calib_env.json"
_GATE = "/tmp/calib/ENABLE"  # created by the driver in the D container's /tmp only (P containers have their own /tmp)


def _cmdline_ok():
    try:
        with open("/proc/self/cmdline", "rb") as f:
            c = f.read().replace(b"\0", b" ")
    except OSError:
        return False
    return b"sglang" in c or b"multiprocessing" in c


if os.path.isfile(_CFG) and os.path.isfile(_GATE) and _cmdline_ok() and os.environ.get("CALIB_SKIP") != "1" and "calib_site" not in sys.modules:
    try:
        for k, v in json.load(open(_CFG)).items():
            if k == "LD_LIBRARY_PATH":
                continue  # read by the loader at exec time only; the image already resolves the SDK (mounted over the wheel)
            os.environ[k] = str(v)
        # v3b: per-arm window plan from the host (chain_env.sh writes /tmp/calib/WINDOWS = "windows=<N> steps=<S>")
        if os.path.isfile("/tmp/calib/WINDOWS"):
            _w = dict(x.split("=", 1) for x in open("/tmp/calib/WINDOWS").read().split() if "=" in x)
            if _w.get("windows", "").isdigit():
                os.environ["CALIB_WINDOWS"] = _w["windows"]
            if _w.get("steps", "").isdigit():
                os.environ["CALIB_STEPS"] = _w["steps"]
        if "/calib/hook_pth" not in sys.path:
            sys.path.insert(0, "/calib/hook_pth")
        import calib_site  # noqa: F401  (runs _setup when CALIB_ENABLE=1)
    except Exception as exc:  # never break interpreter startup
        sys.stderr.write(f"[calib_boot] failed: {exc!r}\n")
