"""Diagnostic only (12-04, crusoe; analysis/d-step-breakdown): why the decode MoE all-gather / reduce-scatter never takes
aiter's custom IPC AG/RS although AiterCustomAllreduce is initialised on the DP group (decode.log "[aiter] Custom allreduce
rank N ... AG 33554432") -- the k93 trace has 0 aiter collective kernels, 86 RCCL calls per step.

Wraps CudaCommunicator._can_use_aiter_ag_rs / all_gatherv / reduce_scatterv / all_gather and logs, for the first
VPD_AGRS_PROBE_N calls per (function, decision) and then every 10,000th: the group, input shapes/dtypes, sizes, the
forward context (cudagraph_runtime_mode, batch_descriptor), each condition of _can_use_aiter_ag_rs, and should_custom_ag.
Python only runs at graph capture and in eager steps, so the capture-time lines are what FULL graph replays execute.
No behaviour change. Enabled by VPD_AGRS_PROBE=1 (loaded through d_agrs_probe.pth).
"""

import collections
import os
import sys

_ON = os.environ.get("VPD_AGRS_PROBE", "0") == "1"
_N = int(os.environ.get("VPD_AGRS_PROBE_N", "12"))
_TARGET = "vllm.distributed.device_communicators.cuda_communicator"
_cnt = collections.Counter()


def _log(msg):
    sys.stderr.write(f"[d_agrs_probe] pid {os.getpid()} {msg}\n")


def _ctx():
    try:
        from vllm.forward_context import get_forward_context

        c = get_forward_context()
        return f"mode={c.cudagraph_runtime_mode} bd={c.batch_descriptor}"
    except Exception as e:  # noqa: BLE001
        return f"no-ctx({type(e).__name__})"


def _desc(x):
    if isinstance(x, (list, tuple)):
        return "[" + ",".join(_desc(i) for i in x) + "]"
    try:
        return f"{tuple(x.shape)}:{str(x.dtype).replace('torch.', '')}"
    except Exception:  # noqa: BLE001
        return type(x).__name__


def _why(self, sizes):
    r = [f"use_aiter_ag_rs={getattr(self, 'use_aiter_ag_rs', None)}",
         f"aiter_ar_comm={'set' if getattr(self, 'aiter_ar_comm', None) is not None else 'None'}"]
    c = getattr(self, "aiter_ar_comm", None)
    if c is not None:
        r.append(f"disabled={getattr(c, 'disabled', '?')}")
    r.append(f"sizes={sizes}")
    r.append(_ctx())
    return " ".join(r)


def _should(self, x):
    c = getattr(self, "aiter_ar_comm", None)
    if c is None:
        return "n/a"
    try:
        if isinstance(x, (list, tuple)):
            return str([bool(c.should_custom_ag(i)) for i in x])
        return str(bool(c.should_custom_ag(x)))
    except Exception as e:  # noqa: BLE001
        return f"err {e!r}"


def _patch(m):
    import functools

    cls = m.CudaCommunicator
    name = lambda self: getattr(self, "unique_name", "?")  # noqa: E731

    orig_can = cls._can_use_aiter_ag_rs

    @functools.wraps(orig_can)
    def _can(self, sizes):
        ok = orig_can(self, sizes)
        sig = _ctx()
        try:
            from vllm.forward_context import get_forward_context

            c = get_forward_context()
            bd = c.batch_descriptor
            sig = (str(c.cudagraph_runtime_mode), getattr(bd, "uniform", None), getattr(bd, "num_reqs", None) is None)
        except Exception:  # noqa: BLE001
            pass
        k = ("can", name(self), ok, sizes is None, sig)
        _cnt[k] += 1
        if _cnt[k] <= _N or _cnt[k] % 10000 == 0:
            _log(f"_can_use_aiter_ag_rs[{name(self)}] -> {ok} (#{_cnt[k]}): {_why(self, sizes)}")
        return ok

    cls._can_use_aiter_ag_rs = _can

    for fn in ("all_gatherv", "reduce_scatterv", "all_gather", "reduce_scatter"):
        orig = getattr(cls, fn, None)
        if orig is None:
            continue

        def make(orig, fn):
            @functools.wraps(orig)
            def w(self, input_, *a, **k):
                key = (fn, name(self), _ctx().split(" bd=")[0])
                _cnt[key] += 1
                if _cnt[key] <= _N or _cnt[key] % 10000 == 0:
                    sizes = k.get("sizes", a[1] if len(a) > 1 else None)
                    extra = f" should_custom_ag={_should(self, input_)}" if "gather" in fn else ""
                    _log(f"{fn}[{name(self)}] #{_cnt[key]} in={_desc(input_)} sizes={sizes} {_ctx()}{extra}")
                return orig(self, input_, *a, **k)

            return w

        setattr(cls, fn, make(orig, fn))
    _log(f"patched {_TARGET}.CudaCommunicator (_can_use_aiter_ag_rs, all_gatherv, reduce_scatterv, all_gather, reduce_scatter)")


if _ON:
    import importlib.abc
    import threading

    _busy = threading.local()

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != _TARGET or getattr(_busy, "on", False):
                return None
            _busy.on = True
            try:
                for finder in sys.meta_path:
                    if finder is self or not hasattr(finder, "find_spec"):
                        continue
                    spec = finder.find_spec(fullname, path, target)
                    if spec is not None:
                        break
                else:
                    return None
            finally:
                _busy.on = False
            loader = spec.loader
            orig_exec_module = loader.exec_module

            def exec_module(module):
                orig_exec_module(module)
                try:
                    _patch(module)
                except Exception as e:  # noqa: BLE001
                    _log(f"patch failed: {e!r}")

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
