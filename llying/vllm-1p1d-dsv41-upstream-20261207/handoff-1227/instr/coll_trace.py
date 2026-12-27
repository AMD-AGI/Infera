"""Count every device collective per process and log the ones issued outside CUDA-graph capture (decode DP2 deadlock).

Hypothesis H1 (HANDOFF 11): the two decode DP ranks drift one same-shape collective apart (DP padding gives both
ranks identical shapes, so RCCL keeps pairing op N with op N+1 silently) and the drift only turns into a hang when one
rank stops issuing steps while waiting for its own GPU (rank 0's 0-token step skips the DP sync; batch queue full).
In FULL-graph decode, collectives are enqueued only at capture time; replays issue none from Python. So any collective
seen here outside capture during serving is a candidate for the extra op, and the per-rank cumulative counts tell
whether the ranks diverged.

Wraps PyNcclCommunicator's collectives and torch.distributed's device collectives. Per process, writes
$VPD_COLL_TRACE_DIR/coll-<pid>.log: "C" capture totals (every 2000 captured ops and at exit), "E" one line per eager
collective (wall, dp rank, cumulative eager count, op, shape, dtype, caller frames). Loaded through coll_trace.pth;
does nothing unless VPD_COLL_TRACE_DIR is set.
"""

import atexit
import os
import sys
import time
import traceback

_DIR = os.environ.get("VPD_COLL_TRACE_DIR")
_PYNCCL = "vllm.distributed.device_communicators.pynccl"
_OPS = ("all_reduce", "all_gather", "all_gatherv", "reduce_scatter", "reduce_scatterv", "all_to_all_single",
        "broadcast", "send", "recv", "reduce", "scatter")
_TD_OPS = ("all_reduce", "all_gather_into_tensor", "reduce_scatter_tensor", "all_to_all_single", "broadcast",
           "all_gather", "_all_gather_base", "_reduce_scatter_base")
_st = {"f": None, "cap": 0, "eager": 0, "rank": None, "in": 0}


def _out():
    if _st["f"] is None:
        os.makedirs(_DIR, exist_ok=True)
        _st["f"] = open(os.path.join(_DIR, f"coll-{os.getpid()}.log"), "a", buffering=1)
    return _st["f"]


def _rank():
    if _st["rank"] is None:
        try:
            from vllm.distributed.parallel_state import get_dp_group
            _st["rank"] = get_dp_group().rank_in_group
        except Exception:  # noqa: BLE001
            return "?"
    return _st["rank"]


def _desc(args):
    for a in args:
        if hasattr(a, "shape") and hasattr(a, "dtype"):
            return f"{tuple(a.shape)} {str(a.dtype).replace('torch.', '')}"
    return "-"


def _record(kind, op, args):
    import torch
    if _st["in"]:  # torch.distributed called from inside a wrapped pynccl op: count once
        return
    t = next((a for a in args if hasattr(a, "is_cuda")), None)
    if t is None and args and isinstance(args[0], (list, tuple)) and args[0]:
        t = args[0][0] if hasattr(args[0][0], "is_cuda") else None
    if t is None or not t.is_cuda:  # gloo / CPU (the per-step DP sync) is not what drifts on the GPU
        return
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        _st["cap"] += 1
        if _st["cap"] % 2000 == 0:
            _out().write(f"C {time.time():.3f} r{_rank()} captured {_st['cap']}\n")
        return
    _st["eager"] += 1
    frames = [f for f in traceback.extract_stack(limit=14) if "coll_trace" not in f.filename]
    where = " < ".join(f"{os.path.basename(f.filename)}:{f.lineno}:{f.name}" for f in reversed(frames[-6:]))
    _out().write(f"E {time.time():.3f} r{_rank()} n{_st['eager']} {kind}.{op} {_desc(args)} | {where}\n")


def _wrap(owner, name, kind):
    orig = getattr(owner, name, None)
    if orig is None or getattr(orig, "_coll_trace", False):
        return

    def wrapper(*args, **kwargs):
        _record(kind, name, args)
        _st["in"] += 1
        try:
            return orig(*args, **kwargs)
        finally:
            _st["in"] -= 1

    wrapper._coll_trace = True
    setattr(owner, name, wrapper)


def _patch_pynccl(m):
    for op in _OPS:
        _wrap(m.PyNcclCommunicator, op, "pynccl")
    sys.stderr.write(f"[coll_trace] patched PyNcclCommunicator in pid {os.getpid()}\n")


def _patch_td():
    import torch.distributed as td
    for op in _TD_OPS:
        _wrap(td, op, "td")


@atexit.register
def _bye():
    if _st["f"] is not None:
        _st["f"].write(f"C {time.time():.3f} r{_rank()} captured {_st['cap']} eager {_st['eager']} (exit)\n")


if _DIR:
    import importlib.abc

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname not in (_PYNCCL, "torch.distributed"):
                return None
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None:
                    break
            else:
                return None
            loader = spec.loader
            orig_exec_module = loader.exec_module

            def exec_module(module):
                orig_exec_module(module)
                try:
                    if fullname == _PYNCCL:
                        _patch_pynccl(module)
                    else:
                        _patch_td()
                except Exception as e:  # noqa: BLE001
                    sys.stderr.write(f"[coll_trace] patch of {fullname} failed: {e!r}\n")

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
