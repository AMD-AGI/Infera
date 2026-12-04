"""Decode: run the MoE-dispatch all-gather of the DP group through aiter's custom IPC all-gather inside the FULL CUDA
graphs (12-04, crusoe; analysis/d-step-breakdown.zh-CN.md candidate #1; root cause found with instr/d_agrs_probe.py).

Why the stock gate never fires. CudaCommunicator.all_gatherv only takes aiter's custom AG when
_can_use_aiter_ag_rs() sees forward-context cudagraph_runtime_mode == FULL and batch_descriptor.uniform. That gate was
written for the V1 runner, where CUDAGraphWrapper sets both while capturing a uniform-decode FULL graph. This image runs
model runner V2 (vllm/v1/worker/gpu): CudaGraphManager.capture() calls forward_fn(CUDAGraphMode.NONE) inside
torch.cuda.graph(...) (v1/worker/gpu/cudagraph_utils.py:536-540) with batch_descriptor=None, and set_forward_context fills
in BatchDescriptor(num_tokens) whose uniform defaults to False (forward_context.py:328). Nothing in the image ever sets
uniform=True, and FULL graphs are replayed without Python (run_fullgraph). So every captured decode graph records the
PyNccl (RCCL) path. The aiter IPC machinery itself is ready: the 'dp:0' CudaCommunicator has use_aiter_ag_rs=True, and
the capture already runs inside dp.graph_capture() -> aiter_ar_comm.capture() (parallel_state.graph_capture), so graph
inputs are recorded during capture and their IPC handles exchanged when the capture context exits.

What. CudaCommunicator.all_gatherv of a group whose name contains "dp" takes aiter's custom_all_gather for every tensor
of the call iff ALL of:
  - VPD_D_AITER_AG=1 (only the decode leg gets it; the prefill leg runs eager and never captures),
  - torch.cuda.is_current_stream_capturing() (graph capture only: eager, profile and dummy runs and the eager warm-up
    forward that precedes each capture keep PyNccl),
  - dim == 0 and per-rank sizes uniform (sizes None or all equal; capture passes num_tokens_across_dp = full(n)),
  - use_aiter_ag_rs, aiter_ar_comm set and not disabled, and aiter's should_custom_ag() is True for every tensor,
  - (VPD_D_AITER_AG_REQUIRE_CTX=1, default) the vLLM aiter capture() context is active for this comm, i.e. the graph is
    being captured under graph_capture() so its input buffers get registered at capture end,
  - (VPD_D_AITER_AG_CONSENSUS=1, default) both ranks agree: the local decision is MIN-all-reduced over the group's gloo
    cpu_group before any aiter call. After the calls, a second gloo all-reduce checks that aiter returned a tensor for the
    same tensors on every rank; if not, it raises (a graph whose ranks recorded different collectives would hang or
    read stale peer memory at replay; better to fail at startup). If aiter returned None for some tensor on all ranks,
    the whole call falls back to PyNccl like vLLM's own code (the already-recorded aiter kernels then run on both ranks
    and their outputs are discarded -- symmetric, harmless).
Both gloo calls are host-only (no CUDA API), so they are legal during stream capture; cost ~2 x 0.1 ms per captured AG.
Otherwise the stock all_gatherv runs (bit-identical behaviour). reduce_scatterv is untouched.

Check in decode.log: "[d_aiter_ag] pid N patched ..." once per process; per captured decision the first
VPD_D_AITER_AG_LOG_N lines "aiter AG ..." / "pynccl AG (reason) ..."; at each aiter capture() exit
"capture ctx exit: aiter AG calls A (tensors T), pynccl AG calls P while capturing, register X ms, total registered R".
Loaded through d_aiter_ag.pth.
"""

import collections
import os
import sys
import threading
import time

_ON = os.environ.get("VPD_D_AITER_AG", "0") == "1"
_CONSENSUS = os.environ.get("VPD_D_AITER_AG_CONSENSUS", "1") == "1"
_REQUIRE_CTX = os.environ.get("VPD_D_AITER_AG_REQUIRE_CTX", "1") == "1"
_LOG_N = int(os.environ.get("VPD_D_AITER_AG_LOG_N", "4"))
_TARGET = "vllm.distributed.device_communicators.cuda_communicator"

# Runtime switch (the unit test flips it to capture PyNccl reference graphs in the same process).
STATE = {"enabled": True}
# Counters: capture-time decisions only (Python never runs at FULL-graph replay).
C = collections.Counter()
_logged = collections.Counter()


def _log(msg):
    sys.stderr.write(f"[d_aiter_ag] pid {os.getpid()} {msg}\n")
    sys.stderr.flush()


def _desc(xs):
    return "[" + ",".join(f"{tuple(x.shape)}:{str(x.dtype).replace('torch.', '')}" for x in xs) + "]"


def _agree(cpu_group, vals):
    """MIN and MAX over the group of a small list of ints (gloo, host only)."""
    import torch
    import torch.distributed as dist

    t = torch.tensor(list(vals) + [-v for v in vals], dtype=torch.int64)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=cpu_group)
    n = len(vals)
    return [int(v) for v in t[:n]], [-int(v) for v in t[n:]]


def _local_decision(self, inputs, dim, sizes):
    """(ok, reason). Must depend only on things identical on all ranks of the group."""
    import torch

    if not STATE["enabled"]:
        return False, "disabled"
    if not torch.cuda.is_current_stream_capturing():
        return False, "not-capturing"
    if dim != 0:
        return False, "dim"
    if sizes is not None and not all(s == sizes[0] for s in sizes):
        return False, "non-uniform"
    c = self.aiter_ar_comm
    if not self.use_aiter_ag_rs or c is None or c.disabled:
        return False, "no-aiter"
    if _REQUIRE_CTX and getattr(c, "_vpd_cap_depth", 0) <= 0:
        return False, "no-capture-ctx"
    for x in inputs:
        if not c.should_custom_ag(x):
            return False, f"should_custom_ag-false {tuple(x.shape)}:{x.dtype}"
    return True, "ok"


def _patch(m):
    import contextlib
    import functools

    import torch

    cls = m.CudaCommunicator
    orig_agv = cls.all_gatherv

    @functools.wraps(orig_agv)
    def all_gatherv(self, input_, dim=0, sizes=None):
        if "dp" not in getattr(self, "unique_name", "") or self.world_size == 1:
            return orig_agv(self, input_, dim, sizes)
        capturing = torch.cuda.is_current_stream_capturing()
        if not capturing:
            # Eager / profile / dummy / warm-up: stock path, nothing collective added.
            C["eager_stock"] += 1
            return orig_agv(self, input_, dim, sizes)
        single = isinstance(input_, torch.Tensor)
        inputs = [input_] if single else list(input_)
        ok, why = _local_decision(self, inputs, dim, sizes)
        if _CONSENSUS:
            mins, maxs = _agree(self.cpu_group, [int(ok)])
            if mins[0] != maxs[0]:
                C["cap_disagree"] += 1
                if _logged["disagree"] < _LOG_N:
                    _logged["disagree"] += 1
                    _log(f"ranks disagree on aiter AG ({self.unique_name}, local {why}) -> pynccl on all ranks")
            ok = bool(mins[0])
            if not ok and why == "ok":
                why = "peer-refused"
        if not ok:
            C["cap_pynccl"] += 1
            k = f"pynccl:{why.split(' ')[0]}"
            if _logged[k] < _LOG_N:
                _logged[k] += 1
                _log(f"pynccl AG ({why}) [{self.unique_name}] in={_desc(inputs)} sizes={sizes}")
            return orig_agv(self, input_, dim, sizes)

        c = self.aiter_ar_comm
        outs = [c.custom_all_gather(x, dim=0) for x in inputs]
        mask = sum(1 << i for i, o in enumerate(outs) if o is not None)
        if _CONSENSUS:
            mins, maxs = _agree(self.cpu_group, [mask])
            if mins[0] != maxs[0]:
                raise RuntimeError(
                    f"[d_aiter_ag] aiter custom_all_gather returned None on a subset of ranks "
                    f"({self.unique_name}, local mask {mask:#x}, min {mins[0]:#x}, max {maxs[0]:#x}, "
                    f"in={_desc(inputs)}): the captured graphs would diverge; unset VPD_D_AITER_AG")
        full = (1 << len(inputs)) - 1
        if mask != full:
            C["cap_aiter_none_fallback"] += 1
            if _logged["none"] < _LOG_N:
                _logged["none"] += 1
                _log(f"aiter custom_all_gather returned None (mask {mask:#x}) [{self.unique_name}] "
                     f"in={_desc(inputs)} -> pynccl for the whole call")
            return orig_agv(self, input_, dim, sizes)
        C["cap_aiter"] += 1
        C["cap_aiter_tensors"] += len(inputs)
        cc = getattr(c, "_vpd_cnt", None)
        if cc is not None:
            cc["aiter"] += 1
            cc["tensors"] += len(inputs)
        if _logged["aiter"] < _LOG_N:
            _logged["aiter"] += 1
            _log(f"aiter AG [{self.unique_name}] in={_desc(inputs)} sizes={sizes} -> "
                 f"out={_desc(outs)} (aiter calls so far {C['cap_aiter']})")
        return outs[0] if single else outs

    all_gatherv._vpd_d_aiter_ag = True
    cls.all_gatherv = all_gatherv

    # Track the vLLM aiter capture() context (entered by GroupCoordinator.graph_capture for the dp group) and time the
    # IPC registration that happens when it exits.
    acls = getattr(m, "AiterCustomAllreduce", None)
    if acls is not None and not getattr(acls, "_vpd_cap_patched", False):
        orig_capture = acls.capture

        @contextlib.contextmanager
        def capture(self):
            inner = orig_capture(self)
            inner.__enter__()
            self._vpd_cap_depth = getattr(self, "_vpd_cap_depth", 0) + 1
            prev = getattr(self, "_vpd_cnt", None)
            self._vpd_cnt = collections.Counter()
            pyn0 = C["cap_pynccl"]
            exc = (None, None, None)
            try:
                yield
            except BaseException:
                exc = sys.exc_info()
                raise
            finally:
                self._vpd_cap_depth -= 1
                cnt = self._vpd_cnt
                self._vpd_cnt = prev
                t0 = time.perf_counter()
                inner.__exit__(*exc)  # aiter registers the recorded graph inputs (IPC handle exchange) here
                dt = (time.perf_counter() - t0) * 1e3
                if cnt["aiter"] or exc[0] is not None:
                    C["registered_tensors"] += cnt["tensors"]
                    _log(f"capture ctx exit: aiter AG calls {cnt['aiter']} (tensors {cnt['tensors']}), pynccl AG calls "
                         f"{C['cap_pynccl'] - pyn0} while capturing (all groups), register {dt:.1f} ms, total aiter "
                         f"AG tensors registered {C['registered_tensors']}, counters {dict(C)}"
                         + (f", exception {exc[0].__name__}" if exc[0] is not None else ""))

        acls.capture = capture
        acls._vpd_cap_patched = True
    _log(f"patched {_TARGET}.CudaCommunicator.all_gatherv (dp groups, graph capture only; consensus {_CONSENSUS}, "
         f"require capture ctx {_REQUIRE_CTX}, aiter capture() tracked {acls is not None})")


if _ON:
    import importlib.abc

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

    if _TARGET in sys.modules:
        _patch(sys.modules[_TARGET])
    else:
        sys.meta_path.insert(0, _Finder())
