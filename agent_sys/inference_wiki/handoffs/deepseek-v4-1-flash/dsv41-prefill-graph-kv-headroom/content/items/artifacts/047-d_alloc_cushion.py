"""Decode: pre-reserve one large cached block in torch's caching allocator after warm-up (k23, 12-03, cluster A;
analysis/d-runtime-memory-growth.zh-CN.md).

Why. vLLM sizes the sampler's cached blocks with one warm-up pass of `min(max_num_seqs, max_num_batched_tokens)` rows
(gpu_worker.py:1237-1252, after capture_model()'s empty_cache, "so later steps reuse them instead of reserving a new,
larger block at each new batch size"). With speculative decoding the real step samples num_reqs x (k+1) rows, up to
min(T, S x (k+1)). k11 (S=1024) warms 1024 rows -> ~6.0 GiB of cached free blocks, enough for its <= ~1,700 runtime rows,
and torch reserved stays flat for hours. With S=512 (k15/k18/k20) the warm-up leaves only 3.2-4.5 GiB; once the AgentX
ramp pushes a rank past ~1,100-1,700 rows the per-step eager blocks (logits [R, 129280] and the sampler's fp32 copies,
~2.7 MB per row) no longer fit, the allocator maps a new, larger segment at each new maximum and keeps the old ones
cached: reserved +8-12 GiB in ~20 s, device free 0 MB, and the next lazily allocated ROCr scratch (an RCCL
ncclDevKernel_Generic_1 launch, 1 KiB private segment) fails with HSA_STATUS_ERROR_OUT_OF_RESOURCES /
hipErrorLaunchOutOfResources.

What. After Worker.compile_or_warm_up_model() returns (KV cache allocated, graphs captured, last empty_cache done), on
the current (= the runner's main) stream: torch.empty(VPD_D_CUSHION_GIB GiB, uint8) and free it. The segment stays in
torch's cache as ONE free block (default max_split_size: splittable), so every later transient larger than the old
cached blocks is carved out of it and coalesces back when freed -- the k11 behaviour, independent of max_num_seqs. Nothing
else changes (no numerics, no graph, no KV layout). If the device has less than cushion + VPD_D_CUSHION_MIN_FREE_GIB free,
the cushion shrinks to fit and says so.

Check in decode.log: "[d_alloc_cushion] ... reserved X -> X+C GiB" on both ranks; in steplog-d M lines: reserved flat
(start ~ +C) for the whole run, free >= ~3 GiB.

Loaded through d_alloc_cushion.pth; does nothing unless VPD_D_CUSHION_GIB is set (> 0).
"""

import os
import sys

_GIB = float(os.environ.get("VPD_D_CUSHION_GIB", "0") or 0)
_MIN_FREE_GIB = float(os.environ.get("VPD_D_CUSHION_MIN_FREE_GIB", "2"))
_TARGET = "vllm.v1.worker.gpu_worker"


def _log(msg):
    sys.stderr.write(f"[d_alloc_cushion] {msg}\n")


def _reserve(device):
    import torch

    g = 1 << 30
    free, _total = torch.cuda.mem_get_info(device)
    want = int(_GIB * g)
    cap = int(free - _MIN_FREE_GIB * g)
    size = max(0, min(want, cap)) // (2 << 20) * (2 << 20)
    before = torch.cuda.memory_reserved(device)
    if size <= 0:
        _log(f"pid {os.getpid()}: free {free / g:.2f} GiB, no room for a cushion (min free {_MIN_FREE_GIB} GiB)")
        return
    t = torch.empty(size, dtype=torch.uint8, device=device)
    del t
    after = torch.cuda.memory_reserved(device)
    free2, _ = torch.cuda.mem_get_info(device)
    note = "" if size == want else f" (shrunk from {_GIB:.2f} GiB to keep {_MIN_FREE_GIB} GiB free)"
    _log(
        f"pid {os.getpid()} dev {device}: cushion {size / g:.2f} GiB{note}; reserved {before / g:.2f} -> "
        f"{after / g:.2f} GiB, allocated {torch.cuda.memory_allocated(device) / g:.2f} GiB, free {free2 / g:.2f} GiB"
    )


def _patch(m):
    import functools

    cls = m.Worker
    orig = cls.compile_or_warm_up_model

    @functools.wraps(orig)
    def compile_or_warm_up_model(self, *a, **k):
        out = orig(self, *a, **k)
        try:
            _reserve(self.device)
        except Exception as e:  # noqa: BLE001
            _log(f"reserve failed: {e!r}")
        return out

    cls.compile_or_warm_up_model = compile_or_warm_up_model
    _log(f"patched {_TARGET}.Worker.compile_or_warm_up_model in pid {os.getpid()} ({_GIB} GiB)")


if _GIB > 0:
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
