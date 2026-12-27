"""vLLM OffloadingConnector CPU tier in HIP VMM host memory instead of torch's pinned host allocator (HANDOFF R32).

On ROCm the CPU tier does not use the shared mmap region (spec.py _uses_shared_region() is False for ROCm): each KV
tensor's CPU copy is torch.zeros(..., pin_memory=True) in v1/kv_offload/cpu/gpu_worker.py, i.e. hipHostMalloc through
torch's caching host allocator (rounded up to a power of two). instr/offload_vmm.py patched the mmap region and was
inert (R32). This module replaces that allocation: gpu_worker's module-level `torch` becomes a proxy whose zeros()
returns, for pinned CPU tensors of 1 GiB or more, a CPU view of HIP VMM host memory (the snapshot's Engram helpers,
models/deepseek_v41/amd/ops/engram_host_table.py: hipMemCreate on the GPU's NUMA node, a CPU mapping of the exported FDs
and a separate GPU virtual mapping; exact size, not zero-filled: blocks are stored before they are loaded). Every pointer
compute_sub_block_ptrs hands to the copy op is moved by the GPU - CPU address delta, so transfers are asynchronous
device-to-device copies to host-backed GPU addresses. Everything else on the proxy is torch itself.

Chunks (2 GiB) alternate over the host's NUMA nodes (VPD_OFFLOAD_VMM_NUMA=interleave, the default; "local" keeps them
on the GPU's node). R33-A put both engines' 206 GiB on the prefill GPUs' node 0, next to the Engram tables and 440 GB of
page cache, and the node then ran a compaction storm (390 KFD evictions, 8.7M page migrations); UMBP's VMM pool
interleaves for the same reason.

Loaded through offload_vmm3.pth; does nothing unless VPD_OFFLOAD_VMM3=1.
"""

import os
import sys

_ON = os.environ.get("VPD_OFFLOAD_VMM3") == "1"
_NUMA = os.environ.get("VPD_OFFLOAD_VMM_NUMA", "interleave")
_WORKER = "vllm.v1.kv_offload.cpu.gpu_worker"
_MIN_BYTES = 1 << 30
_regions = []  # (cpu_base, size, delta mod 2**64)
_keep = []  # GPU views (they keep the mappings alive)


def _delta_for(ptr):
    for base, size, delta in _regions:
        if base <= ptr < base + size:
            return delta
    return None


def _vmm_zeros(torch, size, dtype):
    from vllm.models.deepseek_v41.amd.ops import engram_host_table as eht

    numel = 1
    for s in size:
        numel *= s
    nbytes = numel * torch.empty((), dtype=dtype).element_size()
    if _NUMA == "interleave":
        nodes = sorted(int(d[4:]) for d in os.listdir("/sys/devices/system/node") if d.startswith("node") and d[4:].isdigit())
        padded = eht.round_up(nbytes, eht._page_bytes())
        handles, fds = [], []
        try:
            for i, (offset, length) in enumerate(eht._chunk_ranges(padded)):
                handles.append(eht._create_chunk(length, nodes[i % len(nodes)]))
            for handle in handles:
                fds.append(eht._export_fd(handle))
        except BaseException:
            eht._close(fds)
            eht._release(handles)
            raise
    else:
        handles, fds, padded = eht._create_table(nbytes)
    try:
        cpu_view, gpu_view = eht._map_table(eht.ExportedHostTable(padded, ""), nbytes, fds, handles)
    finally:
        eht._close(fds)
        eht._release(handles)
    _keep.append(gpu_view)
    cpu_base, gpu_base = cpu_view.data_ptr(), gpu_view.data_ptr()
    _regions.append((cpu_base, nbytes, (gpu_base - cpu_base) % (1 << 64)))
    sys.stderr.write(f"[offload_vmm3] pid {os.getpid()}: CPU offload tensor {tuple(size)} {dtype} {nbytes / 2**30:.1f} GiB "
                     f"in HIP VMM host memory (NUMA {_NUMA}), CPU {cpu_base:#x} GPU {gpu_base:#x}\n")
    return cpu_view.view(dtype).view(*size)


class _TorchProxy:
    def __init__(self, torch):
        self._torch = torch

    def __getattr__(self, name):
        return getattr(self._torch, name)

    def zeros(self, *size, dtype=None, device=None, pin_memory=False, **kwargs):
        torch = self._torch
        shape = tuple(size[0]) if len(size) == 1 and isinstance(size[0], (tuple, list)) else tuple(size)
        dt = dtype or torch.get_default_dtype()
        nbytes = torch.empty((), dtype=dt).element_size()
        for s in shape:
            nbytes *= s
        if pin_memory and str(device) == "cpu" and not kwargs and nbytes >= _MIN_BYTES:
            return _vmm_zeros(torch, shape, dt)
        return torch.zeros(*size, dtype=dtype, device=device, pin_memory=pin_memory, **kwargs)


def _patch_worker(m):
    import numpy as np

    orig_ptrs = m.compute_sub_block_ptrs
    m.torch = _TorchProxy(m.torch)

    def compute_sub_block_ptrs(block_ids, blocks_per_chunk, output, tensor, skip_count=0):
        orig_ptrs(block_ids, blocks_per_chunk, output, tensor, skip_count=skip_count)
        delta = _delta_for(tensor.data_ptr()) if _regions else None
        if delta:
            out = output.view(np.uint64)
            out += np.uint64(delta)

    m.compute_sub_block_ptrs = compute_sub_block_ptrs
    sys.stderr.write(f"[offload_vmm3] patched {_WORKER} in pid {os.getpid()}\n")


if _ON:
    import importlib.abc

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != _WORKER:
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
                    _patch_worker(module)
                except Exception as e:  # noqa: BLE001
                    sys.stderr.write(f"[offload_vmm3] patch of {fullname} failed: {e!r}\n")

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
