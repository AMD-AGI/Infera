"""MoE combine as an FP8 exchange, also inside CUDA graphs: p_fp8_combine.py for the DECODE leg (11-29, cluster B).

DSV4.1 prefill runs MoE as DP2 AllGather + ReduceScatter (AgRsAll2AllManager). After the experts every rank holds
partial outputs for all tokens of both ranks; the reduce-scatter sends the peer's rows in bf16 (10,240 B/token, 168 MB
per 16k-token step, ~3.2 ms at the single xGMI link's ~53 GB/s) and adds. Here combine_into_output() instead quantizes
the peer's rows to FP8 e4m3 with one fp32 scale per row and 128 columns (5,280 B/token), swaps them with one
ncclSend/ncclRecv pair on the same PyNccl communicator and stream, and writes own + dequant(received) into the output.
scripts/fp8_combine_bench.py (11-28): exchange 1.65 vs 3.18 ms at 16k tokens, relative error of the sum 1.7%.

Decode (a01 profile): RCCL is 27-29 ms of a ~106 ms step, one bf16 all-gather and one bf16 reduce-scatter per MoE layer,
and half of decode's steps replay FULL CUDA graphs. This copy drops p_fp8_combine's "not while capturing" guard: the
token split comes from dp_metadata as Python ints (the stock reduce-scatter reads it the same way during capture, and
DP pads both ranks to the graph's size), the Triton kernels and the PyNccl send/recv pair are capturable, and the
scratch tensors come from the graph pool. Same numerics as p_fp8_combine (relative error of the sum ~1.7%).
Only for 2-rank groups and at least VPD_FP8_COMBINE_G_MIN_TOKENS tokens over both ranks (default 1024; decode steps
carry ~3k). Loaded through fp8_combine_g.pth; does nothing unless VPD_FP8_COMBINE_G=1.
"""

import os
import sys

_ON = os.environ.get("VPD_FP8_COMBINE_G") == "1"
_MIN = int(os.environ.get("VPD_FP8_COMBINE_G_MIN_TOKENS", "1024"))
_TARGET = "vllm.distributed.device_communicators.all2all"
_G = 128
_logged = {"n": 0}


def _kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def quant_kernel(x_ptr, q_ptr, s_ptr, x_stride, q_stride, s_stride, H, G: tl.constexpr, GPB: tl.constexpr):
        row = tl.program_id(0)
        gb = tl.program_id(1)
        g = gb * GPB + tl.arange(0, GPB)
        c = tl.arange(0, G)
        col = g[:, None] * G + c[None, :]
        m = col < H
        x = tl.load(x_ptr + row * x_stride + col, mask=m, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        s = tl.maximum(amax, 1e-12) / 448.0
        q = (x / s[:, None]).to(tl.float8e4nv)
        tl.store(q_ptr + row * q_stride + col, q, mask=m)
        tl.store(s_ptr + row * s_stride + g, s, mask=g * G < H)

    @triton.jit
    def dequant_add_kernel(own_ptr, q_ptr, s_ptr, out_ptr, own_stride, q_stride, s_stride, out_stride, H,
                           G: tl.constexpr, GPB: tl.constexpr):
        row = tl.program_id(0)
        gb = tl.program_id(1)
        g = gb * GPB + tl.arange(0, GPB)
        c = tl.arange(0, G)
        col = g[:, None] * G + c[None, :]
        m = col < H
        s = tl.load(s_ptr + row * s_stride + g, mask=g * G < H, other=0.0)
        q = tl.load(q_ptr + row * q_stride + col, mask=m, other=0.0).to(tl.float32)
        o = tl.load(own_ptr + row * own_stride + col, mask=m, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * out_stride + col, (o + q * s[:, None]).to(out_ptr.dtype.element_ty), mask=m)

    return quant_kernel, dequant_add_kernel


def _patch(m):
    import torch
    import triton

    quant_kernel, dequant_add_kernel = _kernels()
    gpb = 8
    cls = m.AgRsAll2AllManager
    orig = cls.combine_into_output

    def combine_into_output(self, hidden_states, output, is_sequence_parallel=False):
        group = self._get_comm_group(is_sequence_parallel)
        comm = getattr(getattr(group, "device_communicator", None), "pynccl_comm", None)
        if (group.world_size != 2 or comm is None or comm.disabled or hidden_states.dim() != 2
                or hidden_states.shape[1] % _G != 0):
            return orig(self, hidden_states, output, is_sequence_parallel)
        sizes = self._get_sizes(hidden_states.shape[0] // group.world_size, group)
        if sum(sizes) != hidden_states.shape[0] or sum(sizes) < _MIN:
            return orig(self, hidden_states, output, is_sequence_parallel)
        r = group.rank_in_group
        p = 1 - r
        h = hidden_states.shape[1]
        offs = (0, sizes[0])
        own = hidden_states[offs[r]: offs[r] + sizes[r]]
        peer = hidden_states[offs[p]: offs[p] + sizes[p]]
        dev = hidden_states.device
        sq = torch.empty(sizes[p], h, dtype=torch.float8_e4m3fn, device=dev)
        ss = torch.empty(sizes[p], h // _G, dtype=torch.float32, device=dev)
        rq = torch.empty(sizes[r], h, dtype=torch.float8_e4m3fn, device=dev)
        rs = torch.empty(sizes[r], h // _G, dtype=torch.float32, device=dev)
        grid_g = triton.cdiv(h // _G, gpb)
        if sizes[p]:
            quant_kernel[(sizes[p], grid_g)](peer, sq, ss, peer.stride(0), sq.stride(0), ss.stride(0), h, G=_G, GPB=gpb)
        comm.group_start()
        if sizes[p]:
            comm.send(sq, p)
            comm.send(ss, p)
        if sizes[r]:
            comm.recv(rq, p)
            comm.recv(rs, p)
        comm.group_end()
        if sizes[r]:
            dequant_add_kernel[(sizes[r], grid_g)](own, rq, rs, output, own.stride(0), rq.stride(0), rs.stride(0),
                                                   output.stride(0), h, G=_G, GPB=gpb)
        if _logged["n"] < 3:
            _logged["n"] += 1
            sys.stderr.write(f"[fp8_combine_g] pid {os.getpid()} rank {r}: sizes {sizes}, hidden {tuple(hidden_states.shape)} "
                             f"{hidden_states.dtype} -> output {tuple(output.shape)} {output.dtype}\n")
        return output

    cls.combine_into_output = combine_into_output
    sys.stderr.write(f"[fp8_combine_g] patched {_TARGET}.AgRsAll2AllManager in pid {os.getpid()} (min tokens {_MIN})\n")


if _ON:
    import importlib.abc

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != _TARGET:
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
                    _patch(module)
                except Exception as e:  # noqa: BLE001
                    sys.stderr.write(f"[fp8_combine_g] patch of {fullname} failed: {e!r}\n")

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
