"""Prefill MoE chunk pipeline: split each eager MoE layer into K token chunks so chunk k's experts overlap chunk k+1's
all-gather and chunk k-1's reduce-scatter (phase 1 of analysis/dbo-feasibility.zh-CN.md, section 5).

DSV4.1 prefill runs MoE as DP2 AllGather + ReduceScatter (MoEPrepareAndFinalizeNaiveDPEPModular + AgRsAll2AllManager,
FusedMoEKernelModularImpl synchronous path). On a 16k-token eager step the AG (~0.9 ms as MXFP4, p_fp4_dispatch) and RS
(~1.65 ms as FP8, p_fp8_combine) of every layer sit fully exposed between the attention and the expert GEMMs. Here
FusedMoEKernelModularImpl.apply cuts every rank's tokens into K pieces (rank r, chunk k: n_r*(k+1)//K - n_r*k//K rows)
and orders the work with events, no threads:

  comm   : P1 P2 ..PK            RS1        RS2  ..   RSK          (P = the whole prepare(): quant + AG + dequant)
  compute:    [wait P1] E1 [wait P2] E2 ..  EK      [wait RSK] -> return

prepare() and finalize() are the (patched) prepare/finalize methods of the layer's prepare_finalize object, so
p_fp4_dispatch (MXFP4 quant -> AG -> mxfp4_dequant, inside prepare) and p_fp8_combine (FP8 send/recv, inside
combine_into_output) run unchanged, once per chunk. Every prepare() runs entirely on a dedicated comm stream (its quant
and dequant are small elementwise kernels; the dequant must not sit on the compute stream ahead of the previous chunk's
experts). finalize() runs on the compute stream except its collective: the prepare/finalize's _comm_region (the DBO
hook) is redirected to the comm stream, which first waits for the compute stream, and the compute stream does not wait
for the collective until the very end. During each prepare()/finalize() dp_metadata.local_sizes holds the chunk's
per-rank sizes, which AgRsAll2AllManager._get_sizes, p_fp4_dispatch and p_fp8_combine all read; it is restored after.
Every rank issues exactly K prepares and K finalizes (a rank with fewer than K tokens, or none, sends empty chunks), and
all ranks derive K, the sizes and the go/no-go decision from the same dp_metadata, so the collectives always match.

Buffers: the experts' output of each chunk is a fresh tensor (allocate_fused_expert_output / _allocate_combine_input
return torch.empty in chunk mode instead of the shared workspace13 or the symmetric-memory scratch), so chunk k+1's
experts never write memory that RS_k is still reading.

Cross-stream lifetimes (the difference to p_moe_chunk.py): no Tensor.record_stream. p_moe_chunk record_stream'ed
every tensor handed between the streams (the dequantized activations and gathered topk made on the comm stream, the
experts' outputs read by the RS). The caching allocator then defers each such free until an event recorded at free time
has completed, and it only polls those events at later mallocs. In a long-context prefill the CPU enqueues the whole
forward far ahead of the GPU (attention dominates), so ~1 GB per MoE layer (3 x 112 MB activations + 3 x 112 MB outputs
+ FP4/topk) piles up as "freed but pending" blocks; the allocator grows its reserve with fresh hipMallocs until the
device is full (and only then syncs and frees). With KV cache at --gpu-memory-utilization 0.95 the HIP runtime then has
0 MB left for its own allocations (queue scratch for a kernel launch), and the queue aborts with
HSA_STATUS_ERROR_OUT_OF_RESOURCES / hipErrorLaunchOutOfResources (a05-c7-c768, needle 16k: "Available Free mem : 0
MB"). Here every cross-stream tensor is instead kept alive in a Python list until the end of apply(), after the
compute stream has waited for the last RS and the comm stream has waited for the compute stream (end event); dropping
the references then is stream-ordered on both pools (a block made on stream S is only reused by later work on S, which
is ordered after the join), so blocks return to the cache immediately, like the unchunked path's.
Peak memory grows by about one gathered fused_out
(sum of tokens x hidden x 2 B, ~335 MB for a 16k+16k step at hidden 5120), counted by the eager profile run.

Numerics: identical to the unchunked path. MXFP4 dispatch quantizes per token in 1x32 blocks along hidden and FP8
combine per token in 1x128 blocks, so token chunking changes no block; the RS adds own + peer (2 operands, exact
either way). The only way results can change is an experts kernel whose per-token result depends on how many tokens it
gets (tile/split-K choice by M, atomics); scripts/moe_chunk_test.py checks the pipeline bit-exact with a row-wise
stand-in.

Active only when: VPD_P_MOE_CHUNKS >= 2 (unset/0/1 = off), not capturing a CUDA graph, DBO off, prepare_finalize is
MoEPrepareAndFinalizeNaiveDPEPModular (no sequence parallel, no LoRA), AgRsAll2AllManager with a 2-rank group,
expert_map None, apply_router_weight_on_input False, tokens over both ranks >= VPD_P_MOE_CHUNK_MIN_TOKENS (default
4096). VPD_P_MOE_CHUNK_COMM_PRIO: high (default) or normal priority for the comm stream. VPD_P_MOE_CHUNK_BIND_COMM=1 gives
the comm stream its own RCCL communicator (pynccl bind_stream, as DBO does; collective, done on the first chunked
call); by default it shares the group's communicator, which is safe because comm-stream collectives always start after
and end before the compute stream's (event-ordered). VPD_P_MOE_CHUNK_LOG_EVERY (default 1000) MoE calls: one counter
line with torch reserved / max reserved / allocated and hipMemGetInfo free memory. Loaded through p_moe_chunk2.pth;
refuses to patch if p_moe_chunk (v1) is loaded and active in the same process (mount one of the two).
"""

import os
import sys
import threading
from contextlib import contextmanager


def _int_env(name, default):
    try:
        return int(os.environ.get(name, default) or default)
    except ValueError:
        return int(default)


_K = _int_env("VPD_P_MOE_CHUNKS", "0")
_ON = _K >= 2
_MIN = _int_env("VPD_P_MOE_CHUNK_MIN_TOKENS", "4096")
_PRIO = os.environ.get("VPD_P_MOE_CHUNK_COMM_PRIO", "high")
_BIND = os.environ.get("VPD_P_MOE_CHUNK_BIND_COMM") == "1"
_EVERY = _int_env("VPD_P_MOE_CHUNK_LOG_EVERY", "1000")
_NLOG = _int_env("VPD_P_MOE_CHUNK_LOG_FIRST", "3")
_TARGET = "vllm.model_executor.layers.fused_moe.modular_kernel"
_tls = threading.local()
_st = {"naive": None, "agrs": None, "comm": {}, "bound": set(), "chunked": 0, "plain": 0, "logged": 0, "why": {}}


def _comm_stream(device):
    import torch

    s = _st["comm"].get(device.index)
    if s is None:
        lo, hi = torch.cuda.Stream.priority_range()
        prio = hi if _PRIO == "high" else lo
        s = torch.cuda.Stream(device=device, priority=prio)
        _st["comm"][device.index] = s
        sys.stderr.write(f"[p_moe_chunk2] pid {os.getpid()}: comm stream {s.cuda_stream:#x} on {device} priority {prio} "
                         f"(range {lo}..{hi}, GPU_MAX_HW_QUEUES={os.environ.get('GPU_MAX_HW_QUEUES', 'default')})\n")
    return s


def _ensure_naive():
    """Patch MoEPrepareAndFinalizeNaiveDPEPModular's buffer and comm-region hooks (once, at the first apply)."""
    if _st["naive"] is not None:
        return _st["naive"]
    import torch
    from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager
    from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep as nd
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import TopKWeightAndReduceNoOP

    cls = nd.MoEPrepareAndFinalizeNaiveDPEPModular
    orig_alloc_out = cls.allocate_fused_expert_output
    orig_alloc_comb = cls._allocate_combine_input
    orig_region = cls._comm_region

    def allocate_fused_expert_output(self, shape, dtype, device, weight_and_reduce_impl):
        if not getattr(_tls, "chunk", False):
            return orig_alloc_out(self, shape, dtype, device, weight_and_reduce_impl)
        if not isinstance(weight_and_reduce_impl, TopKWeightAndReduceNoOP):
            return None  # workspace13: consumed by the reduce on the compute stream before the next chunk reuses it
        t = torch.empty(shape, dtype=dtype, device=device)
        _tls.keep.append(t)
        return t

    def _allocate_combine_input(self, shape, dtype, device):
        if not getattr(_tls, "chunk", False):
            return orig_alloc_comb(self, shape, dtype, device)
        t = torch.empty(shape, dtype=dtype, device=device)
        _tls.keep.append(t)
        return t

    @contextmanager
    def _comm_region(self):
        comm = getattr(_tls, "comm", None)
        if comm is None:
            with orig_region(self):
                yield
            return
        cur = torch.cuda.current_stream()
        if cur.cuda_stream != comm.cuda_stream:
            ev = torch.cuda.Event()
            ev.record(cur)
            comm.wait_event(ev)
        with torch.cuda.stream(comm):
            yield
        done = torch.cuda.Event()
        done.record(comm)
        _tls.done = done

    cls.allocate_fused_expert_output = allocate_fused_expert_output
    cls._allocate_combine_input = _allocate_combine_input
    cls._comm_region = _comm_region
    _st["naive"] = cls
    _st["orig"] = {"allocate_fused_expert_output": orig_alloc_out, "_allocate_combine_input": orig_alloc_comb,
                   "_comm_region": orig_region}
    _st["agrs"] = AgRsAll2AllManager
    sys.stderr.write(f"[p_moe_chunk2] patched {nd.__name__}.{cls.__name__} buffers/_comm_region in pid {os.getpid()}\n")
    return cls


def _plan(self, hidden_states, expert_map, apply_router_weight_on_input):
    """(group, rank, sizes) if this call is chunked, else a reason string. Every input is identical on all ranks."""
    import torch

    if _K < 2:
        return "k<2"
    if torch.cuda.is_current_stream_capturing():
        return "capturing"
    from vllm.v1.worker.ubatching import dbo_enabled

    if dbo_enabled():
        return "dbo"
    naive = _ensure_naive()
    pf = self.prepare_finalize
    if not isinstance(pf, naive):
        return "prepare_finalize"
    if (pf.is_sequence_parallel or pf._lora_context is not None or getattr(self.fused_experts, "_lora_context", None)
            is not None or pf.supports_async()):
        return "sp/lora/async"
    if expert_map is not None or apply_router_weight_on_input or hidden_states.dim() != 2:
        return "expert_map/router_on_input"
    from vllm.distributed import get_ep_group
    from vllm.forward_context import get_forward_context

    dc = get_ep_group().device_communicator
    mgr = getattr(dc, "all2all_manager", None)
    if not isinstance(mgr, _st["agrs"]):
        return "all2all"
    group = mgr._get_comm_group(False)
    if group.world_size != 2:
        return "world"
    try:
        sizes = get_forward_context().dp_metadata.get_chunk_sizes_across_dp_rank()
    except Exception:  # noqa: BLE001
        return "dp_metadata"
    if sizes is None or len(sizes) != 2 or sizes[group.rank_in_group] != hidden_states.shape[0]:
        return "sizes"
    if sum(sizes) < _MIN:
        return "tokens"
    if any(sum(n * (k + 1) // _K - n * k // _K for n in sizes) == 0 for k in range(_K)):
        return "empty chunk"
    return group, group.rank_in_group, list(sizes)


def _count(chunked, why=None):
    if chunked:
        _st["chunked"] += 1
    else:
        _st["plain"] += 1
        _st["why"][why] = _st["why"].get(why, 0) + 1
    n = _st["chunked"] + _st["plain"]
    if _EVERY > 0 and n % _EVERY == 0:
        import torch

        g = 2 ** 30
        free = torch.cuda.mem_get_info()[0]
        sys.stderr.write(f"[p_moe_chunk2] pid {os.getpid()}: {n} MoE calls, chunked {_st['chunked']}, unchunked "
                         f"{_st['plain']} {_st['why']}; mem reserved {torch.cuda.memory_reserved() / g:.2f} (max "
                         f"{torch.cuda.max_memory_reserved() / g:.2f}) allocated {torch.cuda.memory_allocated() / g:.2f}"
                         f" device free {free / g:.2f} GiB\n")


def _patch(m):
    import torch

    cls = m.FusedMoEKernelModularImpl
    orig_apply = cls.apply
    silu = m.MoEActivation.SILU

    def _chunked(self, plan, hidden_states, w1, w2, topk_ids, topk_weights, activation, global_num_experts,
                 expert_map, apply_router_weight_on_input):
        from vllm.forward_context import get_forward_context

        group, rank, sizes = plan
        K = _K
        bounds = [[n * k // K for k in range(K + 1)] for n in sizes]
        csizes = [[b[k + 1] - b[k] for b in bounds] for k in range(K)]
        mine = bounds[rank]
        dp_md = get_forward_context().dp_metadata
        saved_sizes = dp_md.local_sizes
        pf = self.prepare_finalize
        fe = self.fused_experts
        output = hidden_states.new_empty((*hidden_states.shape[:-1], fe.output_hidden_dim(hidden_states.size(-1))))
        local_num_experts = w1.shape[0]
        if global_num_experts == -1:
            global_num_experts = local_num_experts
        comp = torch.cuda.current_stream()
        comm = _comm_stream(hidden_states.device)
        if _BIND and hidden_states.device.index not in _st["bound"]:
            group.device_communicator.pynccl_comm.bind_stream(comm)
            _st["bound"].add(hidden_states.device.index)
        start = torch.cuda.Event()
        start.record(comp)
        comm.wait_event(start)
        preps = []
        hold = []  # every tensor used on both streams; released only after the end-of-call join (no record_stream)
        done = None
        ok = False
        try:
            with torch.cuda.stream(comm):
                for k in range(K):
                    lo, hi = mine[k], mine[k + 1]
                    dp_md.local_sizes = csizes[k]
                    res = pf.prepare(hidden_states[lo:hi], topk_weights[lo:hi], topk_ids[lo:hi], global_num_experts,
                                     expert_map, apply_router_weight_on_input, fe.quant_config,
                                     defer_input_quant=fe.expects_unquantized_inputs)
                    ev = torch.cuda.Event()
                    ev.record(comm)
                    preps.append((res, ev))
                    hold.append(res)
            for k in range(K):
                (a1q, a1q_scale, meta, ids, wts), ev = preps[k]
                preps[k] = None
                comp.wait_event(ev)
                if ids is None:
                    ids = topk_ids[mine[k]:mine[k + 1]]
                if wts is None:
                    wts = topk_weights[mine[k]:mine[k + 1]]
                _tls.chunk, _tls.keep = True, []
                try:
                    fused_out = self._fused_experts(
                        in_dtype=hidden_states.dtype, a1q=a1q, a1q_scale=a1q_scale, w1=w1, w2=w2, topk_weights=wts,
                        topk_ids=ids, activation=activation, global_num_experts=global_num_experts,
                        local_num_experts=local_num_experts, expert_map=expert_map,
                        apply_router_weight_on_input=apply_router_weight_on_input, expert_tokens_meta=meta,
                        output_alias=None)
                    if isinstance(fused_out, m.UnfinalizedMoEOutput):
                        raise RuntimeError("p_moe_chunk2: experts returned an unfinalized output")
                    hold.append(fused_out)
                    dp_md.local_sizes = csizes[k]
                    _tls.comm, _tls.done = comm, None
                    pf.finalize(output[mine[k]:mine[k + 1]], fused_out, wts, ids, apply_router_weight_on_input,
                                fe.finalize_weight_and_reduce_impl())
                    if _tls.done is None:
                        raise RuntimeError("p_moe_chunk2: finalize issued no collective in _comm_region")
                    done = _tls.done
                    hold.extend(_tls.keep)
                finally:
                    _tls.chunk, _tls.keep, _tls.comm, _tls.done = False, [], None, None
                del a1q, a1q_scale, ids, wts, fused_out
            # Join: the compute stream waits for the last RS (so the experts' outputs and the caller's tensors read on
            # the comm stream are free on the compute stream), the comm stream waits for the compute stream (so the
            # comm-stream-made activations / topk read by the experts are free on the comm stream).
            comp.wait_event(done)
            end = torch.cuda.Event()
            end.record(comp)
            comm.wait_event(end)
            ok = True
        finally:
            dp_md.local_sizes = saved_sizes
            preps = None
            if not ok and hold:
                torch.cuda.synchronize()  # error path: make dropping the references safe without the join
            hold = None
        if _st["logged"] < _NLOG:
            _st["logged"] += 1
            sys.stderr.write(f"[p_moe_chunk2] pid {os.getpid()} rank {rank}: K={K} sizes {sizes} chunks "
                             f"{[[c[r] for c in csizes] for r in range(len(sizes))]} hidden {tuple(hidden_states.shape)} "
                             f"{hidden_states.dtype} comm stream {comm.cuda_stream:#x} prio {comm.priority}\n")
        return output

    def apply(self, hidden_states, w1, w2, topk_ids, topk_weights, activation=silu, global_num_experts=-1,
              expert_map=None, apply_router_weight_on_input=False, shared_experts=None, shared_experts_input=None):
        plan = _plan(self, hidden_states, expert_map, apply_router_weight_on_input)
        if isinstance(plan, str):
            _count(False, plan)
            return orig_apply(self, hidden_states, w1, w2, topk_ids, topk_weights, activation, global_num_experts,
                              expert_map, apply_router_weight_on_input, shared_experts, shared_experts_input)
        # The synchronous (naive) path never runs shared_experts here (they are the runner's, on the aux stream).
        out = _chunked(self, plan, hidden_states, w1, w2, topk_ids, topk_weights, activation, global_num_experts,
                       expert_map, apply_router_weight_on_input)
        _count(True)
        return out

    cls.apply = apply
    sys.stderr.write(f"[p_moe_chunk2] patched {_TARGET}.FusedMoEKernelModularImpl.apply in pid {os.getpid()} (K={_K}, "
                     f"min {_MIN}, comm prio {_PRIO}, bind {int(_BIND)})\n")


_v1 = sys.modules.get("p_moe_chunk")
if _ON and _v1 is not None and getattr(_v1, "_ON", False):
    sys.stderr.write(f"[p_moe_chunk2] pid {os.getpid()}: p_moe_chunk (v1) is active in this process; p_moe_chunk2 "
                     f"stays off (mount only one of them)\n")
    _ON = False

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
                    sys.stderr.write(f"[p_moe_chunk2] patch of {fullname} failed: {e!r}\n")

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
