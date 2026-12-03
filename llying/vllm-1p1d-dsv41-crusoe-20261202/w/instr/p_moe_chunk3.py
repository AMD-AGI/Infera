"""Prefill MoE chunk pipeline v3 (k26): p_moe_chunk2 + two env-gated changes, each measurable on its own.

Base behaviour = instr/p_moe_chunk2.py (read its docstring): FusedMoEKernelModularImpl.apply cuts every rank's tokens
into K chunks; all K prepare()s (quant + all-gather) run on a high-priority comm stream, chunk k's experts on the
compute (main) stream after AG_k, each finalize()'s collective (FP8 combine / reduce-scatter) on the comm stream; fresh
expert-output buffers, cross-stream tensors held in a list until the end-of-call join (no record_stream). Same
conditions (VPD_P_MOE_CHUNK_MIN_TOKENS etc.), same numerics (bit-exact vs unchunked with a row-wise experts op).

1. VPD_P_MOE_SHEXP_WINDOW=1 -- shared experts in the head / tail idle windows of the main stream.
   Stock: MoERunner._forward_impl (moe_runner.py:979-983, vLLM 9c1d45c2) calls SharedExperts.maybe_forward_async
   (shared_experts.py:142-161) before routing, which runs the whole shared-expert MLP on vLLM's aux stream. In the k92
   prefill trace that aux stream (aux_prio, high priority) sits on the same HW queue as p_moe_chunk2's comm stream, so
   the first dispatch (quant + AG1) queues ~0.44 ms behind the shared experts; the main stream idles ~1.0 ms at the head
   of every full-token MoE layer and ~0.65 ms at the tail (RS3) (analysis/p-step-breakdown.zh-CN.md #1).
   Here, when the call will be chunked (same checks as the chunk plan, made from the forward context), the patched
   maybe_forward_async only records (layer, input) and returns True. The chunked apply then runs, on the MAIN stream:
     - stage 1 = the shared MLP's forward up to (not including) down_proj -- for DeepseekV4MLP: [mxfp8 quant +]
       gate_up GEMM + SiLU-and-mul [+ down_proj's MXFP8 input quant] -- right after chunk 1's prepare (AG1) is enqueued
       on the comm stream, i.e. while AG1 is in flight and the main stream would otherwise wait for it;
     - stage 2 = down_proj, right after the last chunk's finalize is issued, i.e. while RS_K runs on the comm stream;
     then stores the result in SharedExperts._output[idx] and records _output_ready_event[idx] on the main stream, so
     the runner's wait() / .output work unchanged and the shared output is added exactly where it is today.
   The split is done without copying the MLP's code: stage 1 calls the layer itself with down_proj.forward temporarily
   replaced by a capture (instance attribute), stage 2 calls down_proj with the captured arguments. Same kernels, same
   inputs, same stream order within the MLP -> bit-identical shared output. Only for layer classes known to end in
   `x, _ = self.down_proj(x); return x` (DeepseekV4MLP, or any module with _vpd_shexp_split = True); a capture that
   does not see exactly one down_proj call returning straight out of forward raises.
   Fallbacks (never a hang or a lost output): the call is not chunked after all (apply's plan says no) -> the recorded
   shared experts are launched the stock way (aux stream) right before the unchunked apply (counter "aux"); apply never
   consumed them (some other code path) -> SharedExperts.wait() launches them the stock way and waits (counter "late").
   A static reason (prepare/finalize type, all2all, world size, LoRA/SP) seen once disables deferral for the process.
2. VPD_P_MOE_CHUNK_SPLIT=27,46,27 -- unequal chunks (percent of the tokens over both ranks, K entries, sum 100).
   Smaller first / last chunks shorten AG1 (head) and RS_K (tail); the middle chunk's AG/RS hide under the experts.
   The aiter a4w4 fused_moe picks its tuned row by get_padded_M(M), M = the chunk's gathered rows (both ranks):
   next power of two below 32768 (dsv41_fp4_tuned_fmoe.csv, 5120/1152/384/top6: 8192 -> block_m 64 rows, ~+10%
   per token; 16384 -> block_m 128 xcd4; 32768 tier -> block_m 128 xcd2). Every chunk must therefore stay in the bucket
   of the equal split's chunk: per call, the target chunk totals are clamped into that bucket's range (8193..16384 at
   16,384 tokens/rank), the sum is repaired on the largest share, per-rank bounds are derived from the cumulative
   totals (rank r: n_r * C_k // total), and the result is verified with aiter's own get_padded_M (local copy if aiter
   cannot be imported); any violation -> equal split for that call (counter). 27/46/27 at 16,384+16,384 = 8846 / 15074
   / 8848 rows, all in the 16384 bucket like the equal 10922-10924 (lowest legal first share 25.003%, highest middle
   share 50%). All ranks derive the bounds from the same dp_metadata, so the collectives always match.
   VPD_P_MOE_CHUNKS (default 3 here) must equal the number of entries, else the split is ignored (logged).

Enable: VPD_P_MOE_CHUNK3=1 (nothing happens without it; P leg only). Shares the knobs VPD_P_MOE_CHUNKS,
VPD_P_MOE_CHUNK_MIN_TOKENS, VPD_P_MOE_CHUNK_COMM_PRIO, VPD_P_MOE_CHUNK_BIND_COMM, VPD_P_MOE_CHUNK_LOG_EVERY /
_LOG_FIRST with p_moe_chunk2. Refuses to load (log line, stays off) when p_moe_chunk2 or p_moe_chunk (v1) is active
in the process -- mount only one of them (VPD_P_MOE_CHUNK3_TEST_COEXIST=1 is for scripts/moe_chunk3_test.py only, which
toggles the modules' _K at run time). Log: one "[p_moe_chunk3] patched ..." line per process, the first
VPD_P_MOE_CHUNK_LOG_FIRST chunked calls (sizes, chunk rows per rank, split mode, shexp), and every
VPD_P_MOE_CHUNK_LOG_EVERY MoE calls a counter line (chunked by split mode, unchunked reasons, shexp window / aux / late,
memory). Test: scripts/moe_chunk3_test.sh. Note: analysis/p-moe-chunk3.zh-CN.md.
Memory: + the shared MLP's activation (16k x 2304, MXFP8 or bf16, 38-75 MB) lives across the routed experts.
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


def _log(msg):
    sys.stderr.write(f"[p_moe_chunk3] {msg}\n")


_ON = os.environ.get("VPD_P_MOE_CHUNK3") == "1"
_K = _int_env("VPD_P_MOE_CHUNKS", "3")
_MIN = _int_env("VPD_P_MOE_CHUNK_MIN_TOKENS", "4096")
_PRIO = os.environ.get("VPD_P_MOE_CHUNK_COMM_PRIO", "high")
_BIND = os.environ.get("VPD_P_MOE_CHUNK_BIND_COMM") == "1"
_EVERY = _int_env("VPD_P_MOE_CHUNK_LOG_EVERY", "1000")
_NLOG = _int_env("VPD_P_MOE_CHUNK_LOG_FIRST", "3")
_WIN = os.environ.get("VPD_P_MOE_SHEXP_WINDOW") == "1"
_COEXIST = os.environ.get("VPD_P_MOE_CHUNK3_TEST_COEXIST") == "1"
_FORCE_PLAIN = None  # test hook: a reason string makes every plan unchunked
_TARGET = "vllm.model_executor.layers.fused_moe.modular_kernel"
_SE_MOD = "vllm.model_executor.layers.fused_moe.runner.shared_experts"
_SPLIT_LAYERS = ("DeepseekV4MLP",)
_STATIC = ("prepare_finalize", "sp/lora/async", "expert_map/router_on_input", "all2all", "world")
_tls = threading.local()
_st = {"naive": None, "agrs": None, "comm": {}, "bound": set(), "chunked": 0, "plain": 0, "logged": 0, "why": {},
       "how": {}, "patched": False, "se_patched": False, "se_orig_async": None, "shexp_win": 0, "shexp_aux": 0,
       "shexp_late": 0, "shexp_static_off": None, "padm": None, "padm_src": None}
_SENT = object()


def _parse_split(raw, k):
    if not raw:
        return None
    try:
        p = [int(v) for v in raw.replace(" ", "").split(",") if v]
    except ValueError:
        _log(f"pid {os.getpid()}: VPD_P_MOE_CHUNK_SPLIT={raw!r} ignored (not integers); equal split")
        return None
    if len(p) != k or any(v <= 0 for v in p) or sum(p) != 100:
        _log(f"pid {os.getpid()}: VPD_P_MOE_CHUNK_SPLIT={raw!r} ignored (need {k} positive percents summing to 100, "
             f"K=VPD_P_MOE_CHUNKS={k}); equal split")
        return None
    return p


_SPLIT = _parse_split(os.environ.get("VPD_P_MOE_CHUNK_SPLIT", ""), _K) if _ON else None
if _K < 2:
    _ON = False


# ---------------------------------------------------------------------------------------------------------------------
# chunk bounds (equal or unequal, aiter bucket-preserving)

def _pad_m_local(m):
    """aiter.fused_moe.get_padded_M (0.1.28/0.1.29): next power of two below 32768, then the 32768 / 131072 tiers."""
    if m < 32768:
        return 1 if m <= 1 else 1 << (m - 1).bit_length()
    return 131072 if m >= 131072 else 32768


def _pad_m(m):
    f = _st["padm"]
    if f is None:
        try:
            from aiter.fused_moe import get_padded_M as f

            _st["padm_src"] = "aiter"
            if any(f(v) != _pad_m_local(v) for v in (1, 513, 4096, 4097, 8192, 8193, 16384, 16385, 32767, 32768,
                                                     65536, 131071, 131072)):
                _log(f"pid {os.getpid()}: aiter get_padded_M differs from the local copy; bucket ranges may be off "
                     f"(results are still verified with aiter's function)")
        except Exception:  # noqa: BLE001
            f = _pad_m_local
            _st["padm_src"] = "local"
        _st["padm"] = f
    return f(m)


def _bucket_range(b):
    """Rows M with get_padded_M(M) == b (for the local rule; the result is re-verified with the real function)."""
    if b < 32768:
        return (b // 2 + 1 if b > 1 else 0), b
    if b == 32768:
        return 32768, 131071
    return 131072, 1 << 62


def _bounds(sizes, K, split):
    """(bounds per rank [[0, .., n_r]], how). Same inputs on every rank -> same result on every rank."""
    equal = [[n * k // K for k in range(K + 1)] for n in sizes]
    if not split or len(split) != K:
        return equal, "equal"
    tot = sum(sizes)
    eq_tot = [sum(b[k + 1] - b[k] for b in equal) for k in range(K)]
    cum = [0]
    for p in split:
        cum.append(cum[-1] + p)
    want = [tot * cum[k + 1] // 100 - tot * cum[k] // 100 for k in range(K)]
    # Per-rank floor rounding moves a chunk total by < R rows, so aim R rows inside the bucket's range.
    R = len(sizes)
    rng = []
    for t in eq_tot:
        lo, hi = _bucket_range(_pad_m(t))
        rng.append((lo + R, hi - R) if hi - lo > 2 * R else (lo, hi))
    tgt = [min(max(t, lo), hi) for t, (lo, hi) in zip(want, rng)]
    clamped = tgt != want
    diff = tot - sum(tgt)
    while diff:  # spread what the clamping moved evenly over the chunks that still have room
        free = [k for k in range(K) if (tgt[k] < rng[k][1] if diff > 0 else tgt[k] > rng[k][0])]
        if not free:
            break
        share = diff // len(free) if diff > 0 else -((-diff) // len(free))
        share = share or (1 if diff > 0 else -1)
        for k in free:
            lo, hi = rng[k]
            step = min(share, hi - tgt[k], diff) if diff > 0 else max(share, lo - tgt[k], diff)
            tgt[k] += step
            diff -= step
            if not diff:
                break
    if diff:
        return equal, "equal:range"
    c = [0]
    for t in tgt:
        c.append(c[-1] + t)
    bounds = [[n * c[k] // tot for k in range(K + 1)] for n in sizes]
    totals = [sum(b[k + 1] - b[k] for b in bounds) for k in range(K)]
    if any(t == 0 for t in totals) or any(_pad_m(t) != _pad_m(e) for t, e in zip(totals, eq_tot)):
        return equal, "equal:bucket"
    return bounds, ("clamped" if clamped else "split")


# ---------------------------------------------------------------------------------------------------------------------
# shared experts: deferral + two-stage split

def _split_ok(layer):
    ok = getattr(layer, "_vpd_shexp_split", None)
    if ok is None:
        ok = type(layer).__name__ in _SPLIT_LAYERS and hasattr(getattr(layer, "down_proj", None), "forward")
        try:
            object.__setattr__(layer, "_vpd_shexp_split", bool(ok))
        except Exception:  # noqa: BLE001
            pass
    return bool(ok)


def _stage1(layer, x):
    """Run layer(x) up to its down_proj call; return the captured down_proj arguments."""
    dp = layer.down_proj
    box = []

    def capture(*a, **kw):
        box.append((a, kw))
        return _SENT, None

    dp.forward = capture
    try:
        r = layer(x)
    finally:
        del dp.forward
    if len(box) != 1 or r is not _SENT:
        raise RuntimeError(f"p_moe_chunk3: {type(layer).__name__}.forward is not '... x, _ = self.down_proj(x); "
                           f"return x' (down_proj calls {len(box)}); unset VPD_P_MOE_SHEXP_WINDOW")
    return box[0]


def _stage2(layer, args):
    a, kw = args
    out = layer.down_proj(*a, **kw)
    return out[0] if isinstance(out, tuple) else out


def _sizes_now():
    from vllm.forward_context import get_forward_context

    md = get_forward_context().dp_metadata
    if md is None:
        return None
    if md.local_sizes is not None:
        return list(md.local_sizes)
    return [int(v) for v in md.num_tokens_across_dp_cpu.tolist()]


def _defer_why(se, x):
    """None if the shared experts of this call should wait for the chunked apply, else a reason."""
    if not (_st["patched"] and _WIN and _K >= 2) or _FORCE_PLAIN == "no-defer":
        return "off"
    if _st["shexp_static_off"] is not None:
        return "static"
    if getattr(se, "enable_dbo", False) or x is None or x.dim() != 2:
        return "dbo/shape"
    import torch

    if torch.cuda.is_current_stream_capturing():
        return "capturing"
    from vllm.v1.worker.ubatching import dbo_enabled

    if dbo_enabled():
        return "dbo"
    if not _split_ok(se._layer):
        return "layer"
    try:
        sizes = _sizes_now()
    except Exception:  # noqa: BLE001
        return "dp_metadata"
    if not sizes or len(sizes) != 2 or sum(sizes) < _MIN:
        return "tokens"
    return None


def _take_pending(shared_experts):
    p = getattr(_tls, "pending", None)
    if p is None or (shared_experts is not None and p[0] is not shared_experts):
        return None
    _tls.pending = None
    return p


def _launch_stock(p):
    """Run recorded shared experts the stock way (aux stream if the order says so, else inline)."""
    se, x, idx = p
    if not _st["se_orig_async"](se, x):
        se._output[idx] = se._layer(x)


def _patch_shared_experts(mod):
    cls = mod.SharedExperts
    multi = mod.SharedExpertsOrder.MULTI_STREAM_OVERLAPPED
    orig_async = cls.maybe_forward_async
    orig_wait = cls.wait

    def maybe_forward_async(self, shared_experts_input):
        if _defer_why(self, shared_experts_input) is not None:
            return orig_async(self, shared_experts_input)
        if self._determine_shared_experts_order(shared_experts_input) != multi:
            return orig_async(self, shared_experts_input)
        stale = getattr(_tls, "pending", None)
        if stale is not None:  # never happens in the runner's order; keep it correct anyway
            _tls.pending = None
            _st["shexp_late"] += 1
            _launch_stock(stale)
        idx = self._output_idx
        assert self._output[idx] is None
        _tls.pending = (self, shared_experts_input, idx)
        return True

    def wait(self):
        p = getattr(_tls, "pending", None)
        if p is not None and p[0] is self:
            _tls.pending = None
            _st["shexp_late"] += 1
            if not _st["se_orig_async"](self, p[1]):
                self._output[p[2]] = self._layer(p[1])
                return
        return orig_wait(self)

    cls.maybe_forward_async = maybe_forward_async
    cls.wait = wait
    _st["se_orig_async"] = orig_async
    _st["se_patched"] = True


# ---------------------------------------------------------------------------------------------------------------------
# chunk pipeline (p_moe_chunk2 + bounds + shared-expert windows)

def _comm_stream(device):
    import torch

    s = _st["comm"].get(device.index)
    if s is None:
        lo, hi = torch.cuda.Stream.priority_range()
        prio = hi if _PRIO == "high" else lo
        s = torch.cuda.Stream(device=device, priority=prio)
        _st["comm"][device.index] = s
        _log(f"pid {os.getpid()}: comm stream {s.cuda_stream:#x} on {device} priority {prio} (range {lo}..{hi}, "
             f"GPU_MAX_HW_QUEUES={os.environ.get('GPU_MAX_HW_QUEUES', 'default')})")
    return s


def _ensure_naive():
    """Hook MoEPrepareAndFinalizeNaiveDPEPModular's buffer and comm-region methods (once, at the first apply)."""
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
            return None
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
    _st["agrs"] = AgRsAll2AllManager
    return cls


def _plan(self, hidden_states, expert_map, apply_router_weight_on_input):
    """(group, rank, sizes, bounds, how) if this call is chunked, else a reason string. Same on all ranks."""
    import torch

    if _K < 2:
        return "k<2"
    if _FORCE_PLAIN and _FORCE_PLAIN != "no-defer":
        return _FORCE_PLAIN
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
    bounds, how = _bounds(list(sizes), _K, _SPLIT)
    if any(sum(b[k + 1] - b[k] for b in bounds) == 0 for k in range(_K)):
        return "empty chunk"
    return group, group.rank_in_group, list(sizes), bounds, how


def _count(chunked, why=None, how=None, shexp=False):
    if chunked:
        _st["chunked"] += 1
        _st["how"][how] = _st["how"].get(how, 0) + 1
        if shexp:
            _st["shexp_win"] += 1
    else:
        _st["plain"] += 1
        _st["why"][why] = _st["why"].get(why, 0) + 1
    n = _st["chunked"] + _st["plain"]
    if _EVERY > 0 and n % _EVERY == 0:
        import torch

        g = 2 ** 30
        free = torch.cuda.mem_get_info()[0]
        _log(f"pid {os.getpid()}: {n} MoE calls, chunked {_st['chunked']} {_st['how']}, unchunked {_st['plain']} "
             f"{_st['why']}; shexp window {_st['shexp_win']} aux-fallback {_st['shexp_aux']} late {_st['shexp_late']}"
             f"{' static-off ' + str(_st['shexp_static_off']) if _st['shexp_static_off'] else ''}; mem reserved "
             f"{torch.cuda.memory_reserved() / g:.2f} (max {torch.cuda.max_memory_reserved() / g:.2f}) allocated "
             f"{torch.cuda.memory_allocated() / g:.2f} device free {free / g:.2f} GiB")


def _patch(m):
    import torch

    for name in ("p_moe_chunk2", "p_moe_chunk"):
        other = sys.modules.get(name)
        if other is not None and getattr(other, "_ON", False) and not _COEXIST:
            _log(f"pid {os.getpid()}: {name} is active in this process; p_moe_chunk3 stays off (mount only one)")
            return
    cls = m.FusedMoEKernelModularImpl
    orig_apply = cls.apply
    silu = m.MoEActivation.SILU

    def _chunked(self, plan, hidden_states, w1, w2, topk_ids, topk_weights, activation, global_num_experts,
                 expert_map, apply_router_weight_on_input, shex):
        from vllm.forward_context import get_forward_context

        group, rank, sizes, bounds, how = plan
        K = len(bounds[0]) - 1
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
        box = None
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
                    if k == 0 and shex is not None:
                        # head window: shared gate_up (+ act) on the main stream while AG1 is in flight
                        dp_md.local_sizes = saved_sizes
                        with torch.cuda.stream(comp):
                            box = _stage1(shex[0]._layer, shex[1])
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
                        raise RuntimeError("p_moe_chunk3: experts returned an unfinalized output")
                    hold.append(fused_out)
                    dp_md.local_sizes = csizes[k]
                    _tls.comm, _tls.done = comm, None
                    pf.finalize(output[mine[k]:mine[k + 1]], fused_out, wts, ids, apply_router_weight_on_input,
                                fe.finalize_weight_and_reduce_impl())
                    if _tls.done is None:
                        raise RuntimeError("p_moe_chunk3: finalize issued no collective in _comm_region")
                    done = _tls.done
                    hold.extend(_tls.keep)
                finally:
                    _tls.chunk, _tls.keep, _tls.comm, _tls.done = False, [], None, None
                del a1q, a1q_scale, ids, wts, fused_out
            if shex is not None:
                # tail window: shared down_proj on the main stream while the last chunk's combine (RS_K) runs
                se, _, idx = shex
                dp_md.local_sizes = saved_sizes
                se._output[idx] = _stage2(se._layer, box)
                box = None
                se._output_ready_event[idx].record(comp)
            # Join: compute waits for the last RS, comm waits for compute (see p_moe_chunk2).
            comp.wait_event(done)
            end = torch.cuda.Event()
            end.record(comp)
            comm.wait_event(end)
            ok = True
        finally:
            dp_md.local_sizes = saved_sizes
            preps = None
            box = None
            if not ok and hold:
                torch.cuda.synchronize()  # error path: make dropping the references safe without the join
            hold = None
        if _st["logged"] < _NLOG:
            _st["logged"] += 1
            _log(f"pid {os.getpid()} rank {rank}: K={K} sizes {sizes} split {how} chunks "
                 f"{[[c[r] for c in csizes] for r in range(len(sizes))]} totals {[sum(c) for c in csizes]} "
                 f"padded_M {[_pad_m(sum(c)) for c in csizes]} ({_st['padm_src'] or 'n/a'}) shexp "
                 f"{'window' if shex is not None else 'stock'} hidden {tuple(hidden_states.shape)} "
                 f"{hidden_states.dtype} comm stream {comm.cuda_stream:#x} prio {comm.priority}")
        return output

    def apply(self, hidden_states, w1, w2, topk_ids, topk_weights, activation=silu, global_num_experts=-1,
              expert_map=None, apply_router_weight_on_input=False, shared_experts=None, shared_experts_input=None):
        plan = _plan(self, hidden_states, expert_map, apply_router_weight_on_input)
        shex = _take_pending(shared_experts)
        if isinstance(plan, str):
            if shex is not None:
                if plan in _STATIC and _st["shexp_static_off"] is None:
                    _st["shexp_static_off"] = plan
                    _log(f"pid {os.getpid()}: shared-expert window off for this process (unchunked: {plan})")
                _st["shexp_aux"] += 1
                _launch_stock(shex)
            _count(False, plan)
            return orig_apply(self, hidden_states, w1, w2, topk_ids, topk_weights, activation, global_num_experts,
                              expert_map, apply_router_weight_on_input, shared_experts, shared_experts_input)
        out = _chunked(self, plan, hidden_states, w1, w2, topk_ids, topk_weights, activation, global_num_experts,
                       expert_map, apply_router_weight_on_input, shex)
        _count(True, how=plan[4], shexp=shex is not None)
        return out

    cls.apply = apply
    se_note = "off"
    if _WIN:
        try:
            import importlib

            _patch_shared_experts(importlib.import_module(_SE_MOD))
            se_note = "SharedExperts.maybe_forward_async/wait"
        except Exception as e:  # noqa: BLE001
            se_note = f"FAILED {e!r}"
    _st["patched"] = True
    _log(f"patched {_TARGET}.FusedMoEKernelModularImpl.apply in pid {os.getpid()} (K={_K}, split "
         f"{','.join(map(str, _SPLIT)) if _SPLIT else 'equal'}, shexp window {se_note}, min {_MIN}, comm prio "
         f"{_PRIO}, bind {int(_BIND)}{', TEST coexist' if _COEXIST else ''})")


for _name in ("p_moe_chunk2", "p_moe_chunk"):
    _other = sys.modules.get(_name)
    if _ON and not _COEXIST and _other is not None and getattr(_other, "_ON", False):
        _log(f"pid {os.getpid()}: {_name} is active in this process; p_moe_chunk3 stays off (mount only one of them)")
        _ON = False

if _ON:
    import importlib.abc

    _find_guard = threading.local()

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != _TARGET or getattr(_find_guard, "on", False):
                return None
            # p_moe_chunk(2)'s finders ask every finder without a re-entry guard: skipping them avoids A->B->A
            # recursion (only reachable in the test's coexist mode, where p_moe_chunk2 is imported after this module
            # so its finder runs first and wraps the spec this one returns).
            _find_guard.on = True
            try:
                for finder in sys.meta_path:
                    if (finder is self or not hasattr(finder, "find_spec")
                            or type(finder).__module__ in ("p_moe_chunk", "p_moe_chunk2")):
                        continue
                    spec = finder.find_spec(fullname, path, target)
                    if spec is not None:
                        break
                else:
                    return None
            finally:
                _find_guard.on = False
            loader = spec.loader
            orig_exec_module = loader.exec_module

            def exec_module(module):
                orig_exec_module(module)
                try:
                    _patch(module)
                except Exception as e:  # noqa: BLE001
                    _log(f"patch of {fullname} failed: {e!r}")

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())
