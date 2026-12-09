"""Decode DEP (EP + MoRI EPv1) on aiter a4w4 experts: MXFP4 dispatch and/or zero-copy (P2P read) combine (12-08,
crusoe; analysis/d-mori-fp4.zh-CN.md). Two independently gated features, both no-ops unless their env var is 1.

Why. k61 (DP2 + EP2, --all2all-backend mori, VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1) spends 14.9 ms/step in MoRI:
EpDispatchIntraNodeKernel_bf16 6.8 ms + EpCombineIntraNodeKernel_bf16_nop2p 8.1 ms.
  1. Dispatch is BF16. all2all_utils.py:364 turns FP4 dispatch on only for quant_config.use_mxfp4_w4a4; the DSV4 a4w4
     experts carry a w4a16 quant config (a1 dtype None) and quantize to MXFP4 inside aiter (rocm_aiter_moe.py:332-356
     q_dtype_a=fp4x2), so MoRI moves 2 bytes/element instead of 0.5 + 1/32.
  2. Combine runs the PUSH kernel (_nop2p): mori EpDispatchCombineConfig.use_external_inp_buf defaults True
     (mori/ops/dispatch_combine.py:294) and vLLM never sets it (all2all.py:1058-1074); combine() picks _nop2p for
     IntraNode when it is True and _p2p (zero-copy PULL) when it is False (dispatch_combine.py:1503-1507, 1715-1741).

VPD_D_MORI_FP4_DISPATCH=1. For every layer with moe.use_mori_epv1_kernels and moe.use_mxfp4_w4a4_dsv4 (w4a16 quant
config, dynamic activations, SiLU, bf16 in, hidden % 32 == 0) maybe_make_prepare_finalize (all2all_utils) builds the
MoRI handle exactly like its own use_fp4_dispatch branch (all2all_utils.py:372-378: quant_dtype float4_e2m1fn_x2,
scale_dim hidden/32, scale_type_size 1, token_hidden_size = unpacked hidden) and a MoriPrepareAndFinalize with
use_fp4_dispatch=True. Its prepare() quantizes with get_hip_quant(per_1x32)(a1, shuffle=False) (mori.py:98-105) =
aiter per_1x32_mx_quant_hip (aiter/ops/quant.py:368-380, 512) and dispatches packed fp4 + e8m0. That is the SAME
quantizer the experts run today: AiterExperts.expects_unquantized_inputs is False under MoRI (rocm_aiter_moe.py:501-507),
so stock aiter receives bf16 rows and quantizes them in fused_moe_2stages via fused_dynamic_mxfp4_quant_moe_sort
(aiter/fused_moe.py:5617-5628), which for stage 1 at M = MoRI's receive capacity (world * max_num_batched_tokens, 8192
in k61) > 8*256/topk takes the split path per_1x32_mx_quant_hip + mxfp4_moe_sort_hip (aiter/ops/quant.py:1212-1250).
With fp4 input + scales aiter takes "already quantized ... (e.g., from FP4 dispatch)" (fused_moe.py:5605-5616): scale
sort only. The quantization is row-local, so the bytes the GEMM sees are identical; only the place changes.
Experts side: the modular kernel sizes K from a1q.size(-1) = hidden/2, and AiterExperts.workspace_shapes doubles the
output width only for use_mxfp4_w4a4 (rocm_aiter_moe.py:572-576) -> patched to also double it for layers this module
switched (flag _vpd_mori_fp4 on the FusedMoEConfig object, shared by prepare/finalize and experts, oracle/base.py:296-
330). rocm_aiter_fused_experts already handles fp4x2 hidden_states (rocm_aiter_moe.py:401-405, hidden pad from 2*K).

VPD_D_MORI_P2P=1. Every MoriPrepareAndFinalize (fp4 or bf16 dispatch, IntraNode kernel type only) becomes the
subclass below: allocate_fused_expert_output() hands the experts the handle's registered combine input buffer
(get_registered_combine_input_buffer, dispatch_combine.py:1092; the IntraNode combineInp symmetric buffer,
MaxNumTokensToRecv x MaxXferBytesPerToken >= capacity x hidden x 2 bytes, mori dispatch_combine.cpp:315-336), exactly as
vLLM's MORI EPv2 does with combine_in_view() (mori_epv2.py:78-96). aiter's result lands in it through the write-back
copy _write_moe_output already does today into the workspace (rocm_aiter_moe.py:304-317; a slice view keeps it a copy,
not set_). That stock copy moves ALL capacity rows (world x max_num_batched_tokens = 8192 x 10 KiB = 84 MB per layer in
k61) although only the received rows are valid; on p2p layers it is replaced by a Triton copy of the first
expert_num_tokens rows (count read on the device; VPD_D_MORI_P2P_COPY=full restores the stock copy). finalize() calls combine(..., use_external_inp_buf=0) -> EpCombineIntraNodeKernel_bf16_p2p with
useExternalInpBuffer=false: no staging copy, peers read our rows in place after the cross-device barrier
(mori intranode.hpp:326-345, 498-503, 540-560). The per-call override (launch.cpp:533-535) is used instead of the
config field so that a layer whose output could not be aliased (shape/dtype mismatch, declined -> logged) keeps the
stock PUSH combine; behaviour is otherwise what use_external_inp_buf=False in the config gives.
Reuse safety: our rows are overwritten only by the next experts call on this handle, which runs after this rank's next
dispatch on the handle, whose kernel waits for every peer's dispatch signal (intranode.hpp:233-256), i.e. after every
peer finished the combine that read them.

Capture-safe (static shapes, no host sync, cached buffer view). Counters are Python-side (graph replays do not run
Python: with FULL graphs they count capture/eager calls only). Log: "[d_mori_fp4] pid N: patched ..." once, one line per
switched/declined layer (first VPD_D_MORI_FP4_LOG_N), counters at 1/100/10^4/10^6 calls and at exit.
Loaded through d_mori_fp4.pth (EXTRA_INSTR d_mori_fp4). Test: scripts/d_mori_fp4_test.py (torchrun, 2 GPUs).
"""

import collections
import inspect
import os
import sys
import threading

_FP4_ENV = os.environ.get("VPD_D_MORI_FP4_DISPATCH") == "1"
_P2P_ENV = os.environ.get("VPD_D_MORI_P2P") == "1"
_LOG_N = int(os.environ.get("VPD_D_MORI_FP4_LOG_N", "4"))
_COPY = os.environ.get("VPD_D_MORI_P2P_COPY", "bounded")  # how expert output lands in the registered buffer
_TARGET = "vllm.model_executor.layers.fused_moe.all2all_utils"
# Runtime switches read when a prepare/finalize is BUILT (the unit test flips them to build stock and patched kernels
# in one process). Calls of an already built object never consult them.
STATE = {"fp4": _FP4_ENV, "p2p": _P2P_ENV}
C = collections.Counter()
_logged = collections.Counter()
_find_guard = threading.local()
_st = {"patched": False, "experts_patched": False, "p2p_experts_patched": False, "sub": None, "bcopy": None}
_P2P_PTRS = set()  # data_ptr of every registered combine buffer handed to experts (p2p layers)
_tls_cnt = threading.local()


def _log(msg):
    sys.stderr.write(f"[d_mori_fp4] pid {os.getpid()}: {msg}\n")
    sys.stderr.flush()


def _log_n(key, msg):
    _logged[key] += 1
    if _logged[key] <= _LOG_N:
        _log(msg)


def _counters(where):
    _log(f"counters ({where}): fp4 prepare {C['fp4_prepare']} (empty {C['fp4_empty']}), bf16 prepare "
         f"{C['bf16_prepare']}, p2p combine {C['p2p']}, push combine on a p2p layer {C['p2p_fallback']}, bounded "
         f"copies {C['bcopy']}; layers switched fp4 {C['layer_fp4']} p2p {C['layer_p2p']}, declined fp4 {C['layer_fp4_no']} p2p {C['layer_p2p_no']}")


def _count(key):
    C[key] += 1
    n = C["fp4_prepare"] + C["bf16_prepare"]
    if key in ("fp4_prepare", "bf16_prepare") and n in (1, 100, 10000, 1000000):
        _counters(f"{n} prepare calls")


# ---------------------------------------------------------------- eligibility


def fp4_reject(moe, quant_config, use_monolithic=False):
    """None if this layer gets MXFP4 dispatch, else the reason (static config only: same answer on every rank)."""
    import torch

    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    if not getattr(moe, "use_mori_epv1_kernels", False):
        return "not MoRI EPv1"
    if not getattr(moe, "use_mxfp4_w4a4_dsv4", False):
        return "not use_mxfp4_w4a4_dsv4 (VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4 off or not deepseek_v41)"
    if quant_config is None:
        return "no quant config"
    if quant_config.use_mxfp4_w4a4:
        return "already w4a4 (stock FP4 dispatch)"
    if not quant_config.use_mxfp4_w4a16:
        return "not mxfp4 w4a16"
    if quant_config.a1_scale is not None:
        return "static a1 scale"
    if use_monolithic:
        return "monolithic experts"
    if moe.in_dtype != torch.bfloat16:
        return f"in_dtype {moe.in_dtype}"
    if moe.activation != MoEActivation.SILU:
        return f"activation {moe.activation}"
    if moe.hidden_dim % 64 != 0:
        return f"hidden {moe.hidden_dim} % 64"
    if moe.num_experts % moe.moe_parallel_config.ep_size != 0:
        return "experts do not split evenly"
    return None


# ---------------------------------------------------------------- prepare/finalize subclass


def _subclass():
    if _st["sub"] is not None:
        return _st["sub"]
    import torch

    from aiter import QuantType, get_hip_quant

    from vllm.model_executor.layers.fused_moe import modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.prepare_finalize.mori import MoriPrepareAndFinalize
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import TopKWeightAndReduceNoOP

    quant = get_hip_quant(QuantType.per_1x32)  # aiter per_1x32_mx_quant_hip, what stock mori.py:104 calls

    fp4, e8m0 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu

    class MoriFp4P2PPrepareAndFinalize(MoriPrepareAndFinalize):
        """MoriPrepareAndFinalize + empty-batch-safe FP4 prepare + optional zero-copy combine."""

        _vpd_p2p = False

        def _vpd_combine_buf(self, dtype, hidden):
            cache = self.__dict__.setdefault("_vpd_bufs", {})
            key = (dtype, hidden)
            if key not in cache:
                buf, why = None, ""
                try:
                    raw = self.mori_op.get_registered_combine_input_buffer(dtype, hidden_dim=hidden)
                    nbytes = raw.numel() * raw.element_size()
                    rows = nbytes // (hidden * torch.empty((), dtype=dtype).element_size())
                    cap = self.mori_op.max_num_tokens_to_recv()
                    if not raw.is_contiguous():
                        why = f"registered buffer not contiguous {tuple(raw.shape)}"
                    elif rows < cap:
                        why = f"registered buffer {tuple(raw.shape)} {raw.dtype} holds {rows} rows < capacity {cap}"
                    else:
                        buf = raw.reshape(-1)[: rows * hidden].view(rows, hidden)
                        _P2P_PTRS.add(buf.data_ptr())
                        why = (f"registered combine input {tuple(raw.shape)} -> view ({rows}, {hidden}) {dtype} at "
                               f"0x{buf.data_ptr():x}, capacity {cap}")
                except Exception as e:  # noqa: BLE001
                    why = f"get_registered_combine_input_buffer failed: {e!r}"
                cache[key] = buf
                _log_n("buf", f"p2p combine buffer: {why}")
            return cache[key]

        def allocate_fused_expert_output(self, shape, dtype, device, weight_and_reduce_impl):
            if not self._vpd_p2p:
                return super().allocate_fused_expert_output(shape, dtype, device, weight_and_reduce_impl)
            why = None
            if not isinstance(weight_and_reduce_impl, TopKWeightAndReduceNoOP):
                why = f"experts reduce with {type(weight_and_reduce_impl).__name__}"
            elif len(shape) != 2:
                why = f"shape {shape}"
            else:
                buf = self._vpd_combine_buf(dtype, shape[1])
                if buf is None:
                    why = "no registered buffer"
                elif buf.device != torch.device(device):
                    why = f"device {buf.device} != {device}"
                elif shape[0] > buf.shape[0]:
                    why = f"{shape[0]} rows > {buf.shape[0]}"
            if why is not None:
                _log_n(("decl", why), f"p2p: experts output not aliased ({why}); this layer keeps the PUSH combine")
                return None
            # a slice is a view (_base set): aiter's _write_moe_output copies into it instead of set_()-ing it away
            return buf[: shape[0]]

        def prepare(self, a1, topk_weights, topk_ids, num_experts, expert_map, apply_router_weight_on_input,
                    quant_config, defer_input_quant=False):
            if not (self.use_fp4_dispatch and not defer_input_quant):
                _count("bf16_prepare")
                return super().prepare(a1, topk_weights, topk_ids, num_experts, expert_map,
                                       apply_router_weight_on_input, quant_config, defer_input_quant)
            assert not apply_router_weight_on_input, "mori does not support apply_router_weight_on_input=True now."
            n, h = a1.shape
            if n == 0:
                q = torch.empty((0, h // 2), dtype=fp4, device=a1.device)
                scale = torch.empty((0, h // 32), dtype=e8m0, device=a1.device)
                _count("fp4_empty")
            else:
                # == stock mori.py:98-105 == what aiter's fused_moe_2stages runs on the received bf16 rows today
                q, scale = quant(a1, shuffle=False)
            _count("fp4_prepare")
            self._dispatch_topk_ids = topk_ids
            out, w, s, ids, recv = self.mori_op.dispatch(q, topk_weights, scale, topk_ids)
            if _logged["prep"] < _LOG_N:
                _log_n("prep", f"fp4 dispatch: a1 {tuple(a1.shape)} {a1.dtype} -> {tuple(q.shape)} {q.dtype} + scale "
                               f"{tuple(scale.shape)} {scale.dtype}; received {tuple(out.shape)} {out.dtype}, scale "
                               f"{None if s is None else (tuple(s.shape), s.dtype)}, capturing "
                               f"{torch.cuda.is_current_stream_capturing()}")
            return out, s, mk.ExpertTokensMetadata(expert_num_tokens=recv, expert_num_tokens_cpu=None), ids, w

        def finalize(self, output, fused_expert_output, topk_weights, topk_ids, apply_router_weight_on_input,
                     weight_and_reduce_impl):
            if self._vpd_p2p:
                buf = self.__dict__.get("_vpd_bufs", {}).get((fused_expert_output.dtype, fused_expert_output.shape[-1]))
                if (buf is not None and fused_expert_output.dim() == 2
                        and fused_expert_output.data_ptr() == buf.data_ptr() and fused_expert_output.is_contiguous()):
                    assert self._dispatch_topk_ids is not None, "finalize() called before prepare()"
                    result = self.mori_op.combine(fused_expert_output, None, self._dispatch_topk_ids,
                                                  use_external_inp_buf=0)[0]
                    output.copy_(result[: output.shape[0]])
                    C["p2p"] += 1
                    return
                C["p2p_fallback"] += 1
            super().finalize(output, fused_expert_output, topk_weights, topk_ids, apply_router_weight_on_input,
                             weight_and_reduce_impl)

    _st["sub"] = MoriFp4P2PPrepareAndFinalize
    return MoriFp4P2PPrepareAndFinalize


def _p2p_reject(pf):
    try:
        import mori

        kt = pf.mori_op.config.kernel_type
        if kt.value != mori.ops.EpDispatchCombineKernelType.IntraNode.value:
            return f"kernel type {kt} (zero-copy combine implemented for IntraNode only)"
        if str(getattr(pf.mori_op.config, "quant_type", "none")).strip().lower() != "none":
            return f"combine quant_type {pf.mori_op.config.quant_type}"
        if not hasattr(pf.mori_op, "get_registered_combine_input_buffer"):
            return "mori op has no get_registered_combine_input_buffer"
        if "use_external_inp_buf" not in inspect.signature(pf.mori_op.combine).parameters:
            return "mori combine() has no use_external_inp_buf argument"
    except Exception as e:  # noqa: BLE001
        return repr(e)
    return None


# ---------------------------------------------------------------- experts


def _patch_experts():
    if _st["experts_patched"]:
        return
    from vllm.model_executor.layers.fused_moe.experts import rocm_aiter_moe as ram

    cls = ram.AiterExperts
    orig = cls.workspace_shapes

    def workspace_shapes(self, M, N, K, *args, **kwargs):
        ws1, ws2, out = orig(self, M, N, K, *args, **kwargs)
        if getattr(self.moe_config, "_vpd_mori_fp4", False) and not self.quant_config.use_mxfp4_w4a4:
            # K = a1q.size(-1) = hidden/2 for the packed fp4 we dispatch (stock does this for use_mxfp4_w4a4 only)
            out = (M, 2 * K)
        return ws1, ws2, out

    cls.workspace_shapes = workspace_shapes
    _st["experts_patched"] = True
    _log(f"patched {cls.__module__}.{cls.__name__}.workspace_shapes (output width 2*K on fp4-dispatch layers)")


def _bounded_copy():
    """dst[:cnt] = src[:cnt] with cnt read on the device (1-element int32): MoRI's receive count."""
    if _st["bcopy"] is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _rows_copy(src, dst, cnt_ptr, max_rows, n_cols, s_stride, d_stride, BLOCK: tl.constexpr):
            pid = tl.program_id(0)
            nprog = tl.num_programs(0)
            cnt = tl.minimum(tl.load(cnt_ptr), max_rows)
            for r in range(pid, cnt, nprog):
                r64 = r.to(tl.int64)
                for c in range(0, n_cols, BLOCK):
                    offs = c + tl.arange(0, BLOCK)
                    m = offs < n_cols
                    v = tl.load(src + r64 * s_stride + offs, mask=m)
                    tl.store(dst + r64 * d_stride + offs, v, mask=m)

        def run(dst, src, cnt):
            rows, cols = dst.shape
            _rows_copy[(max(1, min(rows, 1024)),)](src, dst, cnt, rows, cols, src.stride(0), dst.stride(0),
                                                   BLOCK=1024)

        _st["bcopy"] = run
    return _st["bcopy"]


def _patch_p2p_experts():
    """aiter's result has MoRI-capacity rows (8192 in k61) of which only the received count are valid; the stock
    write-back (_write_moe_output) copies all of them. Into the registered (uncached) combine buffer copy only the
    received rows (VPD_D_MORI_P2P_COPY=bounded, default; 'full' keeps the stock copy)."""
    if _st["p2p_experts_patched"] or _COPY != "bounded":
        return
    import torch

    from vllm.model_executor.layers.fused_moe.experts import rocm_aiter_moe as ram

    cls = ram.AiterExperts
    orig_apply = cls.apply
    orig_write = ram._write_moe_output

    def apply(self, *args, **kwargs):
        out = kwargs.get("output", args[0] if args else None)
        meta = kwargs.get("expert_tokens_meta")
        cnt = getattr(meta, "expert_num_tokens", None) if meta is not None else None
        if out is None or cnt is None or out.data_ptr() not in _P2P_PTRS:
            return orig_apply(self, *args, **kwargs)
        _tls_cnt.v = cnt
        try:
            return orig_apply(self, *args, **kwargs)
        finally:
            _tls_cnt.v = None

    def _write_moe_output(output, result):
        cnt = getattr(_tls_cnt, "v", None)
        if (cnt is not None and output.data_ptr() in _P2P_PTRS and output.dim() == 2 and result.shape == output.shape
                and result.dtype == output.dtype and output.stride(-1) == 1 and result.stride(-1) == 1
                and cnt.numel() == 1 and cnt.dtype == torch.int32):
            _bounded_copy()(output, result, cnt)
            C["bcopy"] += 1
            return
        orig_write(output, result)

    cls.apply = apply
    ram._write_moe_output = _write_moe_output
    _st["p2p_experts_patched"] = True
    _log(f"patched {cls.__module__}.{cls.__name__}.apply + _write_moe_output (p2p layers: copy only the received rows "
         f"into the registered combine buffer)")


# ---------------------------------------------------------------- all2all_utils


def _make_fp4(m, moe, all2all_manager):
    import torch

    mgr = all2all_manager if all2all_manager is not None else m.get_ep_all2all_manager()
    args = dict(
        rank=mgr.rank,
        num_ep_ranks=mgr.world_size,
        quant_dtype=torch.float4_e2m1fn_x2,
        token_hidden_size=moe.hidden_dim,
        scale_dim=moe.hidden_dim // 32,
        scale_type_size=torch.float8_e8m0fnu.itemsize,
        max_num_tokens_per_dp_rank=moe.max_num_tokens,
        input_dtype=moe.in_dtype,
        num_local_experts=moe.num_experts // mgr.world_size,
        num_experts_per_token=moe.experts_per_token,
    )
    handle = mgr.get_handle(args)
    pf = _subclass()(handle, max_tokens_per_rank=moe.max_num_tokens, num_dispatchers=mgr.world_size,
                     use_fp8_dispatch=False, use_fp4_dispatch=True)
    moe._vpd_mori_fp4 = True
    _patch_experts()
    return pf


def _patch(m):
    orig = m.maybe_make_prepare_finalize
    sig = inspect.signature(orig)

    def maybe_make_prepare_finalize(*args, **kwargs):
        try:
            ba = sig.bind(*args, **kwargs)
            ba.apply_defaults()
            moe, qc = ba.arguments["moe"], ba.arguments["quant_config"]
            mono, mgr = ba.arguments.get("use_monolithic", False), ba.arguments.get("all2all_manager")
        except Exception as e:  # noqa: BLE001
            _log_n("bind", f"cannot bind maybe_make_prepare_finalize args ({e!r}); stock")
            return orig(*args, **kwargs)
        pf = None
        if STATE["fp4"] and getattr(moe, "use_mori_epv1_kernels", False):
            why = fp4_reject(moe, qc, mono)
            tag = f"E {moe.num_experts} top{moe.experts_per_token} H {moe.hidden_dim} max_tokens {moe.max_num_tokens}"
            if why is None:
                pf = _make_fp4(m, moe, mgr)
                C["layer_fp4"] += 1
                _log_n("lfp4", f"fp4 dispatch on ({tag}): handle {pf.mori_op.config}")
            else:
                C["layer_fp4_no"] += 1
                _log_n(("lfp4no", why), f"no fp4 dispatch ({tag}): {why}")
        if pf is None:
            pf = orig(*args, **kwargs)
        if STATE["p2p"] and pf is not None and type(pf).__name__ in ("MoriPrepareAndFinalize",
                                                                     "MoriFp4P2PPrepareAndFinalize"):
            why = _p2p_reject(pf)
            if why is None:
                if type(pf).__name__ == "MoriPrepareAndFinalize":
                    pf.__class__ = _subclass()  # same state, subclass adds methods only
                pf._vpd_p2p = True
                _patch_p2p_experts()
                C["layer_p2p"] += 1
                _log_n("lp2p", f"p2p (zero-copy) combine on ({moe.num_experts} experts, fp4 dispatch "
                               f"{pf.use_fp4_dispatch})")
            else:
                C["layer_p2p_no"] += 1
                _log_n(("lp2pno", why), f"no p2p combine: {why}")
        return pf

    maybe_make_prepare_finalize.__wrapped__ = orig
    m.maybe_make_prepare_finalize = maybe_make_prepare_finalize
    _st["patched"] = True
    import atexit

    atexit.register(_counters, "exit")
    _log(f"patched {_TARGET}.maybe_make_prepare_finalize (fp4 dispatch {STATE['fp4']}, p2p combine {STATE['p2p']}; "
         f"VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4={os.environ.get('VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4')})")


if _FP4_ENV and os.environ.get("VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4") != "1":
    _log("VPD_D_MORI_FP4_DISPATCH=1 but VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4 is not 1 in this process: no layer will be "
         "eligible for fp4 dispatch (the module still loads)")

if _FP4_ENV or _P2P_ENV:
    import importlib.abc

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != _TARGET or getattr(_find_guard, "on", False):
                return None
            _find_guard.on = True  # other hooks on this module that ask every finder must not re-enter this one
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
                _find_guard.on = False
            loader = spec.loader
            orig_exec_module = loader.exec_module

            def exec_module(module):
                orig_exec_module(module)
                if _st["patched"]:
                    return
                try:
                    _patch(module)
                except Exception as e:  # noqa: BLE001
                    _log(f"patch of {fullname} failed: {e!r}")

            loader.exec_module = exec_module
            return spec

    if _TARGET in sys.modules:  # imported before us (should not happen from the .pth): patch in place
        try:
            _patch(sys.modules[_TARGET])
        except Exception as e:  # noqa: BLE001
            _log(f"patch of already imported {_TARGET} failed: {e!r}")
    else:
        sys.meta_path.insert(0, _Finder())
