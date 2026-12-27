"""Decode MoE: overlap the FP8 combine with GEMM2 by splitting GEMM2's output columns, also inside CUDA graphs (12-05,
crusoe; analysis/k39-step-breakdown #1, design from analysis/d-moe-overlap + scripts/d_moe_overlap_bench.py 'colKk').

Why: in k39's decode step (k95 trace) the FP8 combine (fp8_combine_g: quant + ncclSend/Recv + dequant_add) costs ~125 us
per MoE layer and runs fully exposed after GEMM2 (a4w4, ~250 us). Splitting GEMM2 by OUTPUT columns (hidden 5120 ->
K x 5120/K) is the only split that reads every weight once (each part reads 1/K of w2): as soon as part k is done, a
high-priority comm stream quantizes / exchanges / dequant-adds those columns while the main stream runs part k+1; only
the last part's combine stays exposed. "Kick" order: the main stream issues GEMM2 part k+1 only after part k's quant,
so the RCCL kernel is first in line for CUs (without it, the RCCL kernel starved until GEMM2 drained: no gain in the
prototype). Prototype (a8w4, 43 layers, graph): col2k -1.4..-3.4 ms/step; expected here -50..-70 us/layer.

How (decode leg only; does nothing unless VPD_D_MOE_OVERLAP=1):
- FusedMoEKernelModularImpl._fused_experts is wrapped. For an eligible layer (aiter AiterMxfp4Experts with DSV4.1 a4w4
  weights, naive DP prepare/finalize on AgRsAll2AllManager, DP group of 2 with PyNccl, no expert_map / w2 bias, global
  experts in VPD_D_MOE_OVERLAP_EXPERTS (default 384: the DSpark draft MoE E128 stays stock)) the FIRST eager call
  rearranges w2 [E, H, I/2] and its e8m0 scale [E, H, I/32] IN PLACE to [K, E, H/K, ...] (block-cycle permutation, one
  block of scratch, no extra weight memory). The shuffled layouts keep H outermost within an expert, so part k of the
  rearranged tensor is byte-identical to shuffling the raw column slice (checked by scripts/d_moe_overlap_test.py).
  A layer first seen while capturing is never rearranged (stays stock). From then on EVERY call of that layer runs
  GEMM2 as K column parts through aiter's _stage2_override (fused_moe_2stages is wrapped; the override passes
  model_dim=H/K when the stage2 callable takes model_dim -- metadata.stage2 can be functools.partial(...,
  model_dim=5120), which would write 5120 columns into a 2560-column part).
- Overlap (decision from static shapes only: dp_metadata sizes, which both ranks share, and static config): gathered
  tokens M = sum(sizes) >= VPD_D_MOE_OVERLAP_MIN_TOKENS (default 1024) and >= fp8_combine_g's minimum, needs
  fp8_combine_g on (VPD_FP8_COMBINE_G=1; its Triton kernels and 128-column groups are reused: same numerics). GEMM2
  part k is written into rows-of-part view moe_out.view(K, M, H/K)[k]; the comm stream quantizes the peer's rows of that
  part, ncclSend/Recv (PyNccl, explicit stream), dequant-adds own + received into output[:, k*H/K:(k+1)*H/K]. The
  main stream waits for the comm stream at the end of the experts; the finalize (stock combine) is then skipped for
  that call. Scratch comes from the caching allocator / graph pool; no host sync; capture-safe like fp8_combine_g.
- Below VPD_D_MOE_OVERLAP_MIN_TOKENS but >= fp8_combine_g's minimum ("one exchange"): split GEMM2 without overlap,
  then fp8_combine_g on all parts with ONE send/recv on the main stream (same bytes / numerics, no copy back).
  Below fp8_combine_g's minimum or with DBO: split GEMM2, parts copied back to [M, H], stock finalize (bf16 RS).
  dmo1 (burst 385732, 12-05): graph us/layer saved vs stock M 1024 / 2048 / 2560: -4.2 / +29.3 / +47.6; the old
  copy-back fallback cost +20..+32, i.e. overlap beat it at every M >= 1024 -> default minimum stays 1024.
- When we combine ourselves, the experts get output_alias=None: with one rank at 0 rows vLLM aliased fused_out to the
  M-row output, and the scrambled [K, M, H/K] moe_out copied into it clobbered the combine (dmo1 FAIL, (1536, 0)).
Numerics: GEMM2's K-reduction per column is unchanged, only the top-k atomic order differs (run-to-run noise source);
combine numerics = fp8_combine_g.
Env: VPD_D_MOE_OVERLAP=1, VPD_D_MOE_OVERLAP_K (2; H % (K*128) == 0), VPD_D_MOE_OVERLAP_MIN_TOKENS (1024),
VPD_D_MOE_OVERLAP_KICK (1), VPD_D_MOE_OVERLAP_PRIO (hi|normal, comm stream priority), VPD_D_MOE_OVERLAP_EXPERTS (384).
Stays off with a prefill module (VPD_P_MOE_CHUNKS >= 2, VPD_P_FP4_*). Loaded through d_moe_overlap.pth.
Log: one "[d_moe_overlap] patched" line per process, one line when the first layer is rearranged, the first overlap
calls, counters (overlap / split-only / stock calls, layers rearranged) at call counts 1, 100, 10^4, 10^6 and at exit.
"""

import os
import sys
import threading

_ON = os.environ.get("VPD_D_MOE_OVERLAP") == "1"
_K = int(os.environ.get("VPD_D_MOE_OVERLAP_K", "2"))
_MIN = int(os.environ.get("VPD_D_MOE_OVERLAP_MIN_TOKENS", "1024"))
_KICK = os.environ.get("VPD_D_MOE_OVERLAP_KICK", "1") == "1"
_PRIO = os.environ.get("VPD_D_MOE_OVERLAP_PRIO", "hi")
_EXPERTS = frozenset(int(e) for e in os.environ.get("VPD_D_MOE_OVERLAP_EXPERTS", "384").replace(",", " ").split())
_ENABLED = True  # test hook: False -> no new rearrangement and no overlap (rearranged layers still run split GEMM2)
_TARGET = "vllm.model_executor.layers.fused_moe.modular_kernel"
_G = 128  # fp8_combine_g's column group
_GPB = 8
_tls = threading.local()
_find_guard = threading.local()
_REG = {}  # w2 data_ptr -> _Layer
_COMM = {}  # device index -> comm stream
_KER = {}
_MD = {}
_st = {"n_overlap": 0, "n_fused": 0, "n_split": 0, "n_stock": 0, "layers": 0, "logged": 0, "skip": 0, "patched": False,
       "afm": False}


def _log(msg):
    sys.stderr.write(f"[d_moe_overlap] pid {os.getpid()}: {msg}\n")


def _counters(where):
    _log(f"counters ({where}): overlap {_st['n_overlap']}, split one-exchange {_st['n_fused']}, split copy-back "
         f"{_st['n_split']}, stock {_st['n_stock']}; "
         f"layers rearranged {_st['layers']} (K {_K}, min tokens {_MIN}, kick {int(_KICK)})")


def _count(key):
    _st[key] += 1
    n = _st["n_overlap"] + _st["n_fused"] + _st["n_split"] + _st["n_stock"]
    if n in (1, 100, 10000, 1000000):
        _counters(f"{n} calls")


class _Layer:
    __slots__ = ("K", "E", "H", "ptr", "s_ptr", "w_parts", "s_parts")


class _Ctx:
    __slots__ = ("mode", "sizes", "r", "output", "comm", "pyn", "hold", "done", "end")


class _State:
    __slots__ = ("lay", "ctx", "hit")


def permute_blocks_(t, E, K):
    """In place: t's bytes viewed as [E, K, B] -> [K, E, B] (cycle following, one block of scratch)."""
    import torch

    u = t.view(torch.uint8).view(E * K, -1)
    n = E * K
    seen = bytearray(n)
    tmp = torch.empty_like(u[0])
    for s in range(n):
        if seen[s]:
            continue
        seen[s] = 1
        if (s % E) * K + s // E == s:
            continue
        tmp.copy_(u[s])
        d = s
        while True:
            src = (d % E) * K + d // E  # new row d = (k, e) holds old row (e, k)
            seen[d] = 1
            if src == s:
                u[d].copy_(tmp)
                break
            u[d].copy_(u[src])
            d = src


def part_views(w2, s2, K):
    """Views of the K column parts of a rearranged w2 [E, H, X] / its scale (bytes [K, E, H/K, Xs]; part shape = the
    scale's shape with H / the row count divided by K)."""
    import torch

    E, H, X = w2.shape
    hk = H // K
    wv = w2.view(torch.uint8).view(K, E, hk, X)
    w_parts = [wv[k].view(w2.dtype) for k in range(K)]
    for p in w_parts:
        for a in ("is_shuffled", "inter_real"):
            if hasattr(w2, a):
                setattr(p, a, getattr(w2, a))
    if s2.dim() == 3 and s2.shape[0] == E:  # [E, H, Xs]
        pshape = (E, s2.shape[1] // K, *s2.shape[2:])
    else:  # [R, ...] with R a multiple of E*K (e.g. aiter's shuffle_scale [E*H, Xs])
        pshape = (s2.shape[0] // K, *s2.shape[1:])
    sv = s2.view(torch.uint8).view(K, -1)
    return w_parts, [sv[k].view(pshape) for k in range(K)]


def _kernels():
    if not _KER:
        import fp8_combine_g

        _KER["q"], _KER["dq"] = fp8_combine_g._kernels()
    return _KER["q"], _KER["dq"]


def _comm_stream(dev):
    import torch

    s = _COMM.get(dev.index)
    if s is None:
        lo, hi = torch.cuda.Stream.priority_range()
        s = torch.cuda.Stream(device=dev, priority=hi if _PRIO == "hi" else 0)
        _COMM[dev.index] = s
    return s


def _group(pf):
    from vllm.distributed import get_ep_group

    mgr = get_ep_group().device_communicator.all2all_manager
    if type(mgr).__name__ != "AgRsAll2AllManager":
        return None, None, None
    group = mgr._get_comm_group(pf.is_sequence_parallel)
    pyn = getattr(getattr(group, "device_communicator", None), "pynccl_comm", None)
    if group.world_size != 2 or pyn is None or pyn.disabled:
        return None, None, None
    return mgr, group, pyn


def _layer_ok(self, w2, global_num_experts, expert_map):
    """Static per (experts, w2): may this layer be rearranged / overlapped? Same answer on every DP rank."""
    fe, pf = self.fused_experts, self.prepare_finalize
    key = (id(fe), w2.data_ptr())
    c = getattr(fe, "_vpd_dmo_ok", None)
    if c is not None and c[0] == key:
        return c[1]
    ok, why = False, ""
    try:
        import torch
        from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import AiterMxfp4Experts
        from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import TopKWeightAndReduceNoOP

        qc, mc = fe.quant_config, fe.moe_config
        s2 = qc.w2_scale
        if type(pf).__name__ != "MoEPrepareAndFinalizeNaiveDPEPModular" or pf.supports_async():
            why = f"prepare/finalize {type(pf).__name__}"
        elif not isinstance(fe, AiterMxfp4Experts):
            why = f"experts {type(fe).__name__}"
        elif not qc.use_mxfp4_w4a16 or qc.use_mxfp4_w4a4 or not getattr(mc, "use_mxfp4_w4a4_dsv4", False):
            why = "not DSV4.1 a4w4 experts"
        elif getattr(mc, "use_mori_epv1_kernels", False):
            why = "MoRI"
        elif _EXPERTS and global_num_experts not in _EXPERTS:
            why = f"global experts {global_num_experts} not in {sorted(_EXPERTS)}"
        elif expert_map is not None or getattr(fe, "post_gemm2_hook", None) is not None or qc.w2_bias is not None:
            why = "expert_map / post_gemm2_hook / w2 bias"
        elif not isinstance(fe.finalize_weight_and_reduce_impl(), TopKWeightAndReduceNoOP):
            why = "finalize weight/reduce is not NoOP"
        elif (w2.dim() != 3 or w2.element_size() != 1 or not w2.is_contiguous() or w2.shape[1] % (_K * _G) != 0
              or s2 is None or s2.element_size() != 1 or not s2.is_contiguous() or s2.dim() < 2
              or s2.numel() % (w2.shape[0] * w2.shape[1]) != 0
              or not ((s2.dim() == 3 and s2.shape[0] == w2.shape[0] and s2.shape[1] % _K == 0)
                      or s2.shape[0] % (w2.shape[0] * _K) == 0)):
            why = (f"w2 {tuple(w2.shape)} {w2.dtype} / scale {None if s2 is None else (tuple(s2.shape), s2.dtype)} "
                   f"not splittable in K={_K}")
        elif _group(pf)[0] is None:
            why = "not AgRsAll2AllManager on a 2-rank group with PyNccl"
        else:
            import fp8_combine_g

            if not fp8_combine_g._ON:
                why = "fp8_combine_g is off (VPD_FP8_COMBINE_G=1 needed)"
            else:
                ok = torch.cuda.is_available()
    except Exception as e:  # noqa: BLE001
        why = repr(e)
    try:
        fe._vpd_dmo_ok = (key, ok)
    except Exception:  # noqa: BLE001
        pass
    if not ok and _st["skip"] < 3:
        _st["skip"] += 1
        _log(f"layer stays stock ({why})")
    return ok


def _register(fe, w2):
    import torch

    s2 = fe.quant_config.w2_scale
    E, H, _ = w2.shape
    with torch.inference_mode(False), torch.no_grad():
        permute_blocks_(w2, E, _K)
        permute_blocks_(s2, E, _K)
    lay = _Layer()
    lay.K, lay.E, lay.H, lay.ptr, lay.s_ptr = _K, E, H, w2.data_ptr(), s2.data_ptr()
    lay.w_parts, lay.s_parts = part_views(w2, s2, _K)
    _REG[lay.ptr] = lay
    _comm_stream(w2.device)
    _kernels()
    _st["layers"] += 1
    if _st["layers"] == 1:
        _log(f"rearranged w2 {tuple(w2.shape)} {w2.dtype} + scale {tuple(s2.shape)} {s2.dtype} into {_K} column parts "
             f"in place (first layer; one line per process)")
    return lay


def _ctx_for(self, a1q, output, H):
    """Overlap context, or None for split-only. Decided from dp_metadata sizes + static config (rank-identical)."""
    if not _ENABLED:
        return None
    try:
        from vllm.v1.worker.ubatching import dbo_enabled

        if dbo_enabled():
            return None
    except Exception:  # noqa: BLE001
        pass
    import fp8_combine_g

    mgr, group, pyn = _group(self.prepare_finalize)
    if mgr is None:
        return None
    M = a1q.shape[0]
    sizes = list(mgr._get_sizes(M // 2, group))
    if len(sizes) != 2 or sum(sizes) != M or M < fp8_combine_g._MIN:
        return None  # below fp8_combine_g's minimum the stock combine is a bf16 reduce-scatter: copy-back + stock
    r = group.rank_in_group
    if output is None or output.dim() != 2 or output.shape != (sizes[r], H) or not output.is_contiguous():
        # sizes come from dp_metadata on both ranks: a mismatch here would desynchronize the collectives
        raise RuntimeError(f"[d_moe_overlap] output {None if output is None else tuple(output.shape)} does not match "
                           f"sizes {sizes} rank {r} hidden {H}")
    ctx = _Ctx()
    ctx.mode = "overlap" if M >= _MIN else "fused"
    ctx.sizes, ctx.r, ctx.output, ctx.pyn = sizes, r, output, pyn
    ctx.comm = _comm_stream(a1q.device)
    ctx.hold, ctx.done, ctx.end = [], False, None
    return ctx


def _combine_part(ctx, y, k, hk, cur, kick):
    """fp8_combine_g on column part k ([M, hk] rows rank-major) into output[:, k*hk:(k+1)*hk], on the comm stream."""
    import torch
    import triton

    quant_kernel, dequant_add_kernel = _kernels()
    comm, pyn = ctx.comm, ctx.pyn
    sizes, r = ctx.sizes, ctx.r
    p = 1 - r
    offs = (0, sizes[0])
    ev = torch.cuda.Event()
    ev.record(cur)
    comm.wait_event(ev)
    kev = None
    with torch.cuda.stream(comm):
        own = y[offs[r]: offs[r] + sizes[r]]
        peer = y[offs[p]: offs[p] + sizes[p]]
        dev = y.device
        sq = torch.empty(sizes[p], hk, dtype=torch.float8_e4m3fn, device=dev)
        ss = torch.empty(sizes[p], hk // _G, dtype=torch.float32, device=dev)
        rq = torch.empty(sizes[r], hk, dtype=torch.float8_e4m3fn, device=dev)
        rs = torch.empty(sizes[r], hk // _G, dtype=torch.float32, device=dev)
        gg = triton.cdiv(hk // _G, _GPB)
        if sizes[p]:
            quant_kernel[(sizes[p], gg)](peer, sq, ss, peer.stride(0), sq.stride(0), ss.stride(0), hk, G=_G, GPB=_GPB)
        if kick:
            kev = torch.cuda.Event()
            kev.record(comm)
        pyn.group_start()
        if sizes[p]:
            pyn.send(sq, p, stream=comm)
            pyn.send(ss, p, stream=comm)
        if sizes[r]:
            pyn.recv(rq, p, stream=comm)
            pyn.recv(rs, p, stream=comm)
        pyn.group_end()
        if sizes[r]:
            out = ctx.output[:, k * hk:(k + 1) * hk]
            dequant_add_kernel[(sizes[r], gg)](own, rq, rs, out, own.stride(0), rq.stride(0), rs.stride(0),
                                               out.stride(0), hk, G=_G, GPB=_GPB)
        ctx.hold += [sq, ss, rq, rs]
    if kev is not None:  # kick: the next GEMM2 part starts once this part's RCCL kernel is next in the comm queue
        cur.wait_event(kev)


def _combine_fused(ctx, parts, hk):
    """No overlap: fp8_combine_g on all K column parts with ONE exchange on the current stream (same wire bytes and
    numerics as fp8_combine_g, K quant / dequant launches, no copy back to [M, H])."""
    import torch
    import triton

    quant_kernel, dequant_add_kernel = _kernels()
    pyn, sizes, r = ctx.pyn, ctx.sizes, ctx.r
    p = 1 - r
    offs = (0, sizes[0])
    K = parts.shape[0]
    H = K * hk
    dev = parts.device
    sq = torch.empty(sizes[p], H, dtype=torch.float8_e4m3fn, device=dev)
    ss = torch.empty(sizes[p], H // _G, dtype=torch.float32, device=dev)
    rq = torch.empty(sizes[r], H, dtype=torch.float8_e4m3fn, device=dev)
    rs = torch.empty(sizes[r], H // _G, dtype=torch.float32, device=dev)
    gg = triton.cdiv(hk // _G, _GPB)
    hg = hk // _G
    if sizes[p]:
        for k in range(K):
            peer = parts[k][offs[p]: offs[p] + sizes[p]]
            q, sc = sq[:, k * hk:(k + 1) * hk], ss[:, k * hg:(k + 1) * hg]
            quant_kernel[(sizes[p], gg)](peer, q, sc, peer.stride(0), q.stride(0), sc.stride(0), hk, G=_G, GPB=_GPB)
    pyn.group_start()
    if sizes[p]:
        pyn.send(sq, p)
        pyn.send(ss, p)
    if sizes[r]:
        pyn.recv(rq, p)
        pyn.recv(rs, p)
    pyn.group_end()
    if sizes[r]:
        for k in range(K):
            own = parts[k][offs[r]: offs[r] + sizes[r]]
            q, sc = rq[:, k * hk:(k + 1) * hk], rs[:, k * hg:(k + 1) * hg]
            out = ctx.output[:, k * hk:(k + 1) * hk]
            dequant_add_kernel[(sizes[r], gg)](own, q, sc, out, own.stride(0), q.stride(0), sc.stride(0),
                                               out.stride(0), hk, G=_G, GPB=_GPB)


def _wants_model_dim(fn):
    kw = getattr(fn, "keywords", None) or {}
    if "model_dim" in kw:
        return True
    f = getattr(fn, "func", fn)
    c = _MD.get(f)
    if c is None:
        import inspect

        try:
            c = "model_dim" in inspect.signature(f).parameters
        except (TypeError, ValueError):
            c = True
        _MD[f] = c
    return c


def _override(st, ordinary_stage2, stage2_args, stage2_kwargs):
    import torch

    lay, ctx = st.lay, st.ctx
    a2, w1, w2, sid, seid, nv, moe_out, topk = stage2_args
    K = lay.K
    M, H = moe_out.shape
    sc = stage2_kwargs.get("w2_scale")
    if (H != lay.H or not moe_out.is_contiguous() or sc is None or sc.data_ptr() != lay.s_ptr
            or stage2_kwargs.get("bias2") is not None):
        raise RuntimeError(f"[d_moe_overlap] rearranged layer got moe_out {tuple(moe_out.shape)} contiguous "
                           f"{moe_out.is_contiguous()}, w2_scale ptr ok {sc is not None and sc.data_ptr() == lay.s_ptr}, "
                           f"bias2 {stage2_kwargs.get('bias2') is not None}")
    hk = H // K
    parts = moe_out.view(K, M, hk)
    md = _wants_model_dim(ordinary_stage2)
    cur = torch.cuda.current_stream()
    for k in range(K):
        kw = dict(stage2_kwargs)
        kw["w2_scale"] = lay.s_parts[k].view(sc.dtype)
        if md:
            kw["model_dim"] = hk
        ordinary_stage2(a2, w1, lay.w_parts[k], sid, seid, nv, parts[k], topk, **kw)
        if ctx is not None and ctx.mode == "overlap":
            _combine_part(ctx, parts[k], k, hk, cur, _KICK and k < K - 1)
    if ctx is not None and ctx.mode == "overlap":
        ctx.hold.append(moe_out)
        end = torch.cuda.Event()
        end.record(ctx.comm)
        ctx.end = end
        ctx.done = True
        return moe_out
    if ctx is not None:  # "fused": one exchange for all parts, no copy back
        _combine_fused(ctx, parts, hk)
        ctx.done = True
        return moe_out
    out = torch.empty_like(moe_out)
    out.view(M, K, hk).copy_(parts.permute(1, 0, 2))
    return out


def _patch_afm():
    if _st["afm"]:
        return
    import functools

    import aiter.fused_moe as afm

    orig = afm.fused_moe_2stages

    def fused_moe_2stages(*a, **k):
        st = getattr(_tls, "cur", None)
        if st is not None and not st.hit:
            w2 = a[2] if len(a) > 2 else k.get("w2")
            if w2 is not None and w2.data_ptr() == st.lay.ptr:
                st.hit = True
                k["_stage2_override"] = functools.partial(_override, st)
        return orig(*a, **k)

    afm.fused_moe_2stages = fused_moe_2stages
    _st["afm"] = True
    _log("wrapped aiter.fused_moe.fused_moe_2stages (column-split GEMM2 for rearranged layers)")


def _patch(m):
    import inspect

    import torch

    impl = m.FusedMoEKernelModularImpl
    orig_fe = impl._fused_experts
    orig_fin = impl._finalize
    names = list(inspect.signature(orig_fe).parameters)[1:]

    def _fused_experts(self, *args, **kwargs):
        b = kwargs if not args else {**dict(zip(names, args)), **kwargs}
        w2 = b.get("w2")
        _tls.pending = None
        lay = _REG.get(w2.data_ptr()) if w2 is not None else None
        if lay is None:
            if (not _ENABLED or w2 is None
                    or not _layer_ok(self, w2, b.get("global_num_experts"), b.get("expert_map"))):
                _count("n_stock")
                return orig_fe(self, *args, **kwargs)
            if torch.cuda.is_current_stream_capturing():
                # never rearrange during capture (the copies would be replayed); this layer stays stock for good
                self.fused_experts._vpd_dmo_ok = ((id(self.fused_experts), w2.data_ptr()), False)
                _log("first call of a layer while capturing: it stays stock")
                _count("n_stock")
                return orig_fe(self, *args, **kwargs)
            _patch_afm()
            lay = _register(self.fused_experts, w2)
        a1q = b["a1q"]
        st = _State()
        st.lay, st.hit = lay, False
        st.ctx = _ctx_for(self, a1q, b.get("output_alias"), lay.H) if a1q.shape[0] > 0 else None
        _tls.cur = st
        try:
            if st.ctx is None:
                out = orig_fe(self, *args, **kwargs)
            else:
                # we write the combined result into `output` ourselves: the experts must not alias their [M, H] buffer
                # to it (vLLM does when one rank has 0 rows, output then has M rows; the copy of the scrambled
                # moe_out into it would overwrite / race the combine)
                out = orig_fe(self, **{**b, "output_alias": None})
        finally:
            _tls.cur = None
        if a1q.shape[0] > 0 and not st.hit:
            raise RuntimeError("[d_moe_overlap] rearranged w2 but aiter did not run fused_moe_2stages with it")
        ctx = st.ctx
        if ctx is not None and ctx.done and ctx.mode == "fused":
            _tls.pending = out
            _count("n_fused")
        elif ctx is not None and ctx.done:
            torch.cuda.current_stream().wait_event(ctx.end)
            ctx.hold.clear()
            _tls.pending = out
            _count("n_overlap")
            if _st["logged"] < 3:
                _st["logged"] += 1
                _log(f"overlap: sizes {ctx.sizes}, rank {ctx.r}, M {a1q.shape[0]} {a1q.dtype}, K {lay.K}, kick "
                     f"{int(_KICK)}, output {tuple(ctx.output.shape)}, capturing {torch.cuda.is_current_stream_capturing()}")
        else:
            _count("n_split")
        return out

    def _finalize(self, output, fused_out, *args, **kwargs):
        pend = getattr(_tls, "pending", None)
        if pend is not None and pend is fused_out:
            _tls.pending = None  # combined into output by the overlap already
            return output
        return orig_fin(self, output, fused_out, *args, **kwargs)

    impl._fused_experts = _fused_experts
    impl._finalize = _finalize
    _st["patched"] = True
    import atexit

    atexit.register(_counters, "exit")
    _log(f"patched {_TARGET}.FusedMoEKernelModularImpl._fused_experts/_finalize (K {_K}, min tokens {_MIN}, kick "
         f"{int(_KICK)}, comm prio {_PRIO}, experts {sorted(_EXPERTS) if _EXPERTS else 'all'})")


if _ON and (_K < 2 or 5120 % (_K * _G) != 0):
    _log(f"VPD_D_MOE_OVERLAP_K={_K}: need K >= 2 with 5120 % (K*128) == 0 (2, 4, 8 ...); staying off")
    _ON = False
if _ON and _PRIO not in ("hi", "normal"):
    _log(f"VPD_D_MOE_OVERLAP_PRIO={_PRIO!r} unknown (hi|normal); staying off")
    _ON = False
try:
    _PCH = int(os.environ.get("VPD_P_MOE_CHUNKS", "1") or 1)
except ValueError:
    _PCH = 2
if _ON and (_PCH >= 2 or any(
        os.environ.get(k) == "1" for k in ("VPD_P_FP4_PASSTHROUGH", "VPD_P_FP4_DISPATCH", "VPD_P_FP4_DISPATCH2"))):
    _log("a prefill MoE module is on in this process; staying off (decode only)")
    _ON = False
if _ON and os.environ.get("VPD_FP8_COMBINE_G") != "1":
    _log("needs VPD_FP8_COMBINE_G=1 (fp8_combine_g) in this process; staying off")
    _ON = False

if _ON:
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

    sys.meta_path.insert(0, _Finder())
