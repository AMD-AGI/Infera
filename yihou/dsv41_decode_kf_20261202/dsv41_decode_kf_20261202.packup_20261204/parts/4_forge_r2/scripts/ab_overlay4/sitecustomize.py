"""KF best-commit overlay, v3 (round-2 mHC entry API: pm_line + tiled ysq + K2 per-M flags) for the offline tool3 A/B (dsv41 decode, image v1.0.0-20261201, sglang 5d521f0d2a).

Enabled by KFOV_OPS (comma list of gemm, smla, mhc; empty or unset = no-op, the A side). For each op it imports the
commit's Forge entry module from $KFOV_ROOT/src/<run>/ (that installs the checkout meta-path finder, so the op's editable
aiter / sglang modules resolve from the commit), then routes the model's call site to the commit's dispatch:
  gemm  sglang.kernels.ops.gemm.mxfp8_aiter_gfx95.aiter_mxfp8_blockscaled_linear -> entry(xq, xs, w, ws)
        (plain, non-preshuffled weight, no bias, 1 <= M <= 256; else the original)
  smla  sglang.srt.layers.attention.hip_flash_mla.aiter_sparse_decode_fwd: the original body with the commit's
        per-row-count _SPLIT_PLAN (non-compact cache layout, no pinned split count; else the original)
  mhc   hc_boundary_fused_deferred also keeps the [slices, M] row sums of squares of y (ysq), and
        rmsnorm_with_sinkhorn on that y (emit_fp8, fake_quant) runs the commit's fused K2 norm + reduce + sinkhorn
        launch filling the coefficients; every other call takes the commit's module code unchanged.
Every hit is counted; KFOV_REPORT=<dir> writes kfov_<pid>.json at exit. Deletes nothing.
"""
import atexit
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
import sys

_OPS = [o for o in os.environ.get("KFOV_OPS", "").replace(" ", "").split(",") if o]
_ROOT = os.environ.get("KFOV_ROOT", os.path.dirname(os.path.abspath(__file__)))
_RUN = {"gemm": ("dsv41_mxfp8_gemm_decode", "gemm_decode.py"),
        "smla": ("dsv41_sparse_mla_decode", "sparse_mla_decode.py"),
        "mhc": ("dsv41_mhc_boundary_decode", "mhc_decode.py")}
_HITS = {}
_ENTRY = {}


def _hit(key):
    _HITS[key] = _HITS.get(key, 0) + 1


def _load_entry(op):
    run, f = _RUN[op]
    path = os.path.join(_ROOT, "src", run, f)
    spec = importlib.util.spec_from_file_location(f"_kfov_{op}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _ENTRY[op] = mod
    return mod


# ---------------------------------------------------------------- gemm
def _patch_gemm(m):
    orig = m.aiter_mxfp8_blockscaled_linear
    ent = _ENTRY["gemm"].entry

    def aiter_mxfp8_blockscaled_linear(input, weight, weight_scale_ue8m0, input_scale=None, bias=None,
                                       weight_preshuffled=False):
        input_2d = input.view(-1, input.shape[-1])
        M = input_2d.shape[0]
        if weight_preshuffled or bias is not None or not (1 <= M <= 256):
            return orig(input, weight, weight_scale_ue8m0, input_scale, bias, weight_preshuffled)
        _hit("gemm")
        xq, xs = m.mxfp8_operand(input_2d, input_scale)
        out = ent(xq, xs, weight, weight_scale_ue8m0)
        return out.view(*input.shape[:-1], weight.shape[0])

    m.aiter_mxfp8_blockscaled_linear = aiter_mxfp8_blockscaled_linear


# ---------------------------------------------------------------- smla
def _patch_smla(m):
    """overlay3: mirrors the round-2 smla entry (7c59eef+): 6-field _SPLIT_PLAN (+ xcd_remap), _ROW_CROSS, _UNIFORM_ROWS;
    the model's inv_rope is applied as the original does (fused into the sglang combine, else a separate launch)."""
    orig = m.aiter_sparse_decode_fwd
    E = _ENTRY["smla"]
    plan_of = E._SPLIT_PLAN
    row_cross = getattr(E, "_ROW_CROSS", {})
    uniform_rows = getattr(E, "_UNIFORM_ROWS", ())
    import torch
    from aiter.ops.triton.attention.pa_decode_sparse import pa_decode_sparse
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.kernels.ops.attention.sparse_decode_reduce_hip import gfx_sparse_split_reduce

    def aiter_sparse_decode_fwd(q, k_cache, indices, attn_sink, softmax_scale, extra_k_cache=None,
                                extra_indices_in_kvcache=None, inv_rope=None, topk_length=None,
                                extra_topk_length=None, **kw):
        b, s, h, d = q.shape
        n = b * s
        plan = plan_of.get(n) if h == 64 else None
        touched = h == 64 and (plan is not None or n in row_cross or n in uniform_rows)
        if (not touched or k_cache.shape[-1] in (KVLayout.V41.bytes_per_token, KVLayout.V41_FP4.bytes_per_token)
                or m.hip_attn_kv_splits() > 0 or extra_k_cache is None or n >= m._AITER_SPARSE_SINGLE_SPLIT_MIN_TOKENS):
            return orig(q, k_cache, indices, attn_sink, softmax_scale, extra_k_cache=extra_k_cache,
                        extra_indices_in_kvcache=extra_indices_in_kvcache, inv_rope=inv_rope,
                        topk_length=topk_length, extra_topk_length=extra_topk_length, **kw)
        _hit(f"smla_n{n}")
        q3 = q.reshape(n, h, d)
        cache = k_cache.view(torch.uint8).squeeze(2)
        idx = indices.reshape(-1)
        indptr = m._uniform_indptr(n, indices.shape[-1], str(q.device))
        extra = dict(extra_cache=extra_k_cache.view(torch.uint8).squeeze(2),
                     extra_indices=extra_indices_in_kvcache.reshape(-1),
                     extra_indptr=m._uniform_indptr(n, extra_indices_in_kvcache.shape[-1], str(q.device)))
        skip_reduce = True
        if plan is not None:
            extra["kv_splits"], combine, extra["gfx950_block_m"], extra["gfx950_split_long_last"], fold = plan[:5]
            if len(plan) > 5:
                extra["gfx950_xcd_remap"] = plan[5]
            skip_reduce = combine != "aiter"
            if fold:
                extra["gfx950_fold"] = "selfreset"
        if n in row_cross:
            extra["gfx950_row_cross"] = row_cross[n]
            extra["gfx950_block_m"] = 64
            skip_reduce = False
        if uniform_rows:
            extra["gfx950_uniform_rows"] = n in uniform_rows and idx.numel() == n * indices.shape[-1] and (
                extra["extra_indices"].numel() == n * extra_indices_in_kvcache.shape[-1])
        out = pa_decode_sparse(q3, cache, idx, indptr, attn_sink, softmax_scale, skip_reduce=skip_reduce, **extra)
        if isinstance(out, tuple):
            part_acc, part_m, part_l = out
            out = gfx_sparse_split_reduce(part_acc, part_m, part_l, attn_sink, q.dtype, inv_rope=inv_rope)
        elif inv_rope is not None:
            m._apply_inverse_rope(out, inv_rope)
        return out.view(b, s, h, d), None

    m.aiter_sparse_decode_fwd = aiter_sparse_decode_fwd


# ---------------------------------------------------------------- mhc
def _patch_mhc(hb):
    """hb is the commit's sglang.kernels.ops.layernorm.mhc_boundary_hip (resolved from the checkout)."""
    import torch
    import triton
    E = _ENTRY["mhc"]
    orig_deferred = hb.hc_boundary_fused_deferred
    orig_norm = hb.rmsnorm_with_sinkhorn

    # overlay3: mirrors the round-2 entry (c790892+): launch 1 with pm_line + row-block tiled ysq, K2 with the per-M flags
    class _Coef(hb.HcCoefficients):
        def __init__(self, **kw):   # no base __init__: part_sq may be a 32-float line layout (pm_line)
            self.__dict__.update(kw)

        def materialize(self):
            if self.materialized:
                return
            if self._kfov_pm:
                raise RuntimeError("kfov overlay3: pm_line coefficients consumed outside the fused K2 norm")
            hb.HcCoefficients.materialize(self)

    def hc_boundary_fused_deferred(x, residual, post_in, comb_in, pre_prev, hc_fn, hc_scale, hc_base, hc_mult,
                                   sinkhorn_iters, rms_eps, hc_eps):
        m_, _, h = residual.shape
        if (x is None or pre_prev is None or not (1 <= m_ <= 256) or h // 64 != E._NUM_SLICES
                or sinkhorn_iters != 20 or hc_eps != 1e-6 or hc_mult != 4):
            return orig_deferred(x, residual, post_in, comb_in, pre_prev, hc_fn, hc_scale, hc_base, hc_mult,
                                 sinkhorn_iters, rms_eps, hc_eps)
        _hit("mhc_boundary")
        dev = residual.device
        res_out = torch.empty_like(residual)
        y = torch.empty((m_, h), dtype=residual.dtype, device=dev)
        grid_m = triton.cdiv(m_, E._NORM_BM)
        ysq = torch.empty((grid_m * E._NUM_SLICES * E._NORM_BM,), dtype=torch.float32, device=dev)
        part_mix, part_sq, layout = hb._hc_boundary_partials(
            x, residual, post_in.contiguous().float(), comb_in.contiguous().float(), pre_prev.contiguous(), hc_fn,
            res_out, y, hc_mult=hc_mult, ysq=ysq, pm_line=True, ysq_tiled=True)
        pm = part_sq.dim() if part_mix.dim() == 3 and part_mix.shape[-1] == 32 and part_sq.numel() == 0 else 0
        if pm:
            part_sq = part_mix
        coef = _Coef(part_mix=part_mix, part_sq=part_sq, hc_scale=hc_scale.float().contiguous(),
                     hc_base=hc_base.float().contiguous(), k=hc_mult * h, rms_eps=rms_eps, mix=hc_fn.shape[0],
                     hc_mult=hc_mult, num_slices=E._NUM_SLICES, sinkhorn_iters=sinkhorn_iters, hc_eps=hc_eps,
                     num_rows=m_, materialized=False,
                     _pre=torch.empty(m_, hc_mult, dtype=torch.float32, device=dev),
                     _post=torch.empty(m_, hc_mult, dtype=torch.float32, device=dev),
                     _comb=torch.empty(m_, hc_mult, hc_mult, dtype=torch.float32, device=dev),
                     _kfov_ysq=ysq, _kfov_layout=layout, _kfov_pm=pm, _kfov_y=(y.data_ptr(), tuple(y.shape)))
        return res_out, y, coef

    def rmsnorm_with_sinkhorn(x, weight, eps, coefficients, *, emit_fp8=False, fake_quant=True):
        ysq = getattr(coefficients, "_kfov_ysq", None)
        if (ysq is None or not emit_fp8 or not fake_quant or coefficients.materialized or x.dim() != 2
                or (x.data_ptr(), tuple(x.shape)) != coefficients._kfov_y or not x.is_contiguous()):
            if ysq is not None and coefficients._kfov_pm and not coefficients.materialized:
                raise RuntimeError("kfov overlay3: pm_line boundary not followed by the fused K2 norm on its y")
            return orig_norm(x, weight, eps, coefficients, emit_fp8=emit_fp8, fake_quant=fake_quant)
        _hit("mhc_norm")
        M, H = x.shape
        HC = coefficients.hc_mult
        dev = x.device
        xq = torch.empty((M, H), dtype=torch.float8_e4m3fn, device=dev)
        xs = torch.empty((M, H // 32), dtype=torch.uint8, device=dev)
        norm = torch.empty((M, H), dtype=x.dtype, device=dev)
        bm = E._NORM_BM
        bh = E._NORM_BH if M <= E._NORM_BM else 2 * E._NORM_BH
        grid_m = triton.cdiv(M, bm)
        sa, sb = hb._hc_slice_blocks(E._NUM_SLICES)
        coefficients.materialized = True
        nt = grid_m * (H // bh)
        if hasattr(E, "_k2_xcd_affine"):   # overlay4: e1e5921+ entry (XCD affine tiles, _k2_norm_first)
            xa = E._k2_xcd_affine(M) if H == E._NUM_SLICES * 64 and nt % 8 == 0 and bh in (64, 128) else 0
            kx = dict(XCD_REMAP=nt % 8 == 0 and not xa, NORM_FIRST=E._k2_norm_first(M), XCD_AFFINE=xa,
                      XCD_OFF=E._K2_XCD_OFF if xa else 0)
        else:                              # c790892 entry
            kx = dict(XCD_REMAP=nt % 8 == 0,
                      NORM_FIRST=E._NORM_FIRST_LO < M <= E._NORM_FIRST_HI and M not in E._NORM_FIRST_SKIP)
        E._k2_kernel[(M + nt,)](
            x, weight.contiguous(), ysq, xq, norm, xs,
            coefficients.part_mix, coefficients.part_sq, coefficients.hc_scale, coefficients.hc_base,
            coefficients._pre, coefficients._post, coefficients._comb,
            M, H, 1.0 / H, eps, 1.0 / coefficients.k, coefficients.rms_eps, grid_m,
            MIX=coefficients.mix, HC=HC, NUM_SLICES=E._NUM_SLICES, SLICES_PAD=triton.next_power_of_2(E._NUM_SLICES),
            SLICES_A=sa, SLICES_B=sb, ITERS=coefficients.sinkhorn_iters, EPS=coefficients.hc_eps,
            REP=hb._hc_sinkhorn_rep(E._K2_WARPS), BM=bm, BH=bh, **kx,
            **E._k2_flags(M, coefficients._kfov_layout), OUT_CACHE=E._k2_out_cache(M), PM_LINE=coefficients._kfov_pm,
            num_warps=E._K2_WARPS,
        )
        return hb.Mxfp8Activation(xq, xs), norm

    hb._kfov_orig = (orig_deferred, orig_norm)
    hb.hc_boundary_fused_deferred = hc_boundary_fused_deferred
    hb.rmsnorm_with_sinkhorn = rmsnorm_with_sinkhorn


# ---------------------------------------------------------------- post-import patching
_SITES = {"sglang.kernels.ops.gemm.mxfp8_aiter_gfx95": ("gemm", _patch_gemm),
          "sglang.srt.layers.attention.hip_flash_mla": ("smla", _patch_smla)}


_DONE = []
_READY = []   # set once every entry is loaded; a site imported earlier is patched then


def _activate():
    """Runs once, right after the top-level sglang package executes (lazy: a python that never imports sglang,
    e.g. aiter's hipconfig subprocess, never loads the entries; loading them at startup forked hipconfig forever)."""
    if _DONE:
        return
    _DONE.append(1)
    for op in ("mhc", "smla", "gemm"):   # fixed order; each entry refuses if its editable modules were imported first
        if op in _OPS:
            _load_entry(op)
    if "mhc" in _OPS:
        _patch_mhc(sys.modules["sglang.kernels.ops.layernorm.mhc_boundary_hip"])
    _READY.append(1)
    for name, (op, fn) in _SITES.items():
        if op in _OPS and name in sys.modules:
            fn(sys.modules[name])
    rep = os.environ.get("KFOV_REPORT")
    if rep:
        def _dump():
            try:
                os.makedirs(rep, exist_ok=True)
                with open(os.path.join(rep, f"kfov_{os.getpid()}.json"), "w") as f:
                    json.dump({"ops": _OPS, "hits": _HITS}, f)
            except Exception:
                pass
        atexit.register(_dump)


def _activate_hook(_module):
    _activate()


def _setup():
    class Loader(importlib.abc.Loader):
        def __init__(self, inner, fn):
            self.inner, self.fn = inner, fn

        def create_module(self, spec):
            return self.inner.create_module(spec)

        def exec_module(self, module):
            self.inner.exec_module(module)
            if self.fn is _activate_hook or _READY:
                self.fn(module)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name == "sglang" and not _DONE:
                fn = _activate_hook
            else:
                site = _SITES.get(name)
                if site is None or site[0] not in _OPS:
                    return None
                fn = site[1]
            spec = None
            for f in sys.meta_path:   # the image installs sglang editable (its own meta-path finder), not on sys.path
                if f is self or not hasattr(f, "find_spec"):
                    continue
                spec = f.find_spec(name, path, target)
                if spec is not None:
                    break
            if spec is not None and spec.loader is not None:
                spec.loader = Loader(spec.loader, fn)
            return spec

    sys.meta_path.insert(0, Finder())
    if "sglang" in sys.modules:
        _activate()


if _OPS:
    _setup()   # no try/except: a broken overlay must fail the run, not silently measure the A side
