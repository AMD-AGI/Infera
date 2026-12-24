# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""Excerpt of the drop-in SGLang overlay that put the KF sparse-MLA kernel into the serving decode leg.

Desensitized copy of the parts of the overlay package that concern sparse MLA (the full package also hooks the
indexer logits/top-k, the MXFP4 MoE runner, the fused indexer and the DCP kernels). Module and switch names follow
the redacted kernel-registry catalog: package `infera_kernels`, switch `INFERA_KERNEL_SPARSE=1`. The logic is
unchanged from what ran on GLM-5.2 (2026-10-23, SGLang v0.5.21/v0.5.22-based trees).

Activation: put the overlay dir first on PYTHONPATH (its sitecustomize.py chains the distribution's
sitecustomize and calls install() when any switch is on), set INFERA_KERNEL_SPARSE=1, restart the server.
Rollback: unset the switch, restart. The candidate kernel file sits next to this module as kf_sparse_mla.py.
"""

import importlib.abc
import importlib.util
import math
import os
import sys
import threading

_ON_SPARSE = os.environ.get("INFERA_KERNEL_SPARSE", "0") == "1"
_CHECK = os.environ.get("INFERA_KERNEL_CHECK", "1") == "1"
_HERE = os.path.dirname(os.path.abspath(__file__))
_stats = {}
FORCE_ORIG = False  # kernel-level A/B in one process: route every call to the original
_disabled = set()  # kernels whose KF path raised once: original from then on


def log(msg):
    print(f"[infera-kernels] pid={os.getpid()} {msg}", file=sys.stderr, flush=True)


def _guard(kind, fn, fallback):
    """Run the KF path; on any exception log it once, disable this kernel and run the original."""
    try:
        return fn()
    except Exception as e:
        _disabled.add(kind)
        log(f"KF {kind} RAISED {type(e).__name__}: {e} -> disabled, using the original from now on")
        return fallback()


def _count(key, limit=3):
    n = _stats.get(key, 0) + 1
    _stats[key] = n
    return n <= limit


def _capturing():
    import torch

    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _load(name):
    spec = importlib.util.spec_from_file_location(
        f"infera_kernels.{name}", os.path.join(_HERE, f"{name}.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _snr(ref, x):
    import torch

    ref, x = ref.float(), x.float()
    n = torch.mean((x - ref) ** 2).item()
    s = torch.mean(ref**2).item()
    return 100.0 if n == 0 else 10 * math.log10(max(s, 1e-30) / n)


# --- forward mode: the kernel entry point does not see it, so the backend one level up records it -------------
# The candidate was validated only on TARGET_VERIFY rows (T = 6 * bs, one query token per row).
_mode = threading.local()


def _verify(kind):
    return getattr(_mode, kind, False)


def _wrap_mode(cls, name, kind):
    orig = getattr(cls, name)

    def wrapper(self, *args, **kwargs):
        fb = kwargs.get("forward_batch")
        if fb is None:
            fb = next((a for a in args if hasattr(a, "forward_mode")), None)
        prev = getattr(_mode, kind, False)
        setattr(_mode, kind, bool(fb is not None and fb.forward_mode.is_target_verify()))
        try:
            return orig(self, *args, **kwargs)
        finally:
            setattr(_mode, kind, prev)

    wrapper.__wrapped__ = orig
    setattr(cls, name, wrapper)


def _patch_sparse_mode(mod):
    for name in ("forward_extend", "forward_decode"):
        _wrap_mode(mod.DeepseekSparseAttnBackend, name, "sparse")
    log("patched DeepseekSparseAttnBackend.forward_{extend,decode} (mode)")


# --- sparse MLA ------------------------------------------------------------------------------------------------
SPARSE_MAX_ROWS = int(os.environ.get("INFERA_KERNEL_SPARSE_MAX_ROWS", "512"))


def _patch_sparse(mod):
    orig = mod.triton_sparse_mla_fwd
    cand = _load("kf_sparse_mla").triton_sparse_mla_fwd
    checked = []

    def triton_sparse_mla_fwd(
        q_nope, q_rope, kv, indices, sm_scale, d_v=512, topk_length=None, max_topk_length=None
    ):
        rows, heads = q_nope.shape[0], q_nope.shape[1]
        ok = (
            not FORCE_ORIG
            and "sparse" not in _disabled
            and _verify("sparse")
            and rows <= SPARSE_MAX_ROWS
            and heads == 64
            and d_v == 512
            and topk_length is None
        )
        if _count(f"sparse:{ok}:{rows}", 1):
            log(
                f"sparse_mla rows={rows} heads={heads} kv={tuple(kv.shape)} dtype={q_nope.dtype} -> "
                f"{'KF' if ok else 'orig'}{' (capture)' if _capturing() else ''}"
            )
        if not ok:
            return orig(q_nope, q_rope, kv, indices, sm_scale, d_v, topk_length, max_topk_length)
        out = _guard(
            "sparse",
            lambda: cand(q_nope, q_rope, kv, indices, sm_scale, d_v, topk_length, max_topk_length),
            lambda: orig(q_nope, q_rope, kv, indices, sm_scale, d_v, topk_length, max_topk_length),
        )
        # One comparison on the first eligible eager call. In a server that is SGLang's pre-capture warm-up batch,
        # not served traffic (on GLM-5.2 it logged 100 dB / maxabs 0, i.e. identical outputs); in kbench it is the
        # first workset case.
        if _CHECK and not checked and not _capturing():
            checked.append(1)
            try:
                ref = orig(q_nope, q_rope, kv, indices, sm_scale, d_v, topk_length, max_topk_length)
                log(
                    f"CHECK sparse_mla rows={rows}: snr(KF vs orig)={_snr(ref, out):.2f} dB "
                    f"maxabs={(ref.float() - out.float()).abs().max().item():.4g}"
                )
            except Exception as e:  # a failed comparison must never take the server down
                log(f"CHECK failed: {type(e).__name__}: {e}")
        return out

    mod.triton_sparse_mla_fwd = triton_sparse_mla_fwd
    log("patched triton_sparse_mla_fwd")


# --- import hook: patch right after the target modules import, before any `from ... import` binds the names ---
_TARGETS = {}
if _ON_SPARSE:
    _TARGETS["sglang.kernels.ops.attention.dsa.triton_sparse_mla"] = [_patch_sparse]
    _TARGETS["sglang.srt.layers.attention.dsa_backend"] = [_patch_sparse_mode]


class _Loader(importlib.abc.Loader):
    def __init__(self, inner, fns):
        self.inner, self.fns = inner, fns

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        for fn in self.fns:
            try:
                fn(module)
            except Exception as e:  # never take the server down; the original stays in place
                log(f"PATCH FAILED {module.__name__}.{fn.__name__}: {type(e).__name__}: {e}")


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        fns = _TARGETS.get(name)
        if not fns:
            return None
        for f in sys.meta_path:
            if f is self:
                continue
            spec = getattr(f, "find_spec", lambda *a: None)(name, path, target)
            if spec is not None:
                spec.loader = _Loader(spec.loader, fns)
                return spec
        return None


def install():
    if _TARGETS and not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
        log("installed: ['SPARSE']")
