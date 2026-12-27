# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""Excerpt of the drop-in SGLang overlay that put the KF fused-indexer kernel into the serving decode leg.

Desensitized copy of the parts of the overlay package that concern the gfx950 fused decode indexer (the full package
also hooks sparse MLA, the indexer logits/top-k, the MXFP4 MoE runner and the DCP kernels; see
handoff:kf-overlay-integration). Module and switch names follow the redacted kernel-registry catalog: package
`infera_kernels`, switch `INFERA_KERNEL_FUSED_INDEXER=1` (the historical runs used an older, personal prefix for the
same switch). The logic is unchanged from what ran on GLM-5.2 (2026-10-24 .. 10-27), INCLUDING the module-path alias
and double-patch guard added on 10-27 (items/code/module_path_alias.diff) after the first live try was a no-op.

Activation: put the overlay dir first on PYTHONPATH (its sitecustomize.py chains the distribution's sitecustomize and
calls install() when any switch is on), set INFERA_KERNEL_FUSED_INDEXER=1, restart the server (decode leg only).
Rollback: unset the switch, restart. The candidate kernel file sits next to this module as kf_fused_indexer.py
(= the KF task's fused_indexer_kernel.py at the integrated commit).

What the gate does NOT check (lessons, see README "Applicability"): forward mode (sglang only calls this class for
DECODE / TARGET_VERIFY with rows <= 48), rows per request (the KF kernel picks its sibling-group logits kernel from
`rows % 6 == 0 and 36 <= rows <= 48`, i.e. it assumes 6 draft tokens per request), and the live CHECK compares slot
sets only on the FIRST eligible eager call, not the K-cache bytes and not every row count.
"""

import importlib.abc
import importlib.util
import os
import sys

_ON_FUSED = os.environ.get("INFERA_KERNEL_FUSED_INDEXER", "0") == "1"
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
    """True for the first `limit` occurrences of key (keeps the logs short)."""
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


# --------------------------------------------------------------------------------------- gfx950 fused indexer
# INFERA_KERNEL_FUSED_INDEXER=1: Gfx950FusedIndexer.run (the 4-kernel decode indexer sglang uses for rows <= 48) ->
# the KF task's candidate (same Workspace fields; the production workspace object is reused).
def _patch_fused_indexer(mod):
    cls = mod.Gfx950FusedIndexer
    if getattr(cls.run, "_kf_patched", False):  # both module layouts present: patch once
        return
    orig = cls.run
    cand = []
    checked = []

    def run(
        self,
        *,
        x,
        q_lora,
        positions,
        out_cache_loc,
        kv_cache,
        kv_cache_read,
        seqlens_int32,
        row_ends_int32,
        page_table_64,
        rows,
    ):
        kw = dict(
            x=x,
            q_lora=q_lora,
            positions=positions,
            out_cache_loc=out_cache_loc,
            kv_cache=kv_cache,
            kv_cache_read=kv_cache_read,
            seqlens_int32=seqlens_int32,
            row_ends_int32=row_ends_int32,
            page_table_64=page_table_64,
            rows=rows,
        )
        w_q_b, w_kw, norm_w, norm_b, cos2d, sin2d = self._constants()
        # Gate: bf16 weight path present, seqlens and row_ends are the same tensor, production workspace exists.
        ok = (
            not FORCE_ORIG
            and "fused_indexer" not in _disabled
            and w_q_b is not None
            and seqlens_int32 is row_ends_int32
            and self.workspace is not None
        )
        if _count(f"fused_indexer:{ok}:{rows}", 1):  # one decision line per (decision, rows)
            log(
                f"fused_indexer rows={rows} cols={page_table_64.shape[1] * 64} -> {'KF' if ok else 'orig'}"
                f"{' (capture)' if _capturing() else ''}"
            )
        if not ok:
            return orig(self, **kw)

        def kf():
            if not cand:
                cand.append(_load("kf_fused_indexer"))
            x_bf16 = x[2] if isinstance(x, tuple) else x
            return cand[0].fused_decode_indexer(
                ws=self.workspace,
                q_lora=q_lora[:rows],
                x_bf16=x_bf16[:rows],
                w_q_b=w_q_b,
                w_kw=w_kw,
                norm_w=norm_w,
                norm_b=norm_b,
                cos2d=cos2d,
                sin2d=sin2d,
                positions=positions,
                out_cache_loc=out_cache_loc,
                kv_cache=kv_cache,
                kv_cache_read=kv_cache_read,
                seqlens=seqlens_int32,
                page_table_64=page_table_64,
                eps=float(self.indexer.k_norm.variance_epsilon),
                weights_scale=float(self.weights_scale),
            )

        out = _guard("fused_indexer", kf, lambda: orig(self, **kw))
        # Live CHECK: first eligible call outside graph capture (sglang's pre-capture warm-up), slot sets only.
        if _CHECK and not checked and not _capturing():
            checked.append(1)
            try:
                import torch

                mine = out.clone()
                ref = orig(self, **kw)
                same = sum(
                    int(torch.equal(torch.sort(ref[i]).values, torch.sort(mine[i]).values))
                    for i in range(rows)
                )
                log(f"CHECK fused_indexer rows={rows}: identical slot sets in {same}/{rows} rows")
            except Exception as e:  # a failed comparison must never take the server down
                log(f"CHECK failed: {type(e).__name__}: {e}")
        return out

    run._kf_patched = True
    cls.run = run
    log("patched Gfx950FusedIndexer.run")


# ------------------------------------------------------------------------------------------ import hook
_TARGETS = {}
if _ON_FUSED:
    # Newer sglang layout (after the upstream move of the gfx950 fused indexer module).
    _TARGETS["sglang.srt.layers.attention.dsa.gfx950_fused_indexer"] = [_patch_fused_indexer]
    # Older layout (sglang before upstream commit 693d333): without this line the switch is a silent no-op there.
    _TARGETS["sglang.kernels.ops.attention.dsa.hip_gfx950.fused_decode"] = [_patch_fused_indexer]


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
        log(f"installed: {['FUSED_INDEXER'] if _ON_FUSED else []}")
