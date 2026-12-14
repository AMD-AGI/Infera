# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""Excerpt of the drop-in SGLang overlay that put the KF DCP indexer into the live decode, plus the capture hook that
recorded real inputs. Desensitized and renamed (module `infera_kernels`, switches `INFERA_KERNEL_*`, log prefix
[infera-kernels]), following the published kernel catalog's redaction; the logic is the one that ran (sglang 93034eba91,
a v0.5.22-based tree). Not runnable alone: helpers shared with the other kernels are reduced to what this path needs.

How it is loaded: a sitecustomize.py first on PYTHONPATH executes the distribution's sitecustomize, then, if any
INFERA_KERNEL_* switch (or the capture dir) is set, imports this module and calls install(). install() puts a meta-path
finder in front of sys.meta_path; when a target module is imported, its loader runs the module and then the patch
functions, i.e. before any `from ... import` elsewhere binds the original names.

Switches used for this kernel:
  INFERA_KERNEL_DCP_INDEXER=1        replace Indexer._dcp_split_decode_topk (TARGET_VERIFY only, gated)
  INFERA_KERNEL_CHECK=1 (default)    first eligible eager call also runs the original and logs set equality
  INFERA_KERNEL_DUMP_DCP_IDX=<dir>   capture real inputs on DCP rank 0, one layer (run decode with --disable-cuda-graph)
  INFERA_KERNEL_DUMP_{SKIP,EVERY,MAX,LAYER}  capture schedule (harness defaults used: 500 / 100 / 24 / 10)
"""

import importlib.abc
import importlib.util
import os
import sys
import threading

_ON = {k: os.environ.get(f"INFERA_KERNEL_{k}", "0") == "1" for k in ("INDEXER", "DCP_INDEXER")}
_CHECK = os.environ.get("INFERA_KERNEL_CHECK", "1") == "1"
_HERE = os.path.dirname(os.path.abspath(__file__))
_stats = {}
FORCE_ORIG = False  # tests: route every call to the original (kernel-level A/B in one process)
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


# ---- forward mode: the candidate was validated on TARGET_VERIFY rows only (T = 6 x bs, one query token per row).
# The entry point does not see the forward mode, so the caller one level up (Indexer._get_topk_paged) records it.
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


def _patch_indexer_mode(mod):
    _wrap_mode(mod.Indexer, "_get_topk_paged", "indexer")
    log("patched Indexer._get_topk_paged (mode)")


# ---- DCP4 split indexer: KF logits over the owned pages + KF local top-2048/pack, the REAL all_gather over the DCP
# group, KF merge + slot transform. kf_dcp_indexer.py = the KF candidate file (iter 4, 09f754e5).
_kf_dcpi = None


def _patch_dcp_indexer(mod):
    cls = mod.Indexer
    orig = cls._dcp_split_decode_topk
    envs = mod.envs
    checked = []

    def _dcp_split_decode_topk(
        self, q_fp8, kv_cache_fp8, weights, lens, block_tables, page_size, metadata, layer_id
    ):
        global _kf_dcpi
        rows = q_fp8.shape[0]
        group = mod.get_parallel().dcp_group
        ok = (
            not FORCE_ORIG
            and "dcp_indexer" not in _disabled
            and _verify("indexer")
            and page_size == 64
            and group.world_size == 4
            and self.index_topk == 2048
            and q_fp8.dim() == 3
            and envs.SGLANG_DSA_FUSE_TOPK.get()
            and not metadata.force_unfused_topk
            and envs.SGLANG_DSA_DCP_SPLIT_INDEXER_TRITON.get()
            and lens.dtype.itemsize == 4
        )
        if _count(f"dcp_indexer:{ok}:{rows}", 1):
            log(
                f"dcp_indexer rows={rows} kv={kv_cache_fp8.dtype}{tuple(kv_cache_fp8.shape)} -> "
                f"{'KF' if ok else 'orig'}{' (capture)' if _capturing() else ''}"
            )
        a = (q_fp8, kv_cache_fp8, weights, lens, block_tables, page_size, metadata, layer_id)
        if not ok:
            return orig(self, *a)

        def kf():
            global _kf_dcpi
            if _kf_dcpi is None:
                _kf_dcpi = _load("kf_dcp_indexer")
            from sglang.srt.layers.attention.dsa.dsa_dcp_split_indexer import (
                OWNED_INPUTS_CACHE,
                owned_inputs,
            )

            w, r = group.world_size, group.rank_in_group
            tabs, lns = owned_inputs(
                OWNED_INPUTS_CACHE,
                metadata=metadata.attn_metadata,
                layer_id=layer_id,
                block_tables=block_tables,
                lens=lens,
                page=page_size,
                w=w,
                r=r,
            )
            lns = lns.to(torch.int32) if lns.dtype != torch.int32 else lns
            logits = _kf_dcpi._dcp_logits(
                q_fp8, kv_cache_fp8, weights, lns, tabs, tabs.shape[1] * page_size
            )
            pack = _kf_dcpi.local_topk_pack(logits, lns, 2048, page_size, w, r)
            g = group.all_gather(pack, dim=0)  # [2 * w, rows, 2048], rank order
            return _kf_dcpi.merge2_candidates_triton(
                g[0:2].contiguous(), g[2:], w, 2048, block_tables, page_size
            )

        import torch

        out = _guard("dcp_indexer", kf, lambda: orig(self, *a))
        if _CHECK and not checked and not _capturing():
            checked.append(1)
            try:
                ref = orig(self, *a)
                same = sum(
                    int(torch.equal(torch.sort(ref[i]).values, torch.sort(out[i]).values))
                    for i in range(rows)
                )
                log(f"CHECK dcp_indexer rows={rows}: identical slot sets in {same}/{rows} rows")
            except Exception as e:  # a failed comparison must never take the server down
                log(f"CHECK failed: {type(e).__name__}: {e}")
        return out

    cls._dcp_split_decode_topk = _dcp_split_decode_topk
    log("patched Indexer._dcp_split_decode_topk")


# ---- capture of REAL inputs (TARGET_VERIFY only, DCP rank 0, one chosen layer). Python hooks do not run under CUDA
# graph replay, so the capture round runs the decode with --disable-cuda-graph (its speed is not a perf number).
_DUMP_DIR = os.environ.get("INFERA_KERNEL_DUMP_DCP_IDX", "")
_DUMP = dict(seen=0, saved=0, pool=False)


def _patch_dcp_dump(mod):
    cls = mod.Indexer
    orig = cls._dcp_split_decode_topk
    skip = int(os.environ.get("INFERA_KERNEL_DUMP_SKIP", "2000"))
    every = int(os.environ.get("INFERA_KERNEL_DUMP_EVERY", "200"))
    nmax = int(os.environ.get("INFERA_KERNEL_DUMP_MAX", "24"))
    layer_sel = int(os.environ.get("INFERA_KERNEL_DUMP_LAYER", "10"))

    def _dcp_split_decode_topk(
        self, q_fp8, kv_cache_fp8, weights, lens, block_tables, page_size, metadata, layer_id
    ):
        try:
            group = mod.get_parallel().dcp_group
            if (
                group.rank_in_group == 0
                and layer_id == layer_sel
                and _verify("indexer")
                and not _capturing()
                and _DUMP["saved"] < nmax
            ):
                _DUMP["seen"] += 1
                if _DUMP["seen"] > skip and (_DUMP["seen"] - skip) % every == 1:
                    import torch

                    os.makedirs(_DUMP_DIR, exist_ok=True)
                    if not _DUMP["pool"]:
                        torch.save(
                            kv_cache_fp8.detach().cpu(), f"{_DUMP_DIR}/kvpool.L{layer_id}.pt"
                        )
                        _DUMP["pool"] = True
                    torch.save(
                        dict(
                            q=q_fp8.detach().cpu(),
                            w=weights.detach().cpu(),
                            lens=lens.detach().cpu(),
                            bt=block_tables.detach().cpu(),
                            page=page_size,
                            layer=layer_id,
                            rows=q_fp8.shape[0],
                        ),
                        f"{_DUMP_DIR}/call.{_DUMP['saved']:03d}.pt",
                    )
                    _DUMP["saved"] += 1
                    log(
                        f"DUMP dcp_indexer call {_DUMP['saved']} rows={q_fp8.shape[0]} -> {_DUMP_DIR}"
                    )
        except Exception as e:
            log(f"DUMP failed: {type(e).__name__}: {e}")
        return orig(
            self, q_fp8, kv_cache_fp8, weights, lens, block_tables, page_size, metadata, layer_id
        )

    cls._dcp_split_decode_topk = _dcp_split_decode_topk
    log(f"patched Indexer._dcp_split_decode_topk (DUMP -> {_DUMP_DIR}, layer {layer_sel})")


# ---- import hook
_IDX = "sglang.srt.layers.attention.dsa.dsa_indexer"
_TARGETS = {}
if _ON["DCP_INDEXER"]:
    _TARGETS.setdefault(_IDX, []).extend(
        [_patch_dcp_indexer, _patch_indexer_mode] if not _ON["INDEXER"] else [_patch_dcp_indexer]
    )
if _DUMP_DIR:  # capture runs with the KF paths off; installed last so it wraps whatever is in place
    _TARGETS.setdefault(_IDX, [])
    if _patch_indexer_mode not in _TARGETS[_IDX]:
        _TARGETS[_IDX].append(_patch_indexer_mode)
    _TARGETS[_IDX].append(_patch_dcp_dump)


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
        log(f"installed: {sorted(k for k, v in _ON.items() if v)}")
