# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""Indexer part of the runtime overlay that dropped the KF indexer candidate into SGLang (decode leg only).

Desensitized EXTRACT of the historical overlay module (the sparse-MLA / MoE / DCP / fused-indexer parts and the
import-hook plumbing are omitted). Renamed for publication: module `infera_kernels`, switches `INFERA_KERNEL_*`,
log prefix `[infera-kernels]` (the historical names differed; the logic below is unchanged).

How it is loaded: `sitecustomize.py` on PYTHONPATH chains the distribution's own sitecustomize, then installs a
meta-path finder that wraps the loaders of the target sglang modules and runs the patch functions right after the
module is imported (before any `from ... import` binds the names):

  INFERA_KERNEL_INDEXER=1 ->
    sglang.srt.layers.attention.dsa.dsa_indexer    : _patch_indexer_logits, _patch_indexer_mode
    sglang.srt.layers.attention.dsa.dsa_topk_backend: _patch_indexer_topk

`kf_indexer.py` (loaded by `_kfi()`) is byte-identical to the KF campaign's best file (iter 15, commit c2cacf5f;
md5 00665196...). Target: sglang v0.5.21 (11bfd868) and the v0.5.22-based stack used for the e2e A/B.
"""

import os
import sys
import threading

FORCE_ORIG = False  # kernel-level A/B in one process (kbench.py sets it)
_CHECK = os.environ.get("INFERA_KERNEL_CHECK", "1") == "1"
_disabled = set()  # kernels whose KF path raised once: original from then on
_stats = {}
_mode = threading.local()


def log(msg):
    print(f"[infera-kernels] pid={os.getpid()} {msg}", file=sys.stderr, flush=True)


def _count(key, limit=3):
    n = _stats.get(key, 0) + 1
    _stats[key] = n
    return n <= limit


def _capturing():
    import torch

    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _guard(kind, fn, fallback):
    """Run the KF path; on any exception log it once, disable this kernel and run the original."""
    try:
        return fn()
    except Exception as e:
        _disabled.add(kind)
        log(f"KF {kind} RAISED {type(e).__name__}: {e} -> disabled, using the original from now on")
        return fallback()


def _kfi():
    """Load kf_indexer.py (the KF candidate) from this directory once."""
    ...  # importlib.util.spec_from_file_location(...) in the full module


# ---------------------------------------------------------------------------------------------- forward mode
# The candidate was validated only on TARGET_VERIFY rows (T = 6 * bs, one query token per row, row-expanded
# page tables). Its entry points do not see the forward mode, so the caller one level up records it:
# Indexer._get_topk_paged is also reached by DECODE and DRAFT_EXTEND, which must stay on the original
# (2026-10-23: a non-verify rows=82 call into the KF top-k faulted the GPU).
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


# ------------------------------------------------------------------------------------------------- indexer
INDEXER_MAX_ROWS = 128  # kf_indexer._RMAX (asserted on the host inside the candidate)


def _patch_indexer_logits(mod):
    orig = mod.aiter_paged_mqa_logits
    if orig is None:
        log("dsa_indexer.aiter_paged_mqa_logits is None (no aiter); not patched")
        return
    checked = []

    def aiter_paged_mqa_logits(
        q_fp8,
        kv_cache_fp8,
        weights,
        seq_lens,
        block_tables,
        max_seq_len,
        *,
        preshuffle,
        kv_block_size,
    ):
        rows = q_fp8.shape[0]
        ok = (
            not FORCE_ORIG
            and "logits" not in _disabled
            and _verify("indexer")
            and preshuffle
            and kv_block_size == 64
            and rows <= INDEXER_MAX_ROWS
            and q_fp8.dim() == 3
            and block_tables.shape[0] == rows
            and seq_lens.numel() == rows
        )
        if _count(f"logits:{ok}:{rows}", 1):
            log(
                f"indexer_logits rows={rows} q={tuple(q_fp8.shape)} max_seq_len={max_seq_len} -> "
                f"{'KF' if ok else 'orig'}{' (capture)' if _capturing() else ''}"
            )
        if not ok:
            return orig(
                q_fp8,
                kv_cache_fp8,
                weights,
                seq_lens,
                block_tables,
                max_seq_len,
                preshuffle=preshuffle,
                kv_block_size=kv_block_size,
            )
        out = _guard(
            "logits",
            lambda: _kfi().aiter_paged_mqa_logits(
                q_fp8,
                kv_cache_fp8,
                weights,
                seq_lens,
                block_tables,
                max_seq_len,
                preshuffle=preshuffle,
                kv_block_size=kv_block_size,
            ),
            lambda: orig(
                q_fp8,
                kv_cache_fp8,
                weights,
                seq_lens,
                block_tables,
                max_seq_len,
                preshuffle=preshuffle,
                kv_block_size=kv_block_size,
            ),
        )
        if (
            _CHECK and not checked and not _capturing()
        ):  # first eager call = sglang's pre-capture warm-up
            checked.append(1)
            try:
                import torch

                ref = orig(
                    q_fp8,
                    kv_cache_fp8,
                    weights,
                    seq_lens,
                    block_tables,
                    max_seq_len,
                    preshuffle=preshuffle,
                    kv_block_size=kv_block_size,
                )
                # compare only the valid [0, L) prefix of every row (the rest is never read by top-k)
                L = seq_lens.reshape(-1).long()
                col = torch.arange(ref.shape[1], device=ref.device)[None, :]
                m = col < L[:, None]
                d = (ref[m] - out[m]).abs()
                log(
                    f"CHECK indexer_logits rows={rows}: valid={int(m.sum())} "
                    f"maxabs={d.max().item() if d.numel() else 0:.4g} exact={bool(torch.equal(ref[m], out[m]))}"
                )
            except Exception as e:  # a failed comparison must never take the server down
                log(f"CHECK failed: {type(e).__name__}: {e}")
        return out

    mod.aiter_paged_mqa_logits = aiter_paged_mqa_logits
    log("patched dsa_indexer.aiter_paged_mqa_logits")


def _patch_indexer_topk(mod):
    cls = mod.DSATopKBackend
    orig = cls.topk_transform
    envs = mod.envs
    PAGED = mod.TopkTransformMethod.PAGED
    checked = []

    def topk_transform(
        self,
        logits,
        lengths,
        topk,
        topk_transform_method,
        attn_metadata,
        cu_seqlens_q_topk=None,
        topk_indices_offset=None,
        row_starts=None,
        batch_idx_list=None,
        force_unfused_topk=False,
    ):
        rows = logits.shape[0]
        ok = (
            not FORCE_ORIG
            and "topk" not in _disabled
            and envs.SGLANG_DSA_FUSE_TOPK.get()
            and not force_unfused_topk
            and self.is_sgl_kernel()
            and not self.should_use_topk_v2()  # engages only with SGLANG_OPT_USE_TOPK_V2=false
            and topk_transform_method == PAGED
            and row_starts is None
            and batch_idx_list is None
            and topk == 2048
            and rows <= INDEXER_MAX_ROWS
            and lengths.shape[0] == rows
            and logits.dtype.is_floating_point
            and logits.stride(1) == 1
            and getattr(attn_metadata, "page_table_1", None) is not None
            and attn_metadata.page_table_1.shape[0]
            == rows  # row-expanded table (TARGET_VERIFY layout)
            and _verify("indexer")
        )
        if _count(f"topk:{ok}:{rows}", 1):
            log(
                f"indexer_topk rows={rows} method={topk_transform_method} v2={self.should_use_topk_v2()} -> "
                f"{'KF' if ok else 'orig'}{' (capture)' if _capturing() else ''}"
            )
        args = (
            logits,
            lengths,
            topk,
            topk_transform_method,
            attn_metadata,
            cu_seqlens_q_topk,
            topk_indices_offset,
            row_starts,
            batch_idx_list,
            force_unfused_topk,
        )
        if not ok:
            return orig(self, *args)
        pt1 = attn_metadata.page_table_1
        out = _guard(
            "topk",
            lambda: _kfi().topk_transform_fused(logits, lengths, pt1, cu_seqlens_q_topk, topk),
            lambda: orig(self, *args),
        )
        if _CHECK and not checked and not _capturing():
            checked.append(1)
            try:
                import torch

                ref = orig(self, *args)
                same = sum(
                    int(torch.equal(torch.sort(ref[r]).values, torch.sort(out[r]).values))
                    for r in range(rows)
                )
                log(f"CHECK indexer_topk rows={rows}: identical index sets in {same}/{rows} rows")
            except Exception as e:  # a failed comparison must never take the server down
                log(f"CHECK failed: {type(e).__name__}: {e}")
        return out

    cls.topk_transform = topk_transform
    log("patched DSATopKBackend.topk_transform")
