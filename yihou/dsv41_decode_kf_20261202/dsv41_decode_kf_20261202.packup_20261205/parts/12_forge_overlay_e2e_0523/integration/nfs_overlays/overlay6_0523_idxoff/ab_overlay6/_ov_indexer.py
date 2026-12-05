"""KF overlay5 shim: DSA indexer (Forge dsv41_indexer_decode, HEAD 607d64c), for the offline tool3 A/B.

Same conventions as ab_overlay4/sitecustomize.py. The sitecustomize loads the commit's Forge entry module E
($KFOV_ROOT/src/dsv41_indexer_decode/indexer_decode.py). Importing it installs the checkout meta-path finder, so the
four editable modules resolve from the commit checkout under their image names:
    aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4(_rowgroup), sglang.kernels.ops.attention.dsv4.fp4_indexer_hip,
    sglang.kernels.ops.attention.dsv4.candidate_blocks_hip
(the entry raises if any of them was imported before it; load it before sglang.srt imports them). Then, for each site
module as it finishes executing (or at activation if already imported):

    install(m, E, hit)          m = sglang.srt.layers.attention.dsv4.low_ratio_backend_hip
    install_radix(r, E, hit)    r = sglang.srt.layers.attention.deepseek_v4_backend_hip_radix

Production call site (image sglang 5d521f0d2a): DeepseekV4HipRadixBackend._low_ratio_index_topk
(deepseek_v4_backend_hip_radix.py:3486) -> low_ratio_index_topk_hip_decode (low_ratio_backend_hip.py:356, decode and
target-verify) / low_ratio_index_topk_hip_extend (prefill). The radix module binds both names with `from ... import`,
so the patch replaces the module attributes in low_ratio_backend_hip (before radix's from-import when the hook runs at
low_ratio's exec) and install_radix re-binds radix's globals as a safety net. The DSpark draft (compress_ratio 0) has
no indexer, so at a tool3 decode step the indexer runs only in the target verify forward: T = 6 * B rows.

Routes of the patched low_ratio_index_topk_hip_decode:
  commit  forward_mode.is_target_verify(), backend.speculative_num_draft_tokens == 6 and pos rows == 6 * batch_size
          (the commit's workset shape: 6 verify rows per request, one page-table row, non-decreasing bounds):
    source  (candidate-source layer, two-level not collapsed by the candidate span, not also a consumer): the
            production chain logits -> select_candidate_blocks_hip -> topk_transform_paged_hip is handed to the
            commit's entry E.entry(chain) exactly as the Forge workset replays it (op_idx.py), so the entry's fusions
            apply (logits launch with block_max / candidate_lens: block maxima or identity candidates + selection
            lengths written by the logits kernel; top-512 within the 2048 candidate blocks when the row is wider than
            16384). The CandidateBlocks the entry's selection returns is captured (a recorder around
            E._FN["select_candidate_blocks_hip"]), page8-tabled as production does, and published to
            backend.candidate_masks. Hit key idx_source.
    plain / reindex / page8  the production body, whose module functions are the commit's (the entry runs those
            chains as the same single calls). Hit keys idx_plain, idx_reindex, idx_page8.
    identity rows (decode only; verify never takes it): production body, idx_identity.
  orig    anything else (pure decode rows, other draft widths, padded/mismatched rows, forward_batch None): the
          production body under a guard that makes the commit's two 6-row-per-request groupings unreachable
          (fp4_indexer_hip._ROWS_PER_REQUEST and candidate_blocks_hip._ROWS_PER_REQUEST set to 2**40 for the call;
          they read as `rows % _ROWS_PER_REQUEST == 0` and assume rows i*6..i*6+5 are one request). Hit key
          idx_orig_<reason>. low_ratio_index_topk_hip_extend (prefill) always takes the guarded production body
          (idx_extend).
NOTE (as in the smla shim): the guarded / production bodies still run the commit's module code (static_work plan,
uniform-row launch, identity candidate selection, page8 slot-pages top-k, whole-block loads); they are not the
image's kernels. A true image fallback is not possible in one process: the checkout replaces the modules by name.

Output contract kept: every route writes page_indices / raw_indices in place over the full 512 columns, valid
selections packed first and -1 after (topk_transform_paged_hip and the commit's _map_compact_selection_kernel,
incl. RAW_ONLY), rows unordered as production's topk_transform_paged_hip (production does not sort the source layer;
sort_output stays False). backend.candidate_masks is a CandidateBlocks with block_size 8 (+ page8 table on a page8
pool) like production. Counters run in Python, i.e. at eager warmup / graph capture, not per graph replay.
Deletes nothing.
"""
import os

RUN = ("dsv41_indexer_decode", "indexer_decode.py")
SITE = "sglang.srt.layers.attention.dsv4.low_ratio_backend_hip"
RADIX = "sglang.srt.layers.attention.deepseek_v4_backend_hip_radix"
FP4 = "sglang.kernels.ops.attention.dsv4.fp4_indexer_hip"
CB = "sglang.kernels.ops.attention.dsv4.candidate_blocks_hip"

ROWS_PER_REQUEST = 6        # verify rows per request the commit's workset (and its 6-row groupings) assume
NO_GROUP = 1 << 40          # _ROWS_PER_REQUEST value under the guard: rows % NO_GROUP != 0 for 0 < rows
# KFOV_IDX_SOURCE=0 keeps the production source-layer chain (module code only) for an ablation; default 1.
SOURCE_VIA_ENTRY = os.environ.get("KFOV_IDX_SOURCE", "1") != "0"


def classify(forward_batch, rows, draft_tokens):
    """('commit', '') or ('orig', reason). Pure; unit-testable on CPU."""
    if forward_batch is None:
        return "orig", "nofb"
    mode = forward_batch.forward_mode
    if not mode.is_target_verify():
        return "orig", "decode" if mode.is_decode() else "mode"
    if draft_tokens != ROWS_PER_REQUEST:
        return "orig", f"draft{draft_tokens}"
    bs = getattr(forward_batch, "batch_size", None)
    if bs is None or rows != ROWS_PER_REQUEST * bs:
        return "orig", f"rows{rows}_bs{bs}"
    return "commit", ""


def source_chain(logits_kwargs, seq_lens, page_table, page_indices, page_size, raw_indices, topk_blocks,
                 block_size):
    """The production source-layer chain in the Forge entry's chain format (kit/build/ops/op_idx.py): the logits
    call with keyword arguments only, the selection and the top-k consuming "__LOGITS__"; the top-k positional
    (6 args, no kwargs), as low_ratio_backend_hip calls it. "mutated" is unused here (outputs are in place)."""
    return {"logits": {"fn": "aiter_fp4_paged_mqa_logits", "args": [], "kwargs": dict(logits_kwargs)},
            "consumers": [
                {"fn": "select_candidate_blocks_hip", "args": ["__LOGITS__", seq_lens],
                 "kwargs": {"topk_blocks": topk_blocks, "block_size": block_size}, "mutated": []},
                {"fn": "topk_transform_paged_hip",
                 "args": ["__LOGITS__", seq_lens, page_table, page_indices, page_size, raw_indices],
                 "kwargs": {}, "mutated": []}]}


def _guard(mods):
    """Context: the commit's 6-row groupings off (production row layout not assumed) for one call."""
    class _G:
        def __enter__(self):
            self.saved = [(mod, mod._ROWS_PER_REQUEST) for mod in mods if hasattr(mod, "_ROWS_PER_REQUEST")]
            for mod, _ in self.saved:
                mod._ROWS_PER_REQUEST = NO_GROUP

        def __exit__(self, *exc):
            for mod, v in self.saved:
                mod._ROWS_PER_REQUEST = v
            return False
    return _G()


def _max_kv_len(backend):
    """sglang 1.0 names it max_kv_len; 0.5.23 (297e54fd) max_context_len (same value: the rowgroup table width source)."""
    return backend.max_kv_len if hasattr(backend, "max_kv_len") else backend.max_context_len


def _check_bindings(m, E):
    """The site must hold the commit's functions (it was imported after the entry); else fail the run loudly."""
    bad = [n for n in ("aiter_fp4_paged_mqa_logits", "select_candidate_blocks_hip", "topk_transform_paged_hip",
                       "topk_within_candidate_blocks_hip", "topk_within_candidate_blocks_page8")
           if getattr(m, n) is not getattr(E._fp4 if n.startswith("aiter_fp4") else E._cb, n)]
    if bad:
        raise RuntimeError(f"kfov indexer: {m.__name__} holds image functions {bad} (imported before the entry)")


def install(m, E, hit):
    """Replace m.low_ratio_index_topk_hip_decode / _extend (m = low_ratio_backend_hip, imported after E)."""
    import sys

    _check_bindings(m, E)
    mods = [sys.modules[FP4], sys.modules[CB]]
    orig_decode = m.low_ratio_index_topk_hip_decode
    orig_extend = m.low_ratio_index_topk_hip_extend

    sel_fn = E._FN["select_candidate_blocks_hip"]
    if getattr(sel_fn, "_kfov_recorder", False):
        raise RuntimeError("kfov indexer: install() called twice on one entry")
    last = []

    def select_recorder(*a, **k):   # the entry's selection, recorded to publish its CandidateBlocks
        ret = sel_fn(*a, **k)
        last.append(ret)
        return ret
    select_recorder._kfov_recorder = True
    E._FN["select_candidate_blocks_hip"] = select_recorder

    def low_ratio_index_topk_hip_decode(backend, layer, x, q_lora, pos, forward_batch=None):
        route, why = classify(forward_batch, pos.shape[0], getattr(backend, "speculative_num_draft_tokens", None))
        if route == "orig":
            hit(f"idx_orig_{why}")
            with _guard(mods):
                return orig_decode(backend, layer, x, q_lora, pos, forward_batch=forward_batch)
        ratio = layer.compress_ratio
        if m.low_ratio_decode_rows_are_identity(backend, forward_batch, ratio):
            hit("idx_identity")
            return orig_decode(backend, layer, x, q_lora, pos, forward_batch=forward_batch)
        indexer = layer.indexer
        pool = backend.token_to_kv_pool
        page8 = pool.low_ratio_index_k_page8(layer.layer_id)
        two_level = indexer.is_candidate_source or indexer.uses_candidates
        if two_level and m.low_ratio_decode_rows_fit_candidate_span(backend, forward_batch):
            two_level = False   # the production body repeats this decision (and clears candidate_masks)
        if not (two_level and indexer.is_candidate_source and not indexer.uses_candidates) or not SOURCE_VIA_ENTRY:
            hit("idx_plain" if not two_level else
                "idx_source_module" if indexer.is_candidate_source and not indexer.uses_candidates else
                "idx_page8" if page8 else "idx_reindex")
            return orig_decode(backend, layer, x, q_lora, pos, forward_batch=forward_batch)

        # candidate-source layer: the commit's entry on the production chain
        hit("idx_source")
        metadata = backend.forward_metadata
        core = metadata.core_metadata
        im = metadata.low_ratio_indexer_metadata(ratio)
        assert im is not None, f"no decode indexer metadata for {ratio = }"
        q_fp4, q_scale, weights = m._indexer_inputs(layer, x, q_lora, pos)
        logits_kwargs = dict(
            q_fp4=q_fp4,
            q_scale=q_scale,
            k_payload=pool.get_index_k_fp4_payload_buffer(layer.layer_id),
            k_scale=pool.get_index_k_fp4_scale_buffer(layer.layer_id),
            weights=weights,
            page_table=im.page_table,
            c4_seq_lens=im.compressed_seq_lens,
            weight_scale=1.0,
            page_table_bucket=m.LOW_RATIO_PAGE_TABLE_BUCKET,
            is_decode=True,
            decode_workspace=metadata.fp4_low_ratio_decode_workspaces.get(ratio),
            page8=page8,
            rowgroup_table_columns=m.rowgroup_table_columns(_max_kv_len(backend), ratio,
                                                            m.LOW_RATIO_PAGE_TABLE_BUCKET),
        )
        seq_lens = im.compressed_seq_lens
        chain = source_chain(logits_kwargs, seq_lens, im.page_table, core.sparse_page_indices(ratio),
                             im.compressed_page_size, core.sparse_raw_indices(ratio),
                             indexer.candidate_topk_blocks, indexer.candidate_block_size)
        del last[:]
        E.entry(chain)
        assert len(last) == 1, f"kfov indexer: the entry ran the selection {len(last)} times"
        candidates = last.pop()
        if page8:
            candidates = m.with_candidate_page8_table(candidates, seq_lens, im.page_table,
                                                      page_size=im.compressed_page_size)
        backend.candidate_masks = candidates

    def low_ratio_index_topk_hip_extend(backend, layer, x, q_lora, pos, forward_batch):
        hit("idx_extend")
        with _guard(mods):
            return orig_extend(backend, layer, x, q_lora, pos, forward_batch)

    m._kfov_idx_orig = (orig_decode, orig_extend)
    m.low_ratio_index_topk_hip_decode = low_ratio_index_topk_hip_decode
    m.low_ratio_index_topk_hip_extend = low_ratio_index_topk_hip_extend
    return low_ratio_index_topk_hip_decode


def install_radix(r, E, hit):
    """Re-bind the radix backend's from-imported names to the patched functions (no-op if already bound)."""
    import sys

    m = sys.modules.get(SITE)
    if m is None or not hasattr(m, "_kfov_idx_orig"):
        raise RuntimeError("kfov indexer: radix backend loaded but low_ratio_backend_hip is not patched")
    for n in ("low_ratio_index_topk_hip_decode", "low_ratio_index_topk_hip_extend"):
        if getattr(r, n) is not getattr(m, n):
            hit(f"idx_radix_rebind_{n.rsplit('_', 1)[-1]}")
            setattr(r, n, getattr(m, n))
