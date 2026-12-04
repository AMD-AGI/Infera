"""CPU unit test of _ov_indexer against the reconstructed 607d64c entry (ab_overlay5/_ov_indexer_recon/indexer_decode.py:
the base entry + the 4 round-2 patches applied with git apply; the aiter kernel file is not reconstructed). The entry's
checkout install and kernel imports are stubbed with recorders, so this checks routing, the chain handed to the entry,
the entry's fused kwargs, the published candidates and the 6-row guard only (no kernels run).
Usage: python3 test_ov_indexer.py"""
import ast
import os
import sys
import types
from typing import NamedTuple, Optional

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import _ov_indexer as X  # noqa: E402

CALLS = []


class CandidateBlocks(NamedTuple):
    ids: torch.Tensor
    compact_lens: torch.Tensor
    compact_page_table: torch.Tensor
    compact_page_size: int
    block_size: int
    page8: Optional[object] = None


W = {"width": 40000}


def fake_logits(*a, block_max=False, candidate_lens=None, **kw):
    rows = kw["q_fp4"].shape[0]
    logits = torch.zeros(rows, W["width"])
    CALLS.append(("logits", dict(block_max=block_max, cand_lens=candidate_lens is not None and candidate_lens is kw[
        "c4_seq_lens"])))
    if not block_max:
        return logits
    nb = -(-W["width"] // 8)
    if nb > 2048:
        lens3 = (torch.zeros(rows, dtype=torch.int32), torch.zeros(rows, dtype=torch.int32),
                 torch.zeros(rows, 1, dtype=torch.int32))
        return logits, (torch.zeros(rows, nb), lens3)
    return logits, (torch.zeros(rows, 2048, dtype=torch.int32), torch.zeros(rows, dtype=torch.int32),
                    torch.zeros(rows, 1, dtype=torch.int32))


def fake_select(logits, seq_lens, *, topk_blocks, block_size, block_scores=None, identity=None, block_lens=None):
    CALLS.append(("select", dict(bs=block_scores is not None, ident=identity is not None, bl=block_lens is not None)))
    rows = logits.shape[0]
    return CandidateBlocks(torch.zeros(rows, topk_blocks, dtype=torch.int32), torch.zeros(rows, dtype=torch.int32),
                           torch.zeros(rows, 1, dtype=torch.int32), 16384, block_size)


def fake_topk(scores, seq_lens, page_table, page_indices, page_size, raw_indices):
    CALLS.append(("topk", dict(full=scores.shape[1])))


def fake_within(logits, seq_lens, candidates, *, page_table, page_size, page_indices, raw_indices, sort_output=False):
    CALLS.append(("within", dict(sort=sort_output, pi=page_indices.shape, raw=raw_indices is not None)))


def fake_page8(**kw):
    CALLS.append(("page8", {}))


def load_entry():
    path = os.path.join(HERE, "_ov_indexer_recon", "indexer_decode.py")
    tree = ast.parse(open(path).read())
    body = []
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and getattr(
                node.value.func, "id", "") == "_install_checkout_modules":
            continue
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("sglang."):
            continue
        body.append(node)
    tree.body = body
    cb = types.ModuleType(X.CB)
    cb.CandidateBlocks = CandidateBlocks
    cb.topk_transform_paged_hip = fake_topk
    cb.select_candidate_blocks_hip = fake_select
    cb.topk_within_candidate_blocks_hip = fake_within
    cb.topk_within_candidate_blocks_page8 = fake_page8
    cb._ROWS_PER_REQUEST = 6
    fp4 = types.ModuleType(X.FP4)
    fp4.aiter_fp4_paged_mqa_logits = fake_logits
    fp4._ROWS_PER_REQUEST = 6
    sys.modules[X.CB], sys.modules[X.FP4] = cb, fp4
    E = types.ModuleType("E")
    E.__file__ = path
    E._cb, E._fp4 = cb, fp4
    exec(compile(tree, "entry", "exec"), E.__dict__)
    return E, cb, fp4


class Mode:
    def __init__(self, v):
        self.v = v

    def is_target_verify(self):
        return self.v == "verify"

    def is_decode(self):
        return self.v == "decode"


def fake_m(E, cb, fp4):
    m = types.ModuleType(X.SITE)
    for n in ("topk_transform_paged_hip", "select_candidate_blocks_hip", "topk_within_candidate_blocks_hip",
              "topk_within_candidate_blocks_page8"):
        setattr(m, n, getattr(cb, n))
    m.aiter_fp4_paged_mqa_logits = fp4.aiter_fp4_paged_mqa_logits
    m.FIT = [False]
    m.low_ratio_decode_rows_are_identity = lambda b, fb, r: False
    m.low_ratio_decode_rows_fit_candidate_span = lambda b, fb: m.FIT[0]
    m._indexer_inputs = lambda layer, x, ql, pos: (torch.zeros(pos.shape[0], 32, 64), torch.zeros(pos.shape[0], 32),
                                                   torch.zeros(pos.shape[0], 32))
    m.LOW_RATIO_PAGE_TABLE_BUCKET = 4
    m.rowgroup_table_columns = lambda mk, r, b: 64
    m.with_candidate_page8_table = lambda c, sl, pt, *, page_size: c._replace(page8="P8")

    def orig_decode(backend, layer, x, q_lora, pos, forward_batch=None):
        CALLS.append(("orig_decode", dict(rpr=(fp4._ROWS_PER_REQUEST, cb._ROWS_PER_REQUEST))))

    def orig_extend(backend, layer, x, q_lora, pos, forward_batch):
        CALLS.append(("orig_extend", dict(rpr=(fp4._ROWS_PER_REQUEST, cb._ROWS_PER_REQUEST))))
    m.low_ratio_index_topk_hip_decode, m.low_ratio_index_topk_hip_extend = orig_decode, orig_extend
    return m


def backend_layer(rows, source=True, uses=False, page8=True):
    im = types.SimpleNamespace(page_table=torch.zeros(rows, 64, dtype=torch.int32),
                               compressed_seq_lens=torch.full((rows,), 30000, dtype=torch.int32),
                               compressed_page_size=64)
    core = types.SimpleNamespace(sparse_page_indices=lambda r: PI, sparse_raw_indices=lambda r: RAW)
    PI = torch.full((rows, 512), -1, dtype=torch.int32)
    RAW = torch.full((rows, 512), -1, dtype=torch.int32)
    md = types.SimpleNamespace(core_metadata=core, low_ratio_indexer_metadata=lambda r: im,
                               fp4_low_ratio_decode_workspaces={1: "WS"})
    pool = types.SimpleNamespace(get_index_k_fp4_payload_buffer=lambda i: "KP", get_index_k_fp4_scale_buffer=lambda i: "KS",
                                 low_ratio_index_k_page8=lambda i: page8)
    backend = types.SimpleNamespace(token_to_kv_pool=pool, forward_metadata=md, speculative_num_draft_tokens=6,
                                    max_kv_len=131072, candidate_masks="UNSET")
    ix = types.SimpleNamespace(is_candidate_source=source, uses_candidates=uses, candidate_topk_blocks=2048,
                               candidate_block_size=8)
    layer = types.SimpleNamespace(compress_ratio=1, indexer=ix, layer_id=20)
    return backend, layer


def run():
    E, cb, fp4 = load_entry()
    m = fake_m(E, cb, fp4)
    hits = {}

    def hit(k):
        hits[k] = hits.get(k, 0) + 1
    fn = X.install(m, E, hit)
    assert m.low_ratio_index_topk_hip_decode is fn
    fails = []

    def case(name, cond):
        print(("ok  " if cond else "FAIL") + " " + name)
        if not cond:
            fails.append(name)

    fbv = types.SimpleNamespace(forward_mode=Mode("verify"), batch_size=8)
    # 1. source layer, page8 pool, rows wider than the 16384 cap: block maxima + lengths fused, top-k within candidates
    W["width"] = 40000
    CALLS.clear()
    b, l = backend_layer(48)
    fn(b, l, None, None, torch.zeros(48), forward_batch=fbv)
    kinds = [c[0] for c in CALLS]
    case("source>cap: chain logits->select->within", kinds == ["logits", "select", "within"])
    case("source>cap: logits block_max + candidate_lens", CALLS[0][1] == dict(block_max=True, cand_lens=True))
    case("source>cap: select got block_scores + block_lens", CALLS[1][1] == dict(bs=True, ident=False, bl=True))
    case("source>cap: within unsorted, raw written", CALLS[2][1]["sort"] is False and CALLS[2][1]["raw"])
    case("source>cap: candidates published with page8 table",
         isinstance(b.candidate_masks, CandidateBlocks) and b.candidate_masks.page8 == "P8"
         and b.candidate_masks.block_size == 8)
    # 2. source layer at or below the cap: identity candidates from the logits launch, full paged top-k
    W["width"] = 8192
    CALLS.clear()
    b, l = backend_layer(48, page8=False)
    fn(b, l, None, None, torch.zeros(48), forward_batch=fbv)
    kinds = [c[0] for c in CALLS]
    case("source<=cap: logits->select(identity)->topk", kinds == ["logits", "select", "topk"]
         and CALLS[1][1] == dict(bs=False, ident=True, bl=False))
    case("source<=cap: no page8 table on a non-page8 pool", b.candidate_masks.page8 is None)
    # 3. covered non-source layers: production body, no guard
    for name, kw in (("plain", dict(source=False, uses=False)), ("page8", dict(source=False, uses=True)),
                     ("reindex", dict(source=False, uses=True, page8=False))):
        CALLS.clear()
        b, l = backend_layer(48, **kw)
        fn(b, l, None, None, torch.zeros(48), forward_batch=fbv)
        case(f"{name}: production body, 6-row groupings on", CALLS == [("orig_decode", dict(rpr=(6, 6)))])
    # 4. source collapsed by the candidate span -> production body
    m.FIT[0] = True
    CALLS.clear()
    b, l = backend_layer(48)
    fn(b, l, None, None, torch.zeros(48), forward_batch=fbv)
    case("fit span: production body", CALLS == [("orig_decode", dict(rpr=(6, 6)))])
    m.FIT[0] = False
    # 5. fallbacks: pure decode rows, row mismatch, other draft width, no forward batch -> guarded body
    for name, fb, rows, dt in (("decode", types.SimpleNamespace(forward_mode=Mode("decode"), batch_size=48), 48, 6),
                               ("rows", fbv, 47, 6), ("draft", fbv, 48, 4), ("nofb", None, 48, 6)):
        CALLS.clear()
        b, l = backend_layer(rows)
        b.speculative_num_draft_tokens = dt
        fn(b, l, None, None, torch.zeros(rows), forward_batch=fb)
        case(f"fallback {name}: guarded production body",
             CALLS == [("orig_decode", dict(rpr=(X.NO_GROUP, X.NO_GROUP)))])
        case(f"fallback {name}: guard restored", fp4._ROWS_PER_REQUEST == 6 and cb._ROWS_PER_REQUEST == 6)
    # 6. extend always guarded
    CALLS.clear()
    m.low_ratio_index_topk_hip_extend(*backend_layer(48), None, None, torch.zeros(48), fbv)
    case("extend: guarded", CALLS == [("orig_extend", dict(rpr=(X.NO_GROUP, X.NO_GROUP)))])
    # 7. radix re-bind
    sys.modules[X.SITE] = m
    r = types.SimpleNamespace(low_ratio_index_topk_hip_decode=m._kfov_idx_orig[0],
                              low_ratio_index_topk_hip_extend=m._kfov_idx_orig[1])
    X.install_radix(r, E, hit)
    case("radix rebound", r.low_ratio_index_topk_hip_decode is fn
         and r.low_ratio_index_topk_hip_extend is m.low_ratio_index_topk_hip_extend)
    # 8. twice -> refuse; image bindings -> refuse
    try:
        X.install(m, E, hit)
        case("second install refused", False)
    except RuntimeError:
        case("second install refused", True)
    m2 = fake_m(E, cb, fp4)
    m2.select_candidate_blocks_hip = lambda *a, **k: None
    try:
        X._check_bindings(m2, E)
        case("image binding refused", False)
    except RuntimeError:
        case("image binding refused", True)
    print("hits", hits)
    print("FAILED" if fails else "ALL OK", fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(run())
