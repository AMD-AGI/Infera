"""CPU-only checks for patches-fp4idx (no torch needed).

Pulls the pure-Python pieces out of the SGLang sources with ``ast`` (the modules
themselves import torch) and checks:

1. PD pointer pairing for a PP4 prefill (SGLANG_PP_LAYER_PARTITION=20,20,20,18)
   against a PP1 decode, DSA state lists [payload x L, scale x L, draft]:
   the base positional slice mis-pairs FP4 entries; the layer-id pairing this
   patch publishes (DSATokenToKVPool.get_dsa_state_layer_ids) pairs every
   payload/scale/draft entry with the same kind and layer on decode, and writes
   each live decode entry exactly once.
2. The FP8 layout (no layer ids) still pairs correctly with the old slice, so
   the patch leaves the FP8 path alone.
3. _indexer_is_draft: GLM target layers vs the NextN "decoder" layer.
4. _packed_index_k_matches_target: FP4 target + FP8 draft -> no HiCache packing.
5. Pool sizing: decode KV tokens per rank, FP8 vs FP4 target index-K.

Run:  python3 tests/test_fp4idx_cpu.py [--sglang /path/to/sglang/checkout]
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import textwrap
import types
from collections import deque
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
PATCHES = HERE.parent
BASE_COMMIT = "22b626be16"
GLM_CONFIG = Path("/shared_nfs/huggingface_models/amd/GLM-5.2-MXFP4/config.json")


def _git_show(repo: Path, path: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "show", f"{BASE_COMMIT}:python/sglang/{path}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _extract(source: str, names: Sequence[str], cls: Optional[str] = None) -> str:
    """Source text of top-level functions ``names`` (or methods of class ``cls``)."""
    tree = ast.parse(source)
    body = tree.body
    if cls is not None:
        body = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls
        ).body
    out = []
    lines = source.splitlines()
    for node in body:
        if isinstance(node, (ast.FunctionDef,)) and node.name in names:
            start = (node.decorator_list[0].lineno if node.decorator_list else node.lineno) - 1
            out.append(textwrap.dedent("\n".join(lines[start : node.end_lineno])))
    found = {ast.parse(s).body[0].name for s in out}
    missing = set(names) - found
    assert not missing, f"not found: {missing}"
    return "\n\n".join(out)


def _exec(src: str, extra_globals: Optional[dict] = None) -> dict:
    g = {
        "List": List,
        "Optional": Optional,
        "Sequence": Sequence,
        "Tuple": Tuple,
        "deque": deque,
    }
    g.update(extra_globals or {})
    exec(compile(src, "<extracted>", "exec"), g)
    return g


# ---------------------------------------------------------------- GLM layout


def glm_layout():
    cfg = json.loads(GLM_CONFIG.read_text()) if GLM_CONFIG.exists() else None
    if cfg is not None:
        num_layers = cfg["num_hidden_layers"]
        full = [i for i, t in enumerate(cfg["indexer_types"]) if t == "full"]
    else:  # the scoping's numbers
        num_layers = 78
        full = [0, 1, 2] + list(range(6, 78, 4))
    return num_layers, set(full)


PP_PARTITION = (20, 20, 20, 18)
FP4_PAYLOAD, FP4_SCALE, FP8_ROW = 4096, 256, 64 * 132  # bytes per 64-key page


def stage_ranges(num_layers):
    out, start = [], 0
    for n in PP_PARTITION:
        out.append((start, start + n))
        start += n
    assert start == num_layers, (start, num_layers)
    return out


def state_entries(layers, full, fp4: bool, with_draft: bool):
    """(kind, model layer, item_len) per DSA state entry, in registration order
    (Fp4IndexKeyCache._page_buffers: every payload, then every scale; the FP8
    draft's single entry last). Shared (skip-topk) layers have 0-row buffers."""
    if fp4:
        ents = [("payload", l, FP4_PAYLOAD if l in full else 0) for l in layers]
        ents += [("scale", l, FP4_SCALE if l in full else 0) for l in layers]
    else:
        ents = [("fp8", l, FP8_ROW if l in full else 0) for l in layers]
    if with_draft:
        ents.append(("draft", "nextn", FP8_ROW))
    return ents


# ---------------------------------------------------------------- tests


def test_pd_pairing(sglang: Path) -> None:
    utils_src = _git_show(sglang, "srt/disaggregation/utils.py")
    g = _exec(
        _extract(
            utils_src,
            ["build_transfer_entry_pairs", "is_elided_entry", "remap_draft_layer_ids"],
        )
    )
    pair, elided, remap = (
        g["build_transfer_entry_pairs"],
        g["is_elided_entry"],
        g["remap_draft_layer_ids"],
    )
    # the base positional slice (common/conn.py get_mla_kv_ptrs_with_pp)
    conn_src = _git_show(sglang, "srt/disaggregation/common/conn.py")
    m = _exec(
        _extract(
            conn_src,
            ["get_mla_kv_ptrs_with_pp", "_mla_kv_entry_span_with_pp"],
            cls="CommonKVManager",
        ),
        {"StateType": None},
    )
    # patched DSATokenToKVPool.get_dsa_state_layer_ids
    pool_src = (PATCHES / "srt/mem_cache/memory_pool.py").read_text()
    ids_fn = _exec(
        _extract(pool_src, ["get_dsa_state_layer_ids"], cls="DSATokenToKVPool")
    )["get_dsa_state_layer_ids"]

    num_layers, full = glm_layout()
    decode_layers = list(range(num_layers))

    class Pool:
        def __init__(self, layers, fp4):
            self.model_layer_ids = tuple(layers)
            self.index_k_fp4 = fp4

    for fp4 in (True, False):
        dst = state_entries(decode_layers, full, fp4, with_draft=True)
        dst_ids = ids_fn(Pool(decode_layers, fp4)) + remap(
            ids_fn(Pool([0], False)), num_layers
        )
        assert len(dst_ids) == len(dst)
        written = {}
        positional_bad = 0
        for s, (a, b) in enumerate(stage_ranges(num_layers)):
            last = s == len(PP_PARTITION) - 1
            src = state_entries(range(a, b), full, fp4, with_draft=last)
            src_ids = ids_fn(Pool(range(a, b), fp4))
            if last:
                src_ids = src_ids + remap(ids_fn(Pool([0], False)), num_layers)
            # base: positional slice (state_type=DSA -> no draft handling)
            kv_args = types.SimpleNamespace(
                prefill_start_layer=a, mla_compression_ratios=None, num_draft_entries=0
            )
            fake = types.SimpleNamespace(kv_args=kv_args)
            fake._mla_kv_entry_span_with_pp = types.MethodType(
                m["_mla_kv_entry_span_with_pp"], fake
            )
            src_idx, dst_idx, n = m["get_mla_kv_ptrs_with_pp"](
                fake, list(range(len(src))), list(range(len(dst))), "dsa"
            )
            for i in range(n):
                if i >= len(dst_idx):
                    positional_bad += 1
                    continue
                se, de = src[src_idx[i]], dst[dst_idx[i]]
                if se[2] and (se[0], se[1]) != (de[0], de[1]):
                    positional_bad += 1
            # patch: layer-id pairing (only published for FP4 pools)
            if fp4:
                pairs = pair(src_ids, dst_ids, len(src), len(dst), allow_positional_fallback=False)
                dst_lens = [e[2] for e in dst]
                for i, j in pairs:
                    if elided(src[i][2], dst_lens, j, allow_dst_elision=True):
                        continue
                    assert (src[i][0], src[i][1]) == (dst[j][0], dst[j][1]), (src[i], dst[j])
                    assert src[i][2] == dst[j][2]
                    assert j not in written, f"decode entry {j} written twice"
                    written[j] = s
        live = {j for j, e in enumerate(dst) if e[2]}
        if fp4:
            assert positional_bad > 0, "expected the base slice to mis-pair FP4 entries"
            assert set(written) == live, (sorted(live - set(written)), sorted(set(written) - live))
            print(
                f"  FP4: base positional slice mis-pairs {positional_bad} live entries; "
                f"layer-id pairing maps all {len(live)} live decode entries once"
            )
        else:
            assert positional_bad == 0, "FP8 positional slice should be exact"
            print("  FP8: base positional slice is exact (path left unchanged)")


def test_indexer_is_draft() -> None:
    src = (PATCHES / "srt/layers/attention/dsa/dsa_indexer.py").read_text()
    fn = _exec(_extract(src, ["_indexer_is_draft"]))["_indexer_is_draft"]
    cfg = types.SimpleNamespace(num_hidden_layers=78)
    for i in (0, 1, 2, 6, 74, 77):
        assert not fn(cfg, f"model.layers.{i}.self_attn.indexer"), i
    assert fn(cfg, "model.decoder.self_attn.indexer")
    assert fn(cfg, "model.layers.78.self_attn.indexer")  # NPU-style MTP naming
    assert fn(None, "model.decoder.self_attn.indexer")
    print("  target layers -> FP4, NextN decoder -> FP8")


def test_hicache_packing_gate() -> None:
    src = (PATCHES / "srt/speculative/base_spec_worker.py").read_text()

    class DSATokenToKVPool:
        def __init__(self, fp4):
            self.index_k_fp4 = fp4
            self.layer_router = types.SimpleNamespace(wrapped_view=lambda: None)

    mod = types.ModuleType("sglang.srt.mem_cache.memory_pool")
    mod.DSATokenToKVPool = DSATokenToKVPool
    saved = {k: sys.modules.get(k) for k in ("sglang", "sglang.srt", "sglang.srt.mem_cache", mod.__name__)}
    for name in ("sglang", "sglang.srt", "sglang.srt.mem_cache"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules[mod.__name__] = mod
    try:
        fn = _exec(_extract(src, ["_packed_index_k_matches_target"]))[
            "_packed_index_k_matches_target"
        ]
        assert not fn(DSATokenToKVPool(True), (DSATokenToKVPool(False),))
        assert fn(DSATokenToKVPool(False), (DSATokenToKVPool(False),))
        assert fn(DSATokenToKVPool(True), (DSATokenToKVPool(True),))
        assert fn(object(), (DSATokenToKVPool(False),))
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    print("  FP4 target + FP8 draft -> DRAFT/DRAFT_INDEXER sidecars, not packed")


def test_pool_sizing() -> None:
    num_layers, full = glm_layout()
    kv_row = 576  # fp8 MLA row (512 nope + 64 rope), from the c104 decode log sizes
    tokens_fp8 = 3_370_048
    per_tok_fp8 = num_layers * kv_row + len(full) * 132 + (kv_row + 132)
    per_tok_fp4 = num_layers * kv_row + len(full) * 68 + (kv_row + 132)
    # the c104 decode log: target 149.71 GB, draft 2.22 GB (GiB)
    target_gib = tokens_fp8 * (num_layers * kv_row + len(full) * 132) / 2**30
    draft_gib = tokens_fp8 * (kv_row + 132) / 2**30
    assert abs(target_gib - 149.71) < 0.05 and abs(draft_gib - 2.22) < 0.01, (
        target_gib,
        draft_gib,
    )
    gain = per_tok_fp8 / per_tok_fp4 - 1
    est = int(tokens_fp8 * per_tok_fp8 / per_tok_fp4) // 64 * 64
    assert 0.025 < gain < 0.032, gain
    print(
        f"  bytes/token {per_tok_fp8} -> {per_tok_fp4} (+{gain:.2%}); "
        f"expect ~{est:,} decode KV tokens per rank (from {tokens_fp8:,})"
    )


def test_config(config: Path) -> None:
    script = f"""
set -e
source {config}
for role in PREFILL DECODE; do
  v=${{role}}_MOUNT_EXTRA; a=${{role}}_EXTRA_ARGS
  echo "$role|${{!v}}|${{!a}}"
done
"""
    out = subprocess.run(["bash", "-c", script], check=True, capture_output=True, text=True).stdout
    wanted = sorted(p.relative_to(PATCHES).as_posix() for p in PATCHES.rglob("*.py") if "tests" not in p.parts)
    for line in out.strip().splitlines():
        role, mounts, args = line.split("|")
        dsts = [m.split(":")[1] for m in mounts.split()]
        dup = {d for d in dsts if dsts.count(d) > 1}
        assert not dup, f"{role}: two mounts on {dup}"
        for rel in wanted:
            dst = f"/sgl-workspace/sglang/python/sglang/{rel}"
            hits = [m for m in mounts.split() if m.split(":")[1] == dst]
            assert len(hits) == 1 and "patches-fp4idx" in hits[0], (role, rel, hits)
        assert args.split().count("--enable-dsa-fp4-indexer") == 1, (role, args)
        print(f"  {role}: {len(dsts)} mounts, no duplicate container path, {len(wanted)} fp4idx files, flag once")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sglang", default="/shared_nfs/liyingli/sglang-pd-glm/sglang")
    ap.add_argument(
        "--config",
        default=str(PATCHES.parent / "config/B0bestixpggdf-fp4idx.env"),
    )
    a = ap.parse_args()
    tests = [
        ("pd pairing PP4 -> PP1", lambda: test_pd_pairing(Path(a.sglang))),
        ("indexer draft detection", test_indexer_is_draft),
        ("hicache packing gate", test_hicache_packing_gate),
        ("pool sizing", test_pool_sizing),
        ("config mounts/args", lambda: test_config(Path(a.config))),
    ]
    failed = 0
    for name, fn in tests:
        try:
            print(f"[{name}]")
            fn()
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"  FAIL: {type(e).__name__}: {e}")
    print("ALL PASS" if not failed else f"{failed} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
