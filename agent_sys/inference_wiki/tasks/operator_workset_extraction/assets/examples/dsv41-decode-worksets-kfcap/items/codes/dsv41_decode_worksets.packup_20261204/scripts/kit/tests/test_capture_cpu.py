#!/usr/bin/env python3
"""CPU checks of the capture -> workset path for the data-dependent ops (forge2, 2026-12-03).

A fake package tree under kit/local_test/ provides CPU stand-ins with the production module names
(aiter.fused_moe.fused_moe; sglang ... low_ratio_backend_hip with aiter_fp4_paged_mqa_logits, topk_transform_paged_hip,
select_candidate_blocks_hip, topk_within_candidate_blocks_hip(_page8); CandidateBlocks / workspace NamedTuples).
A child process runs with capture/ first on PYTHONPATH and MAINTAINER_KFCAP_DIR set, calls them like the engine does,
and the test then checks: route_convert -> routing.pt -> MoE cases (refresh) per bucket; indexer chain files ->
op_idx cases, replay through the real baseline_idx.py entry == the recorded outputs (200 dB), a corrupted top-k drops
the recall score below the 20 dB gate, cold copies get distinct pool buffers and per-copy output buffers.
usage: python3 -P tests/test_capture_cpu.py
"""
import importlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

KIT = pathlib.Path(__file__).resolve().parents[1]
T = KIT / "local_test" / f"capture_test_{time.strftime('%Y%m%dT%H%M%S')}"
FAILS = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


FAKE = {
    "aiter/__init__.py": "",
    "aiter/fused_moe.py": '''
import functools
import torch
def _deco(f):                      # aiter's fused_moe is functools-wrapped (@drop_presort_on_error)
    @functools.wraps(f)
    def g(*a, **k):
        return f(*a, **k)
    return g
@_deco
def fused_moe(hidden, w1, w2, topk_weight, topk_ids, **kw):
    return torch.zeros(hidden.shape[0], 8)
''',
    "sglang/__init__.py": "", "sglang/srt/__init__.py": "", "sglang/srt/layers/__init__.py": "",
    "sglang/srt/layers/attention/__init__.py": "", "sglang/srt/layers/attention/dsv4/__init__.py": "",
    "sglang/kernels/__init__.py": "", "sglang/kernels/ops/__init__.py": "", "sglang/kernels/ops/attention/__init__.py": "",
    "sglang/kernels/ops/attention/dsv4/__init__.py": "",
    "sglang/kernels/ops/attention/dsv4/fp4_indexer_hip.py": '''
from typing import NamedTuple
import torch
class FP4RowgroupDecodeWorkspace(NamedTuple):
    guarded_page_table: torch.Tensor
    rows: int
def aiter_fp4_paged_mqa_logits(*, q_fp4, k_payload, weights, page_table, c4_seq_lens, is_decode, decode_workspace=None,
                               page8=False, weight_scale=1.0):
    kv = k_payload[page_table.long()].reshape(page_table.shape[0], -1, q_fp4.shape[-1])     # [rows, L, D]
    return torch.einsum("rhd,rld->rl", q_fp4 * weights[..., None], kv) * weight_scale
''',
    "sglang/kernels/ops/attention/dsv4/candidate_blocks_hip.py": '''
from typing import NamedTuple, Optional
import torch
class CandidatePage8Table(NamedTuple):
    table: torch.Tensor
class CandidateBlocks(NamedTuple):
    ids: torch.Tensor
    compact_lens: torch.Tensor
    block_size: int
    page8: Optional[CandidatePage8Table] = None
def topk_transform_paged_hip(scores, seq_lens, page_table, page_indices, page_size, raw_indices):
    k = page_indices.shape[1]
    idx = scores.topk(k, dim=1).indices.to(page_indices.dtype)
    page_indices.copy_(idx)
    if raw_indices is not None:
        raw_indices.copy_(idx + 1000)
def select_candidate_blocks_hip(logits, seq_lens, *, topk_blocks, block_size):
    r, w = logits.shape
    blk = logits.reshape(r, w // block_size, block_size).amax(-1)
    ids = blk.topk(topk_blocks, dim=1).indices.to(torch.int32)
    return CandidateBlocks(ids, torch.full((r,), topk_blocks * block_size, dtype=torch.int32), block_size,
                           CandidatePage8Table(ids + 7))
def topk_within_candidate_blocks_hip(logits, seq_lens, candidates, *, page_table, page_size, page_indices,
                                     raw_indices, sort_output=False):
    r = logits.shape[0]
    pos = (candidates.ids.long()[..., None] * candidates.block_size + torch.arange(candidates.block_size)).reshape(r, -1)
    vals = logits.gather(1, pos)
    k = page_indices.shape[1]
    page_indices.copy_(pos.gather(1, vals.topk(k, dim=1).indices).to(page_indices.dtype))
def topk_within_candidate_blocks_page8(**kw):
    raise RuntimeError("not used in this test")
''',
    "sglang/srt/layers/attention/dsv4/low_ratio_backend_hip.py": '''
from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import aiter_fp4_paged_mqa_logits, FP4RowgroupDecodeWorkspace
from sglang.kernels.ops.attention.dsv4.candidate_blocks_hip import (select_candidate_blocks_hip,
    topk_transform_paged_hip, topk_within_candidate_blocks_hip, topk_within_candidate_blocks_page8)
import sglang.srt.layers.attention.dsv4.low_ratio_backend_hip as _self
def decode_layer(kind, rows, L, seed):
    import torch
    g = torch.Generator().manual_seed(seed)
    pages = L // 4
    q = torch.randn(rows, 4, 16, generator=g)
    k_payload = torch.randn(pages * 2, 4, 16, generator=g)          # pool > rows' pages
    w = torch.rand(rows, 4, generator=g)
    pt = torch.randperm(pages * 2, generator=g)[:pages].repeat(rows, 1).to(torch.int32)
    lens = torch.full((rows,), L, dtype=torch.int32)
    ws = FP4RowgroupDecodeWorkspace(pt.clone(), rows)
    logits = _self.aiter_fp4_paged_mqa_logits(q_fp4=q, k_payload=k_payload, weights=w, page_table=pt, c4_seq_lens=lens,
                                              is_decode=True, decode_workspace=ws, weight_scale=0.5)
    pi = torch.full((rows, 8), -1, dtype=torch.int32)
    ri = torch.full((rows, 8), -1, dtype=torch.int32)
    if kind == "source":
        cand = _self.select_candidate_blocks_hip(logits, lens, topk_blocks=4, block_size=4)
        _self.topk_transform_paged_hip(logits, lens, pt, pi, 64, ri)
        return cand
    if kind == "reindex":
        import sglang.kernels.ops.attention.dsv4.candidate_blocks_hip as _cb   # published by layer 20, not hooked here
        cand = _cb.select_candidate_blocks_hip(logits, lens, topk_blocks=4, block_size=4)
        _self.topk_within_candidate_blocks_hip(logits, lens, cand, page_table=pt, page_size=64, page_indices=pi,
                                               raw_indices=None)
        return None
    _self.topk_transform_paged_hip(logits, lens, pt, pi, 64, ri)
''',
}

CHILD = '''
import torch, sys
import aiter.fused_moe as fm
from sglang.srt.layers.attention.dsv4 import low_ratio_backend_hip as lr
w1 = torch.zeros(96, 2, 2); w1d = torch.zeros(32, 2, 2)
for step in range(3):
    for rows in (24, 48, 96):
        for layer in range(40):
            g = torch.Generator().manual_seed(step * 1000 + layer * 10 + rows)
            ids = torch.rand(rows, 384, generator=g).argsort(1)[:, :6].to(torch.int32)
            fm.fused_moe(torch.zeros(rows, 8), w1, None, torch.rand(rows, 6), ids)
            fm.fused_moe(torch.zeros(rows, 8), w1d, None, torch.rand(rows, 6), ids % 32)   # draft: ignored
for kind in ("plain", "source", "reindex"):
    for seed in range(3):
        lr.decode_layer(kind, 12, 64, seed)
lr.decode_layer("plain", 12, 256, 9)
'''


def main():
    T.mkdir(parents=True)
    fake = T / "fake"
    for rel, src in FAKE.items():
        p = fake / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src)
    cap = T / "cap"
    env = dict(os.environ, MAINTAINER_KFCAP_DIR=str(cap), MAINTAINER_KFCAP_IDX_N="2",
               PYTHONPATH=f"{KIT / 'capture'}:{fake}")
    r = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True, text=True)
    check(r.returncode == 0, f"capture child ran ({r.stderr.strip()[-300:]})")
    routes = sorted(cap.glob("route.*.pt"))
    check(len(routes) == 2, f"route files (flush every 200 calls + exit): {[p.name for p in routes]}")
    idx = sorted(cap.glob("idx.*.pt"))
    kinds = sorted({p.name.split(".")[1] for p in idx})
    check(kinds == ["plain", "reindex", "source"], f"indexer chain kinds {kinds} ({len(idx)} files)")
    check(len([p for p in idx if ".plain." in p.name]) == 3, "IDX_N=2 per (kind, rows, L bucket): plain 2 @L64 + 1 @L256")

    # MoE: convert + stage + refresh
    ws = T / "ws_moe"
    shutil.copytree(KIT / "stage/ws_dsv41_moe_experts_decode", ws)
    rt = ws / "operators/dsv41_moe_experts_decode/data/routing.pt"
    r = subprocess.run([sys.executable, str(KIT / "capture/route_convert.py"), str(cap), str(rt)], capture_output=True,
                       text=True)
    check(r.returncode == 0 and rt.is_file(), f"route_convert ({r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-200:]})")
    r = subprocess.run([sys.executable, str(KIT / "build/make_ws.py"), "refresh", str(ws)], capture_output=True, text=True)
    check(r.returncode == 0 and "3 forge cases" in r.stdout, f"MoE refresh: {r.stdout.strip()}")
    cases = json.loads((ws / "operators/dsv41_moe_experts_decode/tests/cases.json").read_text())
    cap_cases = [c for c in cases if c["routing"] == "captured"]
    check([c["R"] for c in cap_cases] == [24, 48, 96] and all(c["touched"] > 0 for c in cap_cases),
          f"MoE captured cases {[(c['R'], c['touched']) for c in cap_cases]}")
    stats = json.loads(rt.with_suffix(".stats.json").read_text())
    check(all(v["calls"] == 120 for v in stats.values()), f"route pool = 3 steps x 40 target calls per bucket (draft ignored): {[v['calls'] for v in stats.values()]}")

    # indexer: stage chains, refresh, replay via the real baseline entry on the fake package
    wsi = T / "ws_idx"
    shutil.copytree(KIT / "stage/ws_dsv41_indexer_decode", wsi)
    dd = wsi / "operators/dsv41_indexer_decode/data/idx"
    dd.mkdir(parents=True)
    for p in idx:
        shutil.copy2(p, dd / p.name)
    r = subprocess.run([sys.executable, str(KIT / "build/make_ws.py"), "refresh", str(wsi)], capture_output=True,
                       text=True)
    check(r.returncode == 0 and f"{len(idx)} forge cases" in r.stdout, f"indexer refresh: {r.stdout.strip()}")
    sd = wsi / "operators/dsv41_indexer_decode/scripts"
    sys.path[:0] = [str(fake), str(sd)]
    os.environ["WSK_DEVICE"] = "cpu"
    import torch
    base = importlib.import_module("baseline_entry")
    op = importlib.import_module("op_idx")
    for c in op.CASES:
        inp = op.build(c, 1)[0]
        out = base.entry(**inp)
        ref = op.reference(c, inp)
        sc = op.score(c, inp, out, ref)
        check(len(out) == len(ref) and min(sc.values()) >= 200, f"replay {c['case_id']}: {len(out)} outputs, {sc}")
    c = next(x for x in op.CASES if x["kind"] == "plain")
    inp = op.build(c, 1)[0]
    out = base.entry(**inp)
    bad = [o.clone() for o in out]
    bad[0][0, :2] = 9999
    sc = op.score(c, inp, bad, op.reference(c, inp))
    check(sc["out0"] < op.GATE_DB, f"corrupted top-k row (2 of 8 wrong) scores {sc['out0']:.1f} dB < gate {op.GATE_DB}")
    cps = op.build(c, 3)
    pools = {id(cp["chain"]["logits"]["kwargs"]["k_payload"]) for cp in cps}
    outs = {cp["chain"]["consumers"][0]["args"][3].data_ptr() for cp in cps}
    check(len(outs) == 3, "per-copy output buffers")
    check(len(pools) == 1, "small pools (< 1 MiB) stay shared; big ones are rotated (rule: >= 1 MiB)")
    s = next(x for x in op.CASES if x["kind"] == "source")
    inp = op.build(s, 1)[0]
    out = base.entry(**inp)
    check(len(out) == 2 + 3, f"source chain outputs: page/raw indices + CandidateBlocks ids, compact_lens, page8 table ({len(out)})")
    # kfcap_engine: format-agnostic AgentX text loader on a fake hf_home (jsonl + parquet, nested messages)
    sys.path.insert(0, str(KIT / "capture"))
    import kfcap_engine as ke
    hub = T / "hf_home/hub" / ke.DS / "snapshots/abc/data"
    hub.mkdir(parents=True)
    rows = [{"id": i, "messages": [{"role": "user", "content": "x" * 1500 + f" row{i}"},
                                   {"role": "assistant", "content": "y" * 900}]} for i in range(5)]
    (hub / "part0.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        pq.write_table(pa.Table.from_pylist(rows), hub / "part1.parquet")
        n_exp = 10
    except ImportError:
        n_exp = 5
    texts, files = ke.load_texts(T / "hf_home")
    check(len(texts) == n_exp and all("row" in t and "yyy" in t for t in texts),
          f"AgentX loader: {len(texts)} texts from {len(files)} files (nested message text joined)")
    print(f"\n{len(FAILS)} failure(s); scratch {T}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
