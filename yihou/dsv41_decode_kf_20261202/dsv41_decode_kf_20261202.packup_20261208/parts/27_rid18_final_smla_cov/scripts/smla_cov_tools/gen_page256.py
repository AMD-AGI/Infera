"""dsv4_sparse_decode@1.0 schemas at compressed page size 256 (smla-cov, 2026-12-10).

The rid 18 D trace (gn15, aklr_trace_d0.txt) shows aiter_sparse_decode_fwd calls on a second compressed pool,
(350475, 256, 1, 584), that the op reports as no_workload at every decode row: PR #512 has schemas at
extra_page_size 128 only. This writes, next to each page-128 schema (inv_rope and plain), a schema with the same
kernel sources, the same 21 decode rows (6..240) and the trace's pool sizes as bench sizes:
n_pages 1165, n_extra_pages 60000 (the trace: 350475; ~52 GB OOMs the bench), n_positions 1048576 (inv_rope only; the plain schema has no n_positions).
The page-128 schemas are read only and left as they are.

usage: PYTHONPATH=<worktree> python3 gen_page256.py <worktree>
"""

import json
import sys
from pathlib import Path

from aklr.plugins.sglang.layers.sparse_mla.contract import DSV4_SPARSE_DECODE as C

EXTRA_PAGE_SIZE = 256
# bench sizes: the trace's n_pages / n_positions; n_extra_pages 60000 (8.99 GB, past the 2 GiB buffer-load limit as the
# trace's 350475 is, 64-bit gather) since the trace's ~52 GB pool OOMed binding the baseline on MI355X
BENCH_AXES = {"n_pages": 1165, "n_extra_pages": 60000, "n_positions": 1048576}

root = Path(sys.argv[1])
op_dir = root / "aklr/plugins/sglang/layers/sparse_mla"
sources = sorted(op_dir.glob("impls/triton/dsv4_sparse_decode_*_extra_page_size128_*/*.json"))
assert len(sources) == 2, sources
for path in sources:
    raw = json.loads(path.read_text())
    assert not any(k in w for w in raw["workloads"] for k in ("accuracy", "speedup", "microseconds")), "measured"
    point = C.point_from_json(raw, raw["workloads"][0]["axes"])
    same = C.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"])
    assert op_dir / same.relative_path() == path and same.schema_text() == path.read_text(), f"re-render {path}"
    new_point = point.model_copy(update={"axes": {**point.axes, "extra_page_size": EXTRA_PAGE_SIZE}})
    workloads = []
    for w in raw["workloads"]:
        axes = {k: BENCH_AXES.get(k, v) for k, v in w["axes"].items()}
        workloads.append({"axes": axes, "scalars": w["scalars"]})
    new = C.narrow(new_point, workloads=workloads, kernel=raw["kernel"])
    out = op_dir / new.relative_path()
    assert out.parent != path.parent and "extra_page_size256" in out.parent.name, out
    assert not out.exists(), out
    out.parent.mkdir(parents=True, exist_ok=False)
    out.write_text(new.schema_text())
    rows = [w["axes"]["n_tokens"] for w in workloads]
    print(out.relative_to(root), len(rows), "workloads, rows", rows[0], "..", rows[-1], workloads[0]["axes"])
