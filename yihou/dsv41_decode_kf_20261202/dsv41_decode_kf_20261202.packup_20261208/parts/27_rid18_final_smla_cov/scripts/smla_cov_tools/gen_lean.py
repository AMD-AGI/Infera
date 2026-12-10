"""EXPERIMENT (smla-cov 2026-12-10, not for the PR as is): dsv4_sparse_decode@1.0 kernel.py with fewer per-call
launches, launch config unchanged.

#512's run() issues, besides the attention launch (and the inverse RoPE), two torch.arange (the row pointers) and,
where the plan folds or crosses rows, one torch.zeros (the arrival counters): 2-3 small launches on every call.
The Forge overlay caches both (ops tutorial rule 4 forbids that). This keeps no state either:
  - rows in _UNIFORM_ROWS: the kernel takes the widths as constants and loads no row pointer
    (sparse_mla.py UNI_MAIN_W / UNI_EXTRA_W branches), so `idx` stands in for both pointers; counters: torch.zeros.
  - other rows: one int32 scratch (2 pointer arrays + counters) written by one small launch.
So 0-2 launches fewer per call. Re-renders every dsv4_sparse_decode schema (git mv to the new uuid).

usage: PYTHONPATH=<worktree> python3 gen_lean.py <worktree>
"""

import json
import subprocess
import sys
from pathlib import Path

from aklr.plugins.sglang.layers.sparse_mla.contract import DSV4_SPARSE_DECODE as C

EDITS = [
    (
        """counters zero; the counter buffer is allocated and zeroed in `run` on every call (one memset), so no
launch depends on another.""",
        """counters zero; they are allocated and zeroed in `run` on every call, so no launch depends on another. At the
uniform rows the kernel reads no row pointers (`idx` stands in for them) and the counters take one memset; elsewhere
one small launch writes both row-pointer arrays and zeroes the counters in one scratch buffer.""",
    ),
    (
        '''def _uniform_indptr(rows, width, device):
    """Row pointers of rows that each read `width` entries: row t reads [t * width, (t + 1) * width)."""
    return torch.arange(0, (rows + 1) * width, width, dtype=torch.int32, device=device)
''',
        '''_SCRATCH_BLOCK = 1024


@triton.jit
def _scratch_init(buf_ptr, n_ptr, w_main, w_extra, n_total, BLOCK: tl.constexpr):
    """buf[t] = t * w_main and buf[n_ptr + t] = t * w_extra for t < n_ptr (uniform row pointers: row t reads
    [t * w, (t + 1) * w)), then zeros up to n_total (the arrival counters)."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    val = tl.where(offs < n_ptr, offs * w_main, tl.where(offs < 2 * n_ptr, (offs - n_ptr) * w_extra, 0))
    tl.store(buf_ptr + offs, val, mask=offs < n_total)
''',
    ),
    (
        """    sink = attn_sink.contiguous().to(torch.float32)
    indptr = _uniform_indptr(rows, w_main, device)
    extra_indptr = _uniform_indptr(rows, w_extra, device)
""",
        """    sink = attn_sink.contiguous().to(torch.float32)
    if "UNI_MAIN_W" in kw:
        # the widths are the kernel's constants: it loads no row pointer, idx is an unread placeholder
        indptr = extra_indptr = idx
        cnt = torch.zeros(counters, dtype=torch.int32, device=device) if counters else None
    else:
        n_ptr = rows + 1
        scratch = torch.empty(2 * n_ptr + counters, dtype=torch.int32, device=device)
        _scratch_init[(triton.cdiv(scratch.numel(), _SCRATCH_BLOCK),)](
            scratch, n_ptr, w_main, w_extra, scratch.numel(), BLOCK=_SCRATCH_BLOCK
        )
        indptr, extra_indptr = scratch[:n_ptr], scratch[n_ptr : 2 * n_ptr]
        cnt = scratch[2 * n_ptr :] if counters else None
""",
    ),
    (
        """    counter_kw = {"cnt_ptr": torch.zeros(counters, dtype=torch.int32, device=device)} if counters else {}
""",
        """    counter_kw = {"cnt_ptr": cnt} if counters else {}
""",
    ),
]

root = Path(sys.argv[1])
op_dir = root / "aklr/plugins/sglang/layers/sparse_mla"
paths = sorted(op_dir.glob("impls/triton/dsv4_sparse_decode_*/*.json"))
assert len(paths) == 4, paths
for path in paths:
    raw = json.loads(path.read_text())
    assert not any(k in w for w in raw["workloads"] for k in ("accuracy", "speedup", "microseconds")), "measured"
    point = C.point_from_json(raw, raw["workloads"][0]["axes"])
    same = C.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"])
    assert op_dir / same.relative_path() == path and same.schema_text() == path.read_text(), f"re-render {path}"
    srcs = []
    for s in raw["kernel"]["sources"]:
        c = s["content"]
        if s["path"] == "kernel.py":
            for old, new in EDITS:
                if c.count(old) != 1:
                    raise SystemExit(f"{path}: edit site found {c.count(old)}x: {old[:60]!r}")
                c = c.replace(old, new)
            assert "_uniform_indptr" not in c
        srcs.append({"path": s["path"], "content": c})
    new = C.narrow(point, workloads=raw["workloads"], kernel=dict(raw["kernel"], sources=srcs))
    out = op_dir / new.relative_path()
    assert out.parent == path.parent and out != path
    subprocess.run(["git", "-C", str(root), "mv", str(path), str(out)], check=True)
    out.write_text(new.schema_text())
    print(path.name, "->", out.name, len(raw["workloads"]), "workloads")
