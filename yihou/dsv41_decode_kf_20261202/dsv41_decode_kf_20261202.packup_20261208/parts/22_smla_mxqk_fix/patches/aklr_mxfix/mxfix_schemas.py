"""MX_QK fix (forge2 12-09) for dsv4_sparse_decode@1.0 (PR #512 061ebd0e3): rows 180/192/240 keep the scaled-e4m3 Q.K,
which on a > 2 GiB cache contracted Q against LDS never written: its raw K bytes and per-32 scales are staged only on
Fmt.EXACT, which required buffer loads. sparse_mla.py: EXACT also for MX_QK programs without buffer loads (the gather
already promotes cs0 to int64), and _dsv4_scales leaves EXACT's per-piece scales alone. GPU (n06-33): output SQNR 5.1 ->
36.7 dB at 180/192/240 on AKLR's draws. Both schemas re-rendered with AKLR's machinery; workloads unchanged.
usage: PYTHONPATH=<worktree> python3 mxfix_schemas.py <worktree>"""
import json
import subprocess
import sys
from pathlib import Path

from aklr.plugins.sglang.layers.sparse_mla.contract import DSV4_SPARSE_DECODE as C

EDITS = [
    ('''            and DEQ == "upcast"
            and USE_BUFFER_LOAD
            and TW1 == 16  # the dsv4 walk''', '''            and DEQ == "upcast"
            # MX_QK stages its raw K bytes and scales only on this path, so its programs take it on > 2 GB caches too
            # (the gather promotes cs0 to int64 without buffer loads); others keep buffer-load-only
            and (USE_BUFFER_LOAD or cfg.MX_QK.value)
            and TW1 == 16  # the dsv4 walk'''),
    ('''    fmt = seg.fmt
    if fmt.NARROW_SCALE and not fmt.USE_BUFFER_LOAD:
        if cfg.SCL_DWORD:''', '''    fmt = seg.fmt
    if fmt.NARROW_SCALE and not fmt.USE_BUFFER_LOAD and not fmt.EXACT:  # EXACT gathers per-piece scales already
        if cfg.SCL_DWORD:'''),
]
root = Path(sys.argv[1])
op_dir = root / "aklr/plugins/sglang/layers/sparse_mla"
for path in sorted(op_dir.glob("impls/triton/dsv4_sparse_decode_*/*.json")):
    raw = json.loads(path.read_text())
    assert not any(k in w for w in raw["workloads"] for k in ("accuracy", "speedup", "microseconds")), "measured"
    point = C.point_from_json(raw, raw["workloads"][0]["axes"])
    same = C.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"])
    assert op_dir / same.relative_path() == path and same.schema_text() == path.read_text(), f"re-render {path}"
    srcs = []
    for s in raw["kernel"]["sources"]:
        c = s["content"]
        if s["path"] == "sparse_mla.py":
            for old, new in EDITS:
                if c.count(old) != 1:
                    raise SystemExit(f"{path}: edit site found {c.count(old)}x")
                c = c.replace(old, new)
        srcs.append({"path": s["path"], "content": c})
    kernel = dict(raw["kernel"], sources=srcs)
    new = C.narrow(point, workloads=raw["workloads"], kernel=kernel)
    out = op_dir / new.relative_path()
    assert out.parent == path.parent and out != path
    subprocess.run(["git", "-C", str(root), "mv", str(path), str(out)], check=True)
    out.write_text(new.schema_text())
    print(path.name, "->", out.name, len(raw["workloads"]), "workloads")
