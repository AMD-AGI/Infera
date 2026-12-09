"""F1 (forge2 12-09): dsv4_sparse_decode@1.0 rows 180/192/240 off the round-3 MX_QK path (scaled e4m3 Q.K), which fails
the contract's accuracy (validate rid 6: output SQNR ~5 dB, min 25 dB; research/q20261208/smla_aklr_gap.md). Only
kernel.py's _MX_QK_ROWS changes (empty), so those rows take the occupancy rule like any row outside the plan. Each
schema is re-rendered with AKLR's own machinery (point_from_json + narrow, as ContractRegistry.parse_schema reads it):
new uuid and file, workloads unchanged (unmeasured at 061ebd0e3). The old schema file is replaced via git mv + rewrite.
usage: PYTHONPATH=<worktree> python3 f1_schemas.py <worktree>"""
import json
import subprocess
import sys
from pathlib import Path

from aklr.plugins.sglang.layers.sparse_mla.contract import DSV4_SPARSE_DECODE as C

root = Path(sys.argv[1])
op_dir = root / "aklr/plugins/sglang/layers/sparse_mla"
OLD = ("# rows whose one-split 64-head programs contract Q.K over the fp8 NoPE dims on scaled e4m3 MFMAs (the cache's\n"
       "# K bytes and ue8m0 scales; Q quantized per head once a program), gathering the next tile after the stage\n"
       "_MX_QK_ROWS = frozenset((180, 192, 240))\n")
NEW = ("# rows whose one-split 64-head programs contract Q.K over the fp8 NoPE dims on scaled e4m3 MFMAs (the cache's\n"
       "# K bytes and ue8m0 scales; Q quantized per head once a program), gathering the next tile after the stage:\n"
       "# none. Rows 180, 192, 240 took it and missed the output's error bound (validate: SQNR ~5 dB of 25), so they\n"
       "# take the occupancy rule until the scaled Q.K is fixed.\n"
       "_MX_QK_ROWS = frozenset()\n")
for path in sorted(op_dir.glob("impls/triton/dsv4_sparse_decode_*/*.json")):
    raw = json.loads(path.read_text())
    assert not any(k in w for w in raw["workloads"] for k in ("accuracy", "speedup", "microseconds")), "measured"
    point = C.point_from_json(raw, raw["workloads"][0]["axes"])
    kernel = dict(raw["kernel"])
    srcs = []
    for s in raw["kernel"]["sources"]:
        c = s["content"]
        if s["path"] == "kernel.py":
            if c.count(OLD) != 1:
                raise SystemExit(f"{path}: MX_QK site found {c.count(OLD)}x")
            c = c.replace(OLD, NEW)
        srcs.append({"path": s["path"], "content": c})
    kernel["sources"] = srcs
    # the unchanged schema must re-render to its own file (proves the machinery reads it as written)
    same = C.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"])
    assert op_dir / same.relative_path() == path and same.schema_text() == path.read_text(), f"re-render {path}"
    new = C.narrow(point, workloads=raw["workloads"], kernel=kernel)
    out = op_dir / new.relative_path()
    assert out.parent == path.parent and out != path
    subprocess.run(["git", "-C", str(root), "mv", str(path), str(out)], check=True)
    out.write_text(new.schema_text())
    print(path.name, "->", out.name, len(raw["workloads"]), "workloads")
