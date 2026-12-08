"""Write the b_shuffled schemas of mxfp8_linear@1.0 (forge2 12-08, GEMM -> AKLR option a), with AKLR's own schema
machinery: for each row-major schema, the same workloads at the b_shuffled layout variant, the kernel source with
_B_SHUF = True (make_bshuf_kernel.py output). Also re-renders the row-major schemas from the edited contract (their
layout variant now carries the w.is_shuffled == False fact; kernel and workloads unchanged, so their uuids stay).
usage: PYTHONPATH=<AKLR worktree> python3 gen_bshuf_schemas.py <AKLR worktree> <kernel_bshuf.py>"""
import json
import sys
from pathlib import Path

from aklr.plugins.sglang.layers.mxfp8_linear.contract import MXFP8_LINEAR as C

root, kernel_path = Path(sys.argv[1]), Path(sys.argv[2])
op_dir = root / "aklr/plugins/sglang/layers/mxfp8_linear"
shuf_src = kernel_path.read_text()
written = []
for path in sorted(op_dir.glob("impls/triton/mxfp8_linear_n*/*.json")):
    raw = json.loads(path.read_text())
    point = C.point_from_json(raw, raw["workloads"][0]["axes"])   # as ContractRegistry.parse_schema reads a schema
    workloads = raw["workloads"]                                    # unmeasured: validate writes measurements back
    # 1 the row-major schema from the edited contract (same kernel and workloads)
    rm = C.narrow(point, workloads=workloads, kernel=raw["kernel"])
    rm_path = op_dir / rm.relative_path()
    assert rm_path == path, f"row-major schema moved: {path} -> {rm_path}"
    assert not any(w.get("accuracy") is not None for w in raw["workloads"]), "measured schema: keep its numbers"
    path.write_text(rm.schema_text())
    # 2 the b_shuffled schema
    kernel = dict(raw["kernel"])
    kernel["sources"] = [{"path": s["path"], "content": shuf_src if s["path"] == "kernel.py" else s["content"]}
                         for s in raw["kernel"]["sources"]]
    pb = point.model_copy(update={"layout_variant_name": "b_shuffled"})
    sb = C.narrow(pb, workloads=workloads, kernel=kernel)
    out = op_dir / sb.relative_path()
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.parent.mkdir(parents=True, exist_ok=False)
    out.write_text(sb.schema_text())
    written.append((sb.name, len(workloads), out.relative_to(root)))
for w in written:
    print(*w)
