"""Fill the DSv4.1-Flash EP4 fused_moe@1.0 schema with its FlyDSL kernel (run from the AKLR checkout).

argv[1]: the committed schema; argv[2]: directory of the kernel's sources (*.py). Writes the schema at its new
uuid path and prints it."""
import json
import sys
from pathlib import Path

from aklr.plugins.aiter.provider.fused_moe.contract import FUSED_MOE

old = Path(sys.argv[1])
src = Path(sys.argv[2])
parsed = json.loads(old.read_text())
kernel = dict(parsed["kernel"])
kernel["requires"] = {"flydsl": ">=0.4.0"}
kernel["sources"] = [{"path": p.name, "content": p.read_text(encoding="utf-8")} for p in sorted(src.glob("*.py"))]
workloads = [{k: v for k, v in w.items() if k in ("axes", "scalars")} for w in parsed["workloads"]]
schema = FUSED_MOE.narrow(
    FUSED_MOE.point_from_json(parsed, parsed["workloads"][0]["axes"]), workloads=workloads, kernel=kernel
)
assert schema.kernel.requires_error is None, schema.kernel.requires_error
root = Path("aklr/plugins/aiter/provider/fused_moe")
path = root / schema.relative_path()
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(schema.schema_text())
print(path)
