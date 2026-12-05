"""Round 3 (Forge 02f7f9d): write the mxfp8_linear schema files (one per (n, k)) with the kernel source; uuids fixed
later by export check. Verify rows (6 x batch) from the kernel search at >= 1.05x, minus the rows aklr validate measured
under 1.05x on 0.5.23 with an unchanged config; DSpark draft rows (5 x batch) take the next verify row's config."""
import pathlib
import sys

from aklr.core.contract.registry import ContractRegistry
from aklr.core.contract.spec import PointSpec

ROOT = pathlib.Path(sys.argv[1])  # AKLR checkout
SRC = pathlib.Path(sys.argv[2]).read_text()
VERIFY = {
    (1792, 5120): (6, 12, 18, 24, 30, 42, 48, 60, 108, 132, 144, 156, 168, 180, 192, 240),
    (32768, 1280): (6, 12, 24, 30, 48, 72, 84, 96, 108, 120, 132, 144, 156, 168, 180, 192, 240),
    (5120, 8192): (132, 144, 156),
    (4608, 5120): (6, 12, 18, 24, 30, 36, 42, 48, 60, 132, 144, 156, 168, 240),
    (5120, 2304): (6, 12, 18, 24, 30, 36, 42, 48, 60, 72, 84, 96, 108, 120, 132, 144, 156, 168, 180, 192, 240),
}
SRC_NS = {}  # the kernel's config tables (plain dicts), to list the draft rows it has a config for
exec("def _rows(" + SRC.split("\ndef _rows(")[1].split("\n@functools.cache\ndef _launch_for")[0], SRC_NS)
WORKLOADS = {nk: tuple(sorted(set(ms) | set(SRC_NS["_DRAFT"].get(nk, {})))) for nk, ms in VERIFY.items()}
for nk, d in SRC_NS["_DRAFT"].items():
    assert all(v in VERIFY[nk] for v in d.values()), nk  # a draft row borrows a listed verify row
contract = ContractRegistry.default().get("mxfp8_linear@1.0")
dtypes = {"x": "float8_e4m3fn", "x_scale": "float8_e8m0", "w": "float8_e4m3fn", "w_scale": "float8_e8m0",
          "out": "bfloat16"}
total = 0
for (n, k), ms in WORKLOADS.items():
    base = PointSpec(contract_id=contract.contract_id, axes={"m": ms[0], "n": n, "k": k}, dtypes=dtypes, attrs={},
                     layout_variant_name="row_major")
    wl = [contract.workload_for(base.model_copy(update={"axes": {"m": m, "n": n, "k": k}}), {}) for m in ms]
    schema = contract.narrow(base, workloads=wl, kernel={
        "language": "triton",
        "targets": [{"arch": "gfx950", "hardware": "MI355X"}],
        "requires": {"triton": ">=3.8"},
        "author": "KernelForge (DSv4.1-Flash decode, MI355X)",
        "entry_point": "kernel.py::run",
        "sources": [{"path": "kernel.py", "content": SRC}],
    })
    name = contract.name_at(base)
    d = ROOT / "aklr/plugins/sglang/layers/mxfp8_linear/impls/triton" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "0000000000000000.json").write_text(schema.schema_text())
    total += len(ms)
    print(name, len(ms))
print("total", total)
