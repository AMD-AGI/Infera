"""Write the deepseek_v4_hc_boundary_norm_mxfp8 schema (kernel sources from kernel_src/) into the AKLR checkout,
at the path export names. Workloads: verify rows 6 x graph bs for bs <= 40 (sglang 0.5.23 spec-decode buckets)."""
import struct
import sys
from pathlib import Path

ROOT = Path("/var/tmp/yihou/aklr_pr/mhc")
sys.path.insert(0, str(ROOT / "AKLR"))

from aklr.core.contract.spec import KernelSpec, PointSpec  # noqa: E402
from aklr.plugins.sglang.models.deepseek_v4_hc_boundary_norm.contract import (  # noqa: E402
    DEEPSEEK_V4_HC_BOUNDARY_NORM_MXFP8 as C,
)


def f32(v):
    return struct.unpack("f", struct.pack("f", v))[0]


BS = [*range(1, 9), *range(10, 33, 2), 40]
ROWS = [6 * b for b in BS]
DTYPES = {
    "x": "bfloat16", "residual": "bfloat16", "post": "float32", "comb": "float32", "pre_prev": "float32",
    "hc_fn": "float32", "hc_scale": "float32", "hc_base": "float32", "norm_weight": "bfloat16",
    "residual_out": "bfloat16", "y": "bfloat16", "pre_out": "float32", "post_out": "float32", "comb_out": "float32",
    "x_fp8": "float8_e4m3fn", "x_scale": "uint8", "norm": "bfloat16",
}


def point(m):
    return PointSpec(
        contract_id=C.contract_id,
        axes={"n_tokens": m, "hc_mult": 4, "hidden_size": 5120, "n_mix": 24},
        dtypes=DTYPES,
        attrs={"sinkhorn_iters": 20},
        layout_variant_name="row_major",
    )


scalars = {"rms_eps": 1e-20, "norm_eps": 1e-20}
workloads = [C.workload_for(point(m), scalars) for m in ROWS]
src = ROOT / "kernel_src"
kernel = KernelSpec(
    language="triton",
    targets=[{"arch": "gfx950", "hardware": "MI355X"}],
    requires={"triton": ">=3.8"},
    author="yihou (KernelForge)",
    entry_point="kernel.py::run",
    sources=[{"path": p, "content": (src / p).read_text()} for p in ("boundary.py", "kernel.py")],
)
narrowed = C.narrow(point(ROWS[0]), workloads=workloads, kernel=kernel)
out = ROOT / "AKLR/aklr/plugins/sglang/models/deepseek_v4_hc_boundary_norm" / narrowed.relative_path()
errors = C.schema_errors(out, narrowed)
print("schema_errors:", errors)
for old in out.parent.glob("*.json") if out.parent.is_dir() else ():
    if old != out:
        print("stale (not removed):", old)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(narrowed.schema_text())
print(out, len(workloads), "workloads", ROWS)
print("kernel_call_keys:", C.kernel_call_keys)
