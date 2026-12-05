"""Writes the dsv4_sparse_decode@1.0 schemas (kernel sources from ../kernel_src) into the AKLR checkout."""
import pathlib
import sys

from aklr.core.contract.registry import ContractRegistry
from aklr.core.contract.spec import PointSpec

ROOT = pathlib.Path(__file__).resolve().parents[1]
OP_DIR = ROOT / "AKLR/aklr/plugins/sglang/layers/sparse_mla"
SRC = ROOT / "kernel_src"
# decode rows: DSpark block 5 -> 6 rows a request; graph batch sizes 1-8, 10-32 step 2, 40 (B/rank 1..40 padded)
GRAPH_BS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 40)
# bench pool sizes and page sizes: a GPU probe of the decode engine's calls (sglang 0.5.23, D TP4 DPA4):
# k_cache (1165, 256, 1, 584), extra_k_cache (349693, 128, 1, 584), page-padded to 576-byte multiples
N_PAGES, N_EXTRA_PAGES, N_POSITIONS = 1165, 349693, 65536
PAGE_SIZE, EXTRA_PAGE_SIZE = 256, 128
SM_SCALE = 512**-0.5

contract = ContractRegistry.default().get("dsv4_sparse_decode@1.0")
sources = [{"path": p, "content": (SRC / p).read_text()} for p in ("kernel.py", "sparse_mla.py")]
kernel = {
    "language": "triton",
    "targets": [{"arch": "gfx950", "hardware": "MI355X"}],
    "requires": {"triton": ">=3.8"},
    "author": "KernelForge",
    "entry_point": "kernel.py::run",
    "sources": sources,
}
written = []
for inv_rope in (False, True):
    dtypes = {
        "q": "bfloat16", "kv_cache": "uint8", "indices": "int32", "extra_kv_cache": "uint8",
        "extra_indices": "int32", "attn_sink": "float32",
        "freqs": "float32" if inv_rope else None, "positions": "int64" if inv_rope else None,
        "output": "bfloat16",
    }
    workloads = []
    for bs in GRAPH_BS:
        axes = {"n_tokens": 6 * bs, "n_heads": 64, "n_pages": N_PAGES, "page_size": PAGE_SIZE, "n_indices": 128,
                "n_extra_pages": N_EXTRA_PAGES, "extra_page_size": EXTRA_PAGE_SIZE, "n_extra_indices": 512,
                "n_positions": N_POSITIONS if inv_rope else 1}
        point = PointSpec(contract_id="dsv4_sparse_decode@1.0", axes=axes, dtypes=dtypes,
                          attrs={"has_freqs": inv_rope, "has_positions": inv_rope}, layout_variant_name="padded_pages")
        contract.check_point(point)
        workloads.append(contract.workload_for(point, {"sm_scale": SM_SCALE}))
    schema = contract.narrow(point, workloads=workloads, kernel=kernel)
    path = OP_DIR / schema.relative_path()
    errors = contract.schema_errors(path, schema)
    if errors:
        sys.exit("\n".join(errors))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(schema.schema_text())
    written.append(str(path.relative_to(ROOT / "AKLR")))
print("\n".join(written))
