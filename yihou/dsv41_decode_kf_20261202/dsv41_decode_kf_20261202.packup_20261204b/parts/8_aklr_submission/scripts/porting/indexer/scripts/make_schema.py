"""Write the dsv4_indexer_source_verify@1.0 flydsl schema of DeepSeek-V4.1-Flash's DSpark verify (6 rows a
request) at B/rank 1..40 graph sizes, with the kernel sources of argv[1] (none: print call keys only)."""
import sys
from pathlib import Path

from aklr.core.contract.locate import op_dir
from aklr.core.contract.registry import ContractRegistry
from aklr.core.contract.spec import PointSpec, SourceFile

CID = "dsv4_indexer_source_verify@1.0"
contract = ContractRegistry.default().get(CID)
# rowgroup_table_columns(1048576, 1, 64): 16384 pages bucketed to 64, + 4
TABLE_COLUMNS = 16388
point = PointSpec(
    contract_id=CID,
    axes={"n_rows": 6, "n_heads": 32, "n_pages": TABLE_COLUMNS, "table_columns": TABLE_COLUMNS,
          "topk": 512, "topk_blocks": 2048},
    dtypes={"q_fp4": "uint8", "q_scale": "uint8", "weights": "bfloat16", "k_payload": "uint8",
            "k_scale": "uint8", "page_table": "int32", "seq_lens": "int32", "page_indices": "int32",
            "raw_indices": "int32", "candidate_ids": "int32", "candidate_lens": "int32"},
    attrs={"rows_per_seq": 6},
    layout_variant_name="row_major",
)
# sglang 0.5.23 decode graph sizes with speculative decoding (generate_decode_cuda_graph_batch_sizes), <= 40
BATCHES = [*range(1, 9), *range(10, 33, 2), 40]
workloads = [contract.workload_for(point.model_copy(update={"axes": {**point.axes, "n_rows": 6 * b}}), {})
             for b in BATCHES]
sources = []
if len(sys.argv) > 1:
    sources = [SourceFile(path=f.name, content=f.read_text(encoding="utf-8"))
               for f in sorted(Path(sys.argv[1]).glob("*.py"))]
kernel = {
    "language": "flydsl",
    "targets": [{"arch": "gfx950", "hardware": "MI355X"}],
    "entry_point": "kernel.py::run",
    "requires": {"flydsl": ">=0.4.0", "triton": ">=3.8"} if sources else {},
    "author": "Hyperloom KernelForge (dsv41_indexer_decode)",
    "sources": sources,
}
schema = contract.narrow(point, workloads=workloads, kernel=kernel)
print("run's parameters:", ", ".join(schema.kernel_call_keys))
print("workloads:", len(workloads))
if not sources:
    sys.exit()
path = op_dir(contract.op_package) / schema.relative_path()
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(schema.schema_text(), encoding="utf-8")
print(path)
