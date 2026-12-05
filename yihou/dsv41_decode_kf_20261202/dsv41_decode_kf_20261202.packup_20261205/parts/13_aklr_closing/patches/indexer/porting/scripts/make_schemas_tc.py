"""Rewrite the source and plain flydsl schemas of dsv4_low_ratio_indexer at another table_columns, with the
kernel sources taken unchanged from the schemas they replace (argv: old source json, old plain json,
--table-columns N). Workloads as before: n_rows = 6 x B, B = 1-8, 10-32 by 2, 40; n_pages = N."""
import argparse
import json
from pathlib import Path

from aklr.core.contract.locate import op_dir
from aklr.core.contract.registry import ContractRegistry
from aklr.core.contract.spec import PointSpec, SourceFile

ap = argparse.ArgumentParser()
ap.add_argument("source_json")
ap.add_argument("plain_json")
ap.add_argument("--table-columns", type=int, required=True)
args = ap.parse_args()
COLS = args.table_columns
BATCHES = [*range(1, 9), *range(10, 33, 2), 40]
I32 = "int32"
Q = {"q_fp4": "uint8", "q_scale": "uint8", "weights": "bfloat16", "k_payload": "uint8", "k_scale": "uint8"}
SEL = {"page_indices": I32, "raw_indices": I32}
specs = [
    (
        "dsv4_indexer_source_verify@1.0",
        args.source_json,
        {"n_rows": 6, "n_heads": 32, "n_pages": COLS, "table_columns": COLS, "topk": 512, "topk_blocks": 2048},
        {**Q, "page_table": I32, "seq_lens": I32, **SEL, "candidate_ids": I32, "candidate_lens": I32},
    ),
    (
        "dsv4_indexer_plain_verify@1.0",
        args.plain_json,
        {"n_rows": 6, "n_heads": 32, "n_pages": COLS, "table_columns": COLS, "topk": 512},
        {**Q, "page_table": I32, "seq_lens": I32, **SEL},
    ),
]
for cid, old, axes, dtypes in specs:
    old_kernel = json.loads(Path(old).read_text(encoding="utf-8"))["kernel"]
    contract = ContractRegistry.default().get(cid)
    point = PointSpec(contract_id=cid, axes=axes, dtypes=dtypes, attrs={"rows_per_seq": 6},
                      layout_variant_name="row_major")
    workloads = [contract.workload_for(point.model_copy(update={"axes": {**axes, "n_rows": 6 * b}}), {})
                 for b in BATCHES]
    kernel = {**old_kernel, "sources": [SourceFile(**s) for s in old_kernel["sources"]]}
    schema = contract.narrow(point, workloads=workloads, kernel=kernel)
    path = op_dir(contract.op_package) / schema.relative_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(schema.schema_text(), encoding="utf-8")
    print(cid, len(workloads), path)
