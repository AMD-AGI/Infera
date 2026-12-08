#!/usr/bin/env python3
"""build_measured_force.py <aklr tree> <rid-6 measured dir> <out measured_force dir> <out merged dir>

Perf-only arm (user 2026-12-08): copies the rid-6 measured schema files of the two forced contracts (mxfp8_linear@1.0,
dsv4_sparse_decode@1.0) and edits every workload so that it qualifies at AKLR_MIN_SPEEDUP 1.05
(WorkloadSpec.qualifies, aklr/core/contract/spec/_workloads.py:42-45): accuracy "failed" -> "passed";
speedup None or < 1.05 -> 1.05 (accuracy None -> "passed"). microseconds kept. Each edited file is re-serialized by
AKLR's own schema_text() and re-read by ContractRegistry.parse_schema + schema_errors (the loader dispatch uses,
aklr/core/contract/registry.py:115-148), so the pydantic validators accept it.
Writes <out measured_force>/EDITS.json and SUMMARY.json; <out merged> = full rid-6 measured dir with the forced files
replacing theirs (AKLR_MEASURED_DIR takes ONE dir, env.py:113-116; read_schemas picks measured_dir/<repo path> per
committed file, registry.py:130-132)."""

import json
import shutil
import sys
from pathlib import Path

TREE, RID6, OUT, MERGED = map(Path, sys.argv[1:5])
sys.path.insert(0, str(TREE))
from aklr.core.contract.registry import ContractRegistry  # noqa: E402

FORCED = {"mxfp8_linear@1.0", "dsv4_sparse_decode@1.0"}
MIN = 1.05
reg = ContractRegistry.default()
edits, summary = [], {}
for path in sorted(RID6.rglob("*.json")):
    rel = path.relative_to(RID6)
    data = path.read_bytes()
    cid = json.loads(data).get("contract_id")
    if cid not in FORCED:
        continue
    schema = reg.parse_schema(data, str(path))
    assert not reg.get(cid).schema_errors(path, schema), reg.get(cid).schema_errors(path, schema)
    s = summary.setdefault(cid, {"files": 0, "workloads": 0, "already_qualifying": 0, "edited_not_qualified": 0,
                                 "edited_inaccurate": 0, "edited_not_measured": 0})
    s["files"] += 1
    new_w = []
    for w in schema.workloads:
        s["workloads"] += 1
        if w.qualifies(MIN):
            s["already_qualifying"] += 1
            new_w.append(w)
            continue
        kind = ("inaccurate" if w.accuracy == "failed" else "not_measured" if w.speedup is None else "not_qualified")
        s[f"edited_{kind}"] += 1
        sp = w.speedup if (w.speedup is not None and w.speedup >= MIN) else MIN
        nw = w.model_copy(update={"accuracy": "passed", "speedup": sp})
        new_w.append(nw)
        edits.append({"file": str(rel), "contract_id": cid, "axes": dict(w.axes), "kind": kind,
                      "old": {"accuracy": w.accuracy, "speedup": w.speedup},
                      "new": {"accuracy": "passed", "speedup": sp}})
    text = schema.model_copy(update={"workloads": tuple(new_w)}).schema_text()
    dst = OUT / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text)
    # validation with AKLR's own loader (pydantic validators + canonical-text + E1-E9 checks)
    back = reg.parse_schema(dst.read_bytes(), str(dst))
    errs = reg.get(cid).schema_errors(dst, back)
    assert not errs, errs
    assert all(w.qualifies(MIN) for w in back.workloads), dst
    assert [w.axes for w in back.workloads] == [w.axes for w in schema.workloads], dst

(OUT / "EDITS.json").write_text(json.dumps(edits, indent=1) + "\n")
(OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=1) + "\n")
# merged single dir for AKLR_MEASURED_DIR
shutil.copytree(RID6, MERGED, dirs_exist_ok=False)
for f in sorted(OUT.rglob("*.json")):
    if f.name in ("EDITS.json", "SUMMARY.json"):
        continue
    rel = f.relative_to(OUT)
    assert (MERGED / rel).is_file(), f"forced file not in rid-6 dir: {rel}"
    shutil.copyfile(f, MERGED / rel)
print(json.dumps(summary, indent=1))
print("edits", len(edits))
