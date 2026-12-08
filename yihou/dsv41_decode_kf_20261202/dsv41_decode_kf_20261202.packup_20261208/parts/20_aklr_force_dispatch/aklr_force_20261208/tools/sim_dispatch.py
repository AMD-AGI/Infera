#!/usr/bin/env python3
"""sim_dispatch.py <aklr tree> <measured dir> [<measured dir> ...]  (CPU only)

Per measured dir: the same steps as DispatchRegistry.init (aklr/core/runtime/dispatch/_registry.py:76-140) for the
two forced contracts, using AKLR's own code: ContractRegistry.read_schemas(op_package, measured_dir=...), the
kernel.sources filter, DeviceTarget.matches_target against the schemas' single declared target (the device is not
probed on CPU: the target taken is the one the schemas declare, gfx950/MI355X), then the REAL
DispatchTable.from_schemas(min_speedup=1.05) with a placeholder object instead of a built runnable (building needs a GPU;
from_schemas only stores it). Not reproduced: unmet_requirement (toolchain versions of the image) and the device probe.
Output: per contract, keys served (len(table.runnables)) and unserved keys by fallback reason."""

import json
import sys
from collections import Counter
from pathlib import Path

TREE = Path(sys.argv[1])
sys.path.insert(0, str(TREE))
import torch  # noqa: E402

from aklr.core.contract.registry import ContractRegistry  # noqa: E402
from aklr.core.platform.device import DeviceTarget  # noqa: E402
from aklr.core.runtime.dispatch._dispatcher import DispatchTable  # noqa: E402

FORCED = ("mxfp8_linear@1.0", "dsv4_sparse_decode@1.0")
reg = ContractRegistry.default()
out = {}
for mdir in map(Path, sys.argv[2:]):
    res = {}
    for cid in FORCED:
        contract = reg.get(cid)
        skipped = frozenset(c.contract_id for c in reg.contracts() if c.op_package == contract.op_package and c.contract_id != cid)
        schemas, errors = reg.read_schemas(contract.op_package, skipped_contract_ids=skipped, measured_dir=mdir)
        assert not errors, errors
        schemas = [(p, s) for p, s in schemas if s.kernel.sources and s.contract_id == cid]
        targets = {t for _, s in schemas for t in (s.kernel.targets or ())}
        assert len(targets) == 1, targets
        target = next(iter(targets))
        from_measured = sum(1 for p, _ in schemas if str(p).startswith(str(mdir.absolute())) or str(p).startswith(str(mdir)))
        triples = [(s, object(), s.workloads) for _, s in schemas if DeviceTarget.matches_target(target, s.kernel.targets)]
        table = DispatchTable.from_schemas(contract, torch.device("cpu"), triples, min_speedup=1.05)
        res[cid] = {
            "schema_files": len(schemas),
            "files_read_from_measured_dir": from_measured,
            "target": str(target),
            "workloads": sum(len(s.workloads) for _, s in schemas),
            "keys_served": len(table.runnables),
            "keys_unserved_by_reason": dict(Counter(r.value for r in table.fallback_reasons.values())),
        }
    out[str(mdir)] = res
print(json.dumps(out, indent=1))
