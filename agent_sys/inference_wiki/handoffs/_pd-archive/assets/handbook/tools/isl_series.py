#!/usr/bin/env python3
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
# isl_series - does the closed-loop workload itself drift inside a run?
# Purpose : profiling-phase requests per bucket of request start: count, ISL mean, ISL p90, OSL mean, sum of ISL
#           (k tokens started) (handoff:analysis-toolkit; handoff:measurement-discipline node judge-beyond-score).
# Inputs  : argv[1] = aiperf profile_export.jsonl of one run; argv[2] bucket minutes (default 10).
# Outputs : stdout table.
# Origin  : pack-up llrepro-c104-tail (2026-10-28), scripts/isl_series (identical since 10-26); logic unchanged.
"""usage: python3 -I isl_series.py <profile_export.jsonl> [bucket_min=10]"""

import json
import sys

B = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
rows = []
for line in open(sys.argv[1]):
    try:
        d = json.loads(line)
    except ValueError:
        continue
    md, m = d.get("metadata", {}), d.get("metrics", {})
    if md.get("benchmark_phase") != "profiling" or "input_sequence_length" not in m:
        continue
    rows.append(
        (
            md["request_start_ns"],
            m["input_sequence_length"]["value"],
            m.get("output_sequence_length", {}).get("value", 0),
        )
    )
t0 = min(r[0] for r in rows)
bk = {}
for s, i, o in rows:
    bk.setdefault(int((s - t0) / 1e9 / 60 // B), []).append((i, o))
print("bucket(min) | n | ISL mean | ISL p90 | OSL mean | sum(ISL) k-tokens started")
for b in sorted(bk):
    v = bk[b]
    isl = sorted(x[0] for x in v)
    print(
        f"{int(b * B):3d} | {len(v):5d} | {sum(isl) / len(v):8.0f} | {isl[int(0.9 * len(isl))]:8.0f} | {sum(x[1] for x in v) / len(v):6.0f} | {sum(isl) / 1e3:9.0f}"
    )
