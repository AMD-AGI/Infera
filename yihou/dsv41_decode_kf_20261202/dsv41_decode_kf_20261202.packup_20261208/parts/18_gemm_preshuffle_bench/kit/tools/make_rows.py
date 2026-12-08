"""Build inputs/rows.json: per (N, K) of the 5 AKLR mxfp8_linear schemas, every M to bench.

Sources (CPU only, run once when the kit was made):
  inputs/schemas/*.json     the 5 schemas of AKLR PR #511 head 600448ee5 (118 workloads in total)
  inputs/trace_points.txt   "N K M result reason count" from AKLR_TRACE lines of the D engine (0.5.23 image, AKLR head
                            c5d8d2ae, runs s16-{alf3,aln3,alm3}), extracted by the kit maker; count = trace lines
                            (warmup / graph capture calls, not replays)
Each row: m, in_schema, trace (dict reason -> count; empty when D never traced that M).
usage: python3 -I tools/make_rows.py <kit dir>
"""
import collections
import json
import pathlib
import sys

kit = pathlib.Path(sys.argv[1]).resolve()
schemas = {}
for p in sorted((kit / "inputs" / "schemas").glob("*.json")):
    d = json.loads(p.read_text())
    n, k = d["axes"]["n"]["value"], d["axes"]["k"]["value"]
    schemas[(n, k)] = {"file": p.name, "name": d["name"], "ms": sorted(w["axes"]["m"] for w in d["workloads"])}

trace = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
for line in (kit / "inputs" / "trace_points.txt").read_text().splitlines():
    n, k, m, result, reason, count = line.split()
    key = "served" if result == "served" else (reason if reason != "-" else result)
    trace[(int(n), int(k))][int(m)][key] += int(count)

out = {"sources": {"schemas": "AKLR PR #511 head 600448ee5 (aklr/plugins/sglang/layers/mxfp8_linear/impls/triton)",
                   "trace": "AKLR_TRACE, D engine c320 2P1D, 0.5.23 image, AKLR head c5d8d2ae, runs alf3/aln3/alm3"},
       "shapes": []}
for (n, k), s in sorted(schemas.items()):
    ms = sorted(set(s["ms"]) | set(trace[(n, k)]))
    rows = [{"m": m, "in_schema": m in s["ms"], "trace": dict(trace[(n, k)].get(m, {}))} for m in ms]
    out["shapes"].append({"n": n, "k": k, "schema_file": s["file"], "schema_name": s["name"],
                          "n_schema_rows": len(s["ms"]), "n_rows": len(rows), "rows": rows})
(kit / "inputs" / "rows.json").write_text(json.dumps(out, indent=1) + "\n")
for sh in out["shapes"]:
    served = sum(1 for r in sh["rows"] if "served" in r["trace"])
    print(f"N{sh['n']} K{sh['k']}: rows {sh['n_rows']} (schema {sh['n_schema_rows']}, traced-served {served}, "
          f"max M {sh['rows'][-1]['m']})")
print("total rows", sum(sh["n_rows"] for sh in out["shapes"]),
      "schema rows", sum(sh["n_schema_rows"] for sh in out["shapes"]))
