#!/usr/bin/env python3
"""Build the bench-vs-served cross-check of an operator workset (items/result/cross_check.{json,md}).

It compares, at ONE matched operating point, the per-family GPU ms per decode step of
  served  = the profile of the live deployment (e.g. a calibrated D-engine profile at the target concurrency) and
  bench   = the in-process tool run at the same graph bucket / context (e.g. tool3 whole spec step),
plus optional secondary rows (e.g. tool2 per-op rows), and records the row rule (graph buckets, rows per request,
DP-max padding) and the workset's exact row counts and GEMM shapes against the served shapes.
The verdict is recomputed independently by the package validator check_workset_cross_check from the same fields.

Usage:
  make_cross_check.py --spec SPEC.json --out-dir DIR
SPEC.json keys:
  served / bench: {"label", "source", "point", "tables": [{"file", "column"}...]}   summed per family over all
      markdown tables in each file whose header has a 'family' column and the named column
  exclude_rows: row names that are not families (default: TOTAL busy, VERIFY, DRAFT, outside, total GPU busy)
  tolerance: {"family_rel": 0.10, "min_share": 0.05, "share_hysteresis": 0.01, "step_rel": 0.05}
  explained: {family: "mechanism + the measurement that shows it"}   only for deviations beyond tolerance
  secondary: [{"label", "family", "file", "row", "column"}]   compared with the served family the same way
  rows: {"served_graph_buckets": [...], "bins": {"S": [1, 20], ...}, "rows_per_request": 6, "dp_ranks": 4,
         "dp_rule": "...", "workset_rows": {op: {"dp_max": bool, "factor": int, "rows": [...]}}}
  shapes: {"served_aiter_log": FILE (AITER tuned-config lines 'shape is M:.., N:.., K:..') |
           "served": {"NxK": [M...]}, "workset": {"NxK": [M...]}}
  matched_graph_bucket: int   the graph bucket both sides ran at
  bin_coverage: {bin: {"status": "matched"|"open", "reason": "..."}}   one entry per rows.bins key (rule F)
  notes: [str]
Relative file paths resolve against the SPEC's directory. Stdlib only.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT_EXCLUDE = ["TOTAL busy", "total GPU busy", "**total GPU busy**", "VERIFY", "DRAFT", "outside"]


def md_tables(text):
    """Yield (header, rows) for each markdown table in text."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|[\s\-:|]+\|\s*$", lines[i + 1]):
            head = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            rows, j = [], i + 2
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                rows.append([c.strip() for c in lines[j].strip().strip("|").split("|")])
                j += 1
            yield head, rows
            i = j
        else:
            i += 1


def num(s):
    m = re.search(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return float(m.group(0)) if m else None


def family_ms(base, tables, exclude):
    out = defaultdict(float)
    used = 0
    for t in tables:
        text = (base / t["file"]).read_text()
        for head, rows in md_tables(text):
            if "family" not in head or t["column"] not in head:
                continue
            fi, ci = head.index("family"), head.index(t["column"])
            used += 1
            for r in rows:
                if len(r) <= max(fi, ci):
                    continue
                name = r[fi].strip("* ")
                if name in exclude or r[fi] in exclude:
                    continue
                v = num(r[ci])
                if v is not None:
                    out[name] += v
    if not used:
        sys.exit(f"no table with columns 'family' and {[t['column'] for t in tables]} in {[t['file'] for t in tables]}")
    return {k: round(v, 4) for k, v in out.items()}


def row_value(base, s):
    text = (base / s["file"]).read_text()
    for head, rows in md_tables(text):
        if s["column"] not in head:
            continue
        ci = head.index(s["column"])
        for r in rows:
            if r and r[0].strip("`* ") == s["row"].strip("`* "):
                return num(r[ci])
    sys.exit(f"row {s['row']!r} column {s['column']!r} not found in {s['file']}")


def aiter_shapes(path):
    d = defaultdict(set)
    for line in path.read_text(errors="replace").splitlines():
        m = re.search(r"shape is M:(\d+), N:(\d+), K:(\d+)", line)
        if m:
            d[f"{m.group(2)}x{m.group(3)}"].add(int(m.group(1)))
    return {k: sorted(v) for k, v in sorted(d.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    spec_p = Path(a.spec).resolve()
    base = spec_p.parent
    spec = json.loads(spec_p.read_text())
    excl = set(spec.get("exclude_rows", DEFAULT_EXCLUDE))
    tol = {"family_rel": 0.10, "min_share": 0.05, "share_hysteresis": 0.01, "step_rel": 0.05}
    tol.update(spec.get("tolerance", {}))
    served = family_ms(base, spec["served"]["tables"], excl)
    bench = family_ms(base, spec["bench"]["tables"], excl)
    expl = spec.get("explained", {})
    fams = [{"family": f, "served_ms": served.get(f, 0.0), "bench_ms": bench.get(f, 0.0),
             "explained": expl.get(f, "")} for f in sorted(set(served) | set(bench), key=lambda f: -served.get(f, 0.0))]
    sec = [{"label": s["label"], "family": s["family"], "served_ms": served.get(s["family"], 0.0),
            "bench_ms": row_value(base, s), "explained": s.get("explained", "")} for s in spec.get("secondary", [])]
    shapes = dict(spec.get("shapes", {}))
    if "served_aiter_log" in shapes:
        shapes["served"] = aiter_shapes(base / shapes.pop("served_aiter_log"))
    out = {
        "schema": "workset_cross_check/1",
        "served": {k: v for k, v in spec["served"].items() if k != "tables"} | {
            "tables": spec["served"]["tables"], "kernel_ms_per_step": round(sum(served.values()), 4)},
        "bench": {k: v for k, v in spec["bench"].items() if k != "tables"} | {
            "tables": spec["bench"]["tables"], "kernel_ms_per_step": round(sum(bench.values()), 4)},
        "tolerance": tol, "families": fams, "secondary": sec, "rows": spec.get("rows", {}), "shapes": shapes,
        "matched_graph_bucket": spec.get("matched_graph_bucket"), "bin_coverage": spec.get("bin_coverage", {}),
        "notes": spec.get("notes", []),
    }
    sys.dont_write_bytecode = True  # keep the package / handoff tree free of __pycache__
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cross_check_rules import evaluate, verdict_of  # same rules as the validator
    problems, table = evaluate(out)
    out["verdict"] = verdict_of(out, problems)
    out["problems"] = problems
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    (od / "cross_check.json.tmp").write_text(json.dumps(out, indent=1) + "\n")
    (od / "cross_check.json.tmp").replace(od / "cross_check.json")
    md = [f"# Cross-check: {out['bench']['label']} vs {out['served']['label']}", "",
          f"Matched point: served {out['served'].get('point', '')}; bench {out['bench'].get('point', '')}.",
          f"Kernel ms per step: served {out['served']['kernel_ms_per_step']}, bench {out['bench']['kernel_ms_per_step']}.",
          f"Tolerance: {json.dumps(tol)}. Verdict: **{out['verdict']}**"
          + (" (matched bins: " + ", ".join(k for k, v in out["bin_coverage"].items() if v.get("status") == "matched")
             + "; open: " + ", ".join(k for k, v in out["bin_coverage"].items() if v.get("status") != "matched") + ")"
             if out["verdict"] == "partial" else "") + ".", "",
          "| comparison | served ms | bench ms | served share | bench share | rel dev | checked | result |",
          "|---|---|---|---|---|---|---|---|"]
    md += table
    md += ["", "Problems:" if problems else "Problems: none."] + [f"- {p}" for p in problems]
    md += ["", "Notes:"] + [f"- {n}" for n in out["notes"]]
    (od / "cross_check.md.tmp").write_text("\n".join(md) + "\n")
    (od / "cross_check.md.tmp").replace(od / "cross_check.md")
    print(f"verdict {out['verdict']}; {len(problems)} problem(s); wrote {od}/cross_check.{{json,md}}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
