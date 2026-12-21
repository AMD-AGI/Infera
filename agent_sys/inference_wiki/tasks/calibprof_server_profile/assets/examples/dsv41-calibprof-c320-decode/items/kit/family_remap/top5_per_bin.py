#!/usr/bin/env python3
"""Top-5 decode op families per D running/rank bin (CPU, stdlib only).

Written 2026-12-14 for the KB golden flow (step 4, profiling). Inputs are files of this handoff:
  calib_families.md   family roll-up of the calibrated-fork window (family_remap/calib_families_regen.py output);
                      VERIFY and DRAFT tables, rank-mean ms per DSPARK iteration.
  t3_grid_families.md tool3 (in-process whole-step bench, torch.profiler) family table per point (B/rank x L),
                      GPU kernel ms per DSPARK iteration, mean of 4 ranks (copied from the 12-04 packup part 1).
Output: a CSV (bin,rank,family,ms_per_iter,share_pct,point,source,basis_ms) and a markdown table; with
--summary-json, the same rows are also merged into that summary.json as key top5_per_bin (one entry per point:
bin, point, source, basis_ms, top5 = [{family, ms_per_iter, share_pct}]) and key top5_note (only if absent); its
other keys are kept as they are.

Points (bins of the user's bar: D running/rank 0-20 and 20-40):
  bin 20-40: calib e2e window (bs median 36-38/rank), VERIFY+DRAFT rows summed per family  [primary, calibrated fork]
             tool3 B32 L128k                                                                 [cross-check]
  bin 0-20:  tool3 B8 L128k and B16 L128k                                                    [in-process; no calib window]
Share basis: the summed family ms of that point (calib: VERIFY + DRAFT kernel sum; tool3: TOTAL busy, which also holds
~0.4 ms of kernels outside the two forwards). Ranks are by ms within the point.

Usage: top5_per_bin.py CALIB_FAMILIES_MD T3_GRID_FAMILIES_MD --csv OUT.csv --md OUT.md [--summary-json SUMMARY.json]
"""
import argparse
import csv
import io
import json
import os
import re
from collections import defaultdict

TOP5_NOTE = ('Top-5 op families per D running/rank bin; share = family ms / summed family ms of the same point (calib: VERIFY+DRAFT kernel sum; tool3: TOTAL busy). Only bin 20-40 has a calibrated-fork window (this run); bin 0-20 rows come from tool3 (in-process bench, torch.profiler) and are context, not calibrated attribution.')
T3_POINTS = [("0-20", "b8_l128k"), ("0-20", "b16_l128k"), ("20-40", "b32_l128k")]


def md_tables(text):
    """Yield (heading, rows) for each markdown table; rows are lists of cell strings without the header rule."""
    heading, rows = None, []
    for line in text.splitlines() + [""]:
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not all(re.fullmatch(r"-+", c) for c in cells):
                rows.append(cells)
            continue
        if rows:
            yield heading, rows
            rows = []
        if line.strip():
            heading = line.strip()


def calib_point(text):
    fam = defaultdict(float)
    seen = set()
    for heading, rows in md_tables(text):
        m = re.match(r"## (VERIFY|DRAFT):", heading or "")
        if not m:
            continue
        seen.add(m.group(1))
        for cells in rows[1:]:
            fam[cells[0]] += float(cells[1])
    if seen != {"VERIFY", "DRAFT"}:
        raise SystemExit(f"calib families: expected VERIFY and DRAFT tables, found {sorted(seen)}")
    return dict(fam)


def t3_points(text):
    for _, rows in md_tables(text):
        header = rows[0]
        if header[0] != "family":
            continue
        out = {}
        for _, col in T3_POINTS:
            j = header.index(col)
            out[col] = {r[0]: float(r[j]) for r in rows[1:] if r[0] not in ("TOTAL busy", "VERIFY", "DRAFT", "outside")}
            total = next(float(r[j]) for r in rows[1:] if r[0] == "TOTAL busy")
            out[col]["__total__"] = total
        return out
    raise SystemExit("t3 grid: no table with a 'family' header")


def top5(fam, basis):
    ranked = sorted(((v, k) for k, v in fam.items() if not k.startswith("__")), reverse=True)[:5]
    return [(i + 1, k, v, 100.0 * v / basis) for i, (v, k) in enumerate(ranked)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("calib_families_md")
    ap.add_argument("t3_grid_families_md")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--md", required=True)
    ap.add_argument("--summary-json", help="merge the rows into this summary.json as key top5_per_bin")
    a = ap.parse_args()

    points = []
    cal = calib_point(open(a.calib_families_md).read())
    cal_basis = sum(cal.values())
    points.append(("20-40", "calib e2e c320 bs36-38/rank ctx~250k", "calibrated rocprofiler fork, live PD D engine", cal, cal_basis))
    t3 = t3_points(open(a.t3_grid_families_md).read())
    for b, col in T3_POINTS:
        f = t3[col]
        bs, ls = col.split("_")
        points.append((b, f"tool3 B{bs[1:]} L{ls[1:]}", "tool3 in-process bench (torch.profiler), not the fork", f, f["__total__"]))

    def order(p):
        b = re.search(r" B(\d+) ", p[1] + " ")
        return (p[0], 0 if p[2].startswith("calibrated") else 1, int(b.group(1)) if b else 0)
    points.sort(key=order)

    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["bin", "rank", "family", "ms_per_iter", "share_pct", "point", "source", "basis_ms"])
    md = ["# Top-5 decode op families per D running/rank bin (DSv4.1-Flash SGLang 1.0 PD D engine, MI355X)", "",
          "Generated by items/kit/family_remap/top5_per_bin.py from items/result/calib_families.md and",
          "items/result/context/t3_grid_families.md. ms = GPU kernel ms per DSPARK iteration (draft + verify), rank mean.",
          "share = ms / basis_ms of the same point. Only bin 20-40 has a calibrated-fork window; bin 0-20 rows are tool3.", ""]
    per_bin = []
    for b, point, source, fam, basis in points:
        rows = top5(fam, basis)
        per_bin.append({"bin": b, "point": point, "source": source, "basis_ms": round(basis, 2),
                        "top5": [{"family": k, "ms_per_iter": round(v, 3), "share_pct": round(s, 1)}
                                 for _, k, v, s in rows]})
        md += [f"## bin {b}: {point} ({source}); basis {basis:.2f} ms; top-5 = {sum(r[3] for r in rows):.1f}%", "",
               "| rank | family | ms/iter | share |", "|---|---|---|---|"]
        for rank, k, v, s in rows:
            w.writerow([b, rank, k, f"{v:.3f}", f"{s:.1f}", point, source, f"{basis:.2f}"])
            md.append(f"| {rank} | {k} | {v:.3f} | {s:.1f}% |")
        md.append("")
    outs = [(a.csv, buf.getvalue()), (a.md, "\n".join(md))]
    if a.summary_json:
        summary = json.load(open(a.summary_json))
        summary.setdefault("top5_note", TOP5_NOTE)
        summary["top5_per_bin"] = per_bin
        outs.append((a.summary_json, json.dumps(summary, indent=1)))
    for path, text in outs:
        with open(path + ".tmp", "w") as fh:
            fh.write(text)
        os.replace(path + ".tmp", path)


if __name__ == "__main__":
    main()
