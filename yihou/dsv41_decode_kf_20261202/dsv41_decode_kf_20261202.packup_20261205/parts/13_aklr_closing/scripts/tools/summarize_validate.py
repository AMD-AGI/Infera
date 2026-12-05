#!/usr/bin/env python3
"""Per-op summary of AKLR validation-report/report.md files (packup 20261204b, part 9).
Usage: python3 -I summarize_validate.py <report.md> [...]  -> markdown on stdout.
Op is inferred from the schema name: fused_moe=moe, indexer=indexer, sparse_decode=smla, hc_boundary=mhc, mxfp8_linear=gemm.
speedup = the report's 'speedup' column (candidate vs opponent); 'ratio' is the capped geometric-mean ratio AKLR gates on."""
import sys, re, statistics
OPS = [("fused_moe", "moe"), ("indexer", "indexer"), ("sparse_decode", "smla"), ("hc_boundary", "mhc"), ("mxfp8_linear", "gemm")]
def op_of(s):
    for k, v in OPS:
        if k in s: return v
    return "other"
for path in sys.argv[1:]:
    txt = open(path).read().replace("&#95;", "_")
    head = txt.splitlines()[0]
    meta = next((l for l in txt.splitlines() if l.startswith("head `")), "")
    rows = {}
    for l in txt.splitlines():
        c = [x.strip() for x in l.split("|")]
        if len(c) < 11 or c[3] in ("verdict", "---") or "/" not in c[1]: continue
        try: sp = float(c[6])
        except ValueError: sp = None
        sch = c[1].split("/")[1]
        rows.setdefault(op_of(c[1]), []).append((sch, c[2], c[3], sp))
    print(f"### {path}\n\n{head.lstrip('# ')} | {meta}\n")
    print("| op | schemas | workloads | passed | not_faster (demoted) | numeric_mismatch (demoted) | platform_fault | speedup min / median / max (all rows with a number) |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for op in ["mhc", "gemm", "smla", "indexer", "moe", "other"]:
        r = rows.get(op)
        if not r: continue
        n = lambda k: sum(1 for x in r if x[2].startswith(k))
        sps = [x[3] for x in r if x[3] is not None]
        sp = f"{min(sps):.2f} / {statistics.median(sps):.2f} / {max(sps):.2f}" if sps else "-"
        print(f"| {op} | {len(set(x[0] for x in r))} | {len(r)} | {n('passed')} | {n('not_faster')} | {n('numeric_mismatch')} | {n('platform_fault')} | {sp} |")
    print()
