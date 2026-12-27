#!/usr/bin/env python3
"""Rebuild calib_families.md and calib_top_kernels.md from calib_table.py's table.json (CPU, stdlib only).

Written 2026-12-04 for the KB handoff: the script that wrote both files on 2026-12-02 was not saved. This one was
written afterwards and checked against the saved outputs (byte-equal tables; see README Watch out). It reads the
per-rank, per-stage kernel rows of table.json ([name, calls/step, ms/step, median us, bucket]), maps each kernel
name to a decode op family with family_remap/kernel_table.py DEFAULT_RULES (first regex match wins), averages over
ranks and prints shares of the summed kernel ms/step.

Usage: calib_families_regen.py TABLE_JSON --families OUT.md --top-kernels OUT.md [--tag v200c2] [--top 40]
"""
import argparse
import importlib.util
import json
import os
import re
import statistics
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def load_rules():
    spec = importlib.util.spec_from_file_location("kernel_table", os.path.join(HERE, "kernel_table.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return [(re.compile(r, re.I), f) for r, f in mod.DEFAULT_RULES]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("table_json")
    ap.add_argument("--families", required=True)
    ap.add_argument("--top-kernels", required=True)
    ap.add_argument("--tag", default="v200c2")
    ap.add_argument("--top", type=int, default=40)
    a = ap.parse_args()
    rules = load_rules()

    def fam(name):
        for r, f in rules:
            if r.search(name):
                return f
        return "other"

    ranks = json.load(open(a.table_json))
    n = len(ranks)
    fam_out, top_out = [""], [""]   # both saved files start with an empty line
    for st in ("DRAFT", "VERIFY"):
        stages = [r["stages"][st] for r in ranks]
        F = defaultdict(float)
        for s in stages:
            for k in s["kernels"]:
                F[fam(k[0])] += k[2] / n
        tot = sum(F.values())
        fam_out.append(f"## {st}: bs median {[s['bs_median'] for s in stages]}, GPU span ms/step per rank "
                       f"{[round(s['gpu_span_ms_per_step'], 2) for s in stages]}, kernel ms/step sum {tot:.2f}")
        fam_out += ["| family | ms/step (rank mean) | share |", "|---|---|---|"]
        fam_out += [f"| {f} | {v:.3f} | {v / tot:.1%} |" for f, v in sorted(F.items(), key=lambda x: -x[1])]
        fam_out.append("")
    for st in ("VERIFY", "DRAFT"):
        stages = [r["stages"][st] for r in ranks]
        bs = round(statistics.mean(s["bs_median"] for s in stages))
        ms, calls, med = defaultdict(float), defaultdict(float), defaultdict(float)
        for s in stages:
            for k in s["kernels"]:
                ms[k[0]] += k[2] / n
                calls[k[0]] += k[1] / n
                med[k[0]] += k[3] / n   # plain accumulation (not sum()): keeps the saved rounding
        tot = sum(ms.values())
        top_out += [f"## {st} (calib {a.tag}, D bs~{bs}/rank, mean of {n} ranks)", "",
                    "| kernel | calls/step | ms/step | share | median us |", "|---|---|---|---|---|"]
        for k, v in sorted(ms.items(), key=lambda x: -x[1])[: a.top]:
            top_out.append(f"| `{k[:100]}` | {calls[k]:.0f} | {v:.3f} | {v / tot:.1%} | {med[k]:.1f} |")
        top_out.append("")
    for path, lines in ((a.families, fam_out), (a.top_kernels, top_out)):
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            f.write("\n".join(lines))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)


if __name__ == "__main__":
    main()
