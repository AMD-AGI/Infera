#!/usr/bin/env python3
"""triton_cache_scan.py: list compiled Triton/Gluon kernels in a Triton cache dir (gap kit v3b E2 evidence). Stdlib only.

Usage: triton_cache_scan.py <cache dir> [--name sparse_mla] [--since <file>] --out <prefix>
For every <cache>/<hash>/<kernel>.json whose kernel name contains --name: cache dir hash, kernel name, the metadata fields
present (hash, shared = LDS bytes, num_warps, num_stages, target, constants / constexprs if the metadata carries them),
and from <kernel>.amdgcn (if present) the count of scaled-MFMA instructions (v_mfma_scale*) vs all v_mfma*; mtime and
atime; new = mtime >= mtime of --since (e.g. the arm's aklr_arm.txt, written at arm start). Which MX_QK / EXACT
constexpr a binary was built with is only visible if the metadata or the kernel name carries it. Writes <prefix>.json/.md.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

KEEP = ("name", "hash", "shared", "num_warps", "num_stages", "num_ctas", "target", "constants", "constexprs", "arch",
        "waves_per_eu", "matrix_instr_nonkdim", "kpack", "triton_version")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cache")
    ap.add_argument("--name", default="sparse_mla")
    ap.add_argument("--since")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = os.stat(a.since).st_mtime if a.since and os.path.exists(a.since) else None
    rows = []
    root = Path(a.cache)
    for meta in sorted(root.glob("*/*.json")) if root.is_dir() else []:
        if meta.name.startswith("__grp__") or a.name not in meta.stem:
            continue
        try:
            m = json.loads(meta.read_text())
        except (OSError, ValueError):
            continue
        st = meta.stat()
        r = {"dir": meta.parent.name, "file": meta.name, "mtime": st.st_mtime, "atime": st.st_atime,
             "new": (st.st_mtime >= t0) if t0 is not None else None}
        r.update({k: m[k] for k in KEEP if k in m})
        g = meta.with_suffix(".amdgcn")
        if g.exists():
            txt = g.read_text(errors="replace")
            r["mfma_scale"] = len(re.findall(r"\bv_mfma_scale\w*", txt))
            r["mfma_all"] = len(re.findall(r"\bv_mfma\w*", txt))
            lds = re.search(r"\.group_segment_fixed_size:\s*(\d+)", txt)
            if lds:
                r["group_segment_fixed_size"] = int(lds.group(1))
        rows.append(r)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".json").write_text(json.dumps({"cache": str(root), "since": a.since, "kernels": rows}, indent=1, default=str))
    L = [f"# Triton cache kernels matching '{a.name}' in {root} (new = built after {a.since})", "",
         "| new | dir | kernel | shared (LDS B) | group_segment | warps | stages | v_mfma_scale | v_mfma all | constants |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (not r["new"], r["file"])):
        L.append(f"| {r['new']} | {r['dir'][:16]} | `{r.get('name', r['file'])[:90]}` | {r.get('shared', '-')} | {r.get('group_segment_fixed_size', '-')} | "
                 f"{r.get('num_warps', '-')} | {r.get('num_stages', '-')} | {r.get('mfma_scale', '-')} | {r.get('mfma_all', '-')} | "
                 f"{str(r.get('constants', r.get('constexprs', '-')))[:120]} |")
    Path(a.out + ".md").write_text("\n".join(L) + "\n")
    print(f"{a.out}.md ({len(rows)} kernels, {sum(1 for r in rows if r['new'])} new)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
