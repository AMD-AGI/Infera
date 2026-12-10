#!/usr/bin/env python3
"""kfov_hits.py: Forge overlay hit counters per arm, from the kfov state files the overlay writes into the D run dir
(<run dir>/d0/kfov/kfov_state_<pid>.json every KFOV_DUMP_S s, kfov_<pid>.json at activation/exit). Stdlib only.

Usage: kfov_hits.py --arm <name>=<run dir>[,<run dir>...] [--arm ...] [--keys smla,topk,idx] --out <prefix>
Per arm/run: the D scheduler processes = files whose "hits" are non-empty (latest kfov_state_* per pid, else kfov_*);
hits summed over those processes, per key; keys grouped by prefix. The counters are incremented in Python by the shims
(kfov sitecustomize _hit); which calls they count under CUDA graphs (capture only, or eager too) is not established
here. Arithmetic only. Writes <prefix>.md / .json.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


def run_hits(rd):
    k = Path(rd) / "d0" / "kfov"
    per = {}
    for pat in ("kfov_*.json", "kfov_state_*.json"):   # state files (later) override activation reports of the same pid
        for p in sorted(k.glob(pat)):
            if p.name.endswith(".tmp"):
                continue
            try:
                d = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            if d.get("hits"):
                per[d.get("pid", p.name)] = {"file": p.name, "hits": d["hits"], "time": d.get("time")}
    tot = defaultdict(int)
    for v in per.values():
        for key, n in v["hits"].items():
            tot[key] += n
    return {"processes": len(per), "files": sorted(v["file"] for v in per.values()), "hits": dict(tot)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--keys", default="smla,topk,idx,mhc,gemm,moe")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res, L = {}, ["# Forge overlay hit counters per arm (kfov_hits.py; Python-side shim counters)", ""]
    for x in a.arm:
        name, v = x.split("=", 1)
        for i, rd in enumerate(p for p in v.split(",") if p):
            h = run_hits(rd)
            res[f"{name}.{i + 1}"] = h | {"run": rd}
            L += [f"## {name} run {i + 1}: {rd}", "", f"processes with hits: {h['processes']} ({', '.join(h['files'][:8])})", ""]
            if not h["hits"]:
                L += ["no hits (no kfov dir, or the overlay never counted)", ""]
                continue
            grp = defaultdict(int)
            for key, n in h["hits"].items():
                grp[next((p for p in a.keys.split(",") if key.startswith(p)), "other")] += n
            L += ["| key group | hits |", "|---|---|"] + [f"| {g} | {n} |" for g, n in sorted(grp.items())] + [""]
            L += ["| key | hits |", "|---|---|"] + [f"| {k} | {n} |" for k, n in sorted(h["hits"].items(), key=lambda kv: (-kv[1], kv[0]))[:60]] + [""]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".json").write_text(json.dumps(res, indent=1))
    Path(a.out + ".md").write_text("\n".join(L) + "\n")
    print(a.out + ".md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
