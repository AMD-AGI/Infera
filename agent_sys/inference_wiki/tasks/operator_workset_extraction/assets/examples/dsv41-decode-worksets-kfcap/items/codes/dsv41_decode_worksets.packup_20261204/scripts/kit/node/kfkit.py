#!/usr/bin/env python3
"""Helpers of the dsv41 decode KF kit (forge2, 2026-12-02). Pure python + json; no torch import.

  kfkit.py anchor OP CORR_JSON PERF1_JSON PERF2_JSON INMODEL_JSON CEILING_DB TOL OUT_JSON [ALLOW_UNANCHORED 0|1]
      incumbent anchor: correctness of the production baseline on the full set, timing twice, ratio to the in-model
      per-call time (tool2) per case and per bin; gate = min(ceiling, incumbent worst SNR - 3 dB). Exit 0 PASS, 1 FAIL.
  kfkit.py compare BASE1 CAND BASE2 CAND_CORR OUT_JSON
      independent re-measure verdict: per case speedup = mean(base1, base2) / cand, per-bin weighted speedup
      (weights = calls/step), noise floor 1 + 2.83 x max RSD, as-dispatched variant, verdict >= 2.0 / 1.5 / < 1.5.
  kfkit.py srccheck ENGINE_DIR
      every editable source in the engine (EDITABLE_SOURCES.json) == the installed image file (sha256). Exit 1 on diff.
  kfkit.py status FR NS
      one STATUS.md for the leader from the node-local run dirs (phase files, Forge events, logs, re-measures, GPUs).
"""
import hashlib
import json
import math
import os
import pathlib
import sys
import time


def _shapes(path):
    d = json.loads(pathlib.Path(path).read_text())
    return {s["case_id"]: s for op in d["operators"] for s in op["shapes"]}, d


def _gm(xs):
    xs = [x for x in xs if x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def anchor(op, corr, perf1, perf2, inmodel, ceiling, tol, out, allow_unanchored="0"):
    ceiling, tol = float(ceiling), float(tol)
    cs, cd = _shapes(corr)
    p1, _ = _shapes(perf1)
    p2, _ = _shapes(perf2)
    ref = json.loads(pathlib.Path(inmodel).read_text())["ops"].get(op, {})
    worst = min(s["snr_db"] for s in cs.values())
    gate = min(ceiling, worst - 3.0)
    rows, per_bin = [], {"S": [], "M": []}
    us = {cid: 1000.0 * (p1[cid]["weighted_mean_ms"] + p2[cid]["weighted_mean_ms"]) / 2 for cid in p1 if cid in p2}
    spread = {cid: abs(p1[cid]["weighted_mean_ms"] - p2[cid]["weighted_mean_ms"]) /
              min(p1[cid]["weighted_mean_ms"], p2[cid]["weighted_mean_ms"]) for cid in us}
    pairs = []
    for cid, v in us.items():
        b = p1[cid]["bin"]
        if cid in ref:
            pairs.append((cid, b, v, ref[cid]))
        elif cid.startswith("gate_up_M"):
            m = cid.split("_M")[1]
            dn = f"down_M{m}"
            if dn in us and f"shared_pair_M{m}" in ref:
                pairs.append((f"shared_pair_M{m}", b, v + us[dn], ref[f"shared_pair_M{m}"]))
    for cid, b, v, r in pairs:
        ratio = v / r
        per_bin[b].append(ratio)
        rows.append({"case": cid, "bin": b, "ws_us": round(v, 3), "inmodel_us": r, "ratio": round(ratio, 4),
                     "flag": "" if abs(ratio - 1) <= tol else ("WARN" if abs(ratio - 1) <= 0.25 else "FAR")})
    bins = {b: {"n": len(v), "geomean_ratio": round(_gm(v), 4), "pass": bool(v) and abs(_gm(v) - 1) <= tol}
            for b, v in per_bin.items()}
    # correctness here is judged against the pre-seal ceiling, so the incumbent only has to be finite and sane
    unanchored = not rows and allow_unanchored == "1"
    if unanchored:
        bins = {"note": {"n": 0, "geomean_ratio": None, "pass": True}}
    ok = math.isfinite(worst) and worst > 10.0 and all(x["pass"] for x in bins.values())
    doc = {"op": op, "verdict": ("PASS-UNANCHORED" if unanchored else "PASS") if ok else "FAIL", "incumbent_worst_snr_db": worst, "gate_db": round(gate, 3),
           "ceiling_db": ceiling, "tolerance": tol, "bins": bins,
           "max_run_spread": round(max(spread.values()), 4) if spread else None,
           "spread_over_2pct": sorted(c for c, s in spread.items() if s > 0.02), "cases": rows,
           "unanchored_cases": sorted(set(us) - {r["case"] for r in rows} - {c for c in us if c.startswith("down_M")}),
           "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    pathlib.Path(out).write_text(json.dumps(doc, indent=1))
    print(f"anchor {op}: {doc['verdict']} gate {gate:.2f} dB (worst incumbent SNR {worst:.2f}); "
          + " ".join(f"{b}: gm {v['geomean_ratio']} n={v['n']}" for b, v in bins.items())
          + f"; far cases {[r['case'] for r in rows if r['flag'] == 'FAR']}")
    return 0 if ok else 1


def compare(base1, cand, base2, cand_corr, out):
    b1, _ = _shapes(base1)
    b2, _ = _shapes(base2)
    cs, _ = _shapes(cand)
    cc, cd = _shapes(cand_corr)
    rows = []
    rsd = 0.0
    for cid, c in cs.items():
        tb = (b1[cid]["weighted_mean_ms"] + b2[cid]["weighted_mean_ms"]) / 2
        tc = c["weighted_mean_ms"]
        rsd = max(rsd, b1[cid]["rsd"], b2[cid]["rsd"], c["rsd"])
        rows.append({"case": cid, "bin": c["bin"], "w": c["weight"], "base_us": round(1000 * tb, 3),
                     "cand_us": round(1000 * tc, 3), "speedup": round(tb / tc, 4),
                     "snr_db": cc.get(cid, {}).get("snr_db")})
    floor = 1 + 2.83 * rsd
    bins = {}
    for b in ("S", "M"):
        rs = [r for r in rows if r["bin"] == b]
        if not rs:
            continue
        sb = sum(r["w"] * r["base_us"] for r in rs)
        sc = sum(r["w"] * r["cand_us"] for r in rs)
        sd = sum(r["w"] * min(r["cand_us"], r["base_us"]) for r in rs)
        s, sdisp = sb / sc, sb / sd
        bins[b] = {"weighted_speedup": round(s, 4), "as_dispatched": round(sdisp, 4),
                   "min_case": round(min(r["speedup"] for r in rs), 4),
                   "verdict": "TARGET>=2x" if s >= 2.0 else ("E2E-CANDIDATE>=1.5x" if s >= 1.5 else "PACK-ONLY<1.5x")}
    doc = {"correctness_passed": cd.get("passed", False), "gate_db": cd.get("gate_db"), "noise_floor": round(floor, 4),
           "bins": bins, "cases": rows, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    pathlib.Path(out).write_text(json.dumps(doc, indent=1))
    print("compare: correctness", doc["correctness_passed"], "noise", doc["noise_floor"],
          " ".join(f"{b}: {v['weighted_speedup']}x ({v['verdict']}, min case {v['min_case']})" for b, v in bins.items()))
    return 0


def srccheck(engine):
    import importlib.util
    eng = pathlib.Path(engine)
    es = json.loads((eng / "EDITABLE_SOURCES.json").read_text())
    roots = {}
    for owner in ("aiter", "sglang"):
        spec = importlib.util.find_spec(owner)
        roots[owner] = pathlib.Path(list(spec.submodule_search_locations)[0]).parent if spec else None
    bad = 0
    for s in es["sources"]:
        inst = roots[s["owner"]] / s["rel"] if roots[s["owner"]] else None
        if inst is None or not inst.is_file():
            print(f"SRC-MISSING {s['rel']} (installed {inst})")
            bad += 1
            continue
        h = hashlib.sha256(inst.read_bytes()).hexdigest()
        if h != s["sha256"]:
            print(f"SRC-DIFF {s['rel']}: engine {s['sha256'][:12]} installed {h[:12]} ({inst})")
            bad += 1
        else:
            print(f"SRC-OK {s['rel']}")
    return 1 if bad else 0


def _tail_events(p, n=400):
    if not p.is_file():
        return []
    lines = p.read_text(errors="replace").splitlines()[-n:]
    out = []
    for ln in lines:
        try:
            out.append(json.loads(ln))
        except ValueError:
            pass
    return out


def _age(p):
    return f"{(time.time() - p.stat().st_mtime) / 60:.0f} min" if p.exists() else "-"


def status(fr, ns):
    fr, ns = pathlib.Path(fr), pathlib.Path(ns)
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    L = [f"# dsv41 decode KF status {now} (node {os.uname().nodename})", ""]
    L.append("| op | phase | anchor | forge events | rounds/KEEP | best mean_case_speedup (Forge search score) | "
             "forge.log age | last event |")
    L.append("|---|---|---|---|---|---|---|---|")
    for rd in sorted((fr / "runs").glob("*")):
        op = rd.name
        phase = (rd / "phase.txt").read_text().strip() if (rd / "phase.txt").is_file() else "-"
        anc = "-"
        if (rd / "anchor.json").is_file():
            a = json.loads((rd / "anchor.json").read_text())
            anc = f"{a['verdict']} gate {a['gate_db']} " + "/".join(
                f"{b}:{v['geomean_ratio']}" for b, v in a["bins"].items())
        ev = _tail_events(rd / "engine/forge_experiments/events.jsonl", 2000)
        its = [e for e in ev if e.get("type") == "iteration_result"]
        keeps = [e for e in its if str(e.get("decision", "")).upper().startswith("KEEP")]
        best = max((e.get("mean_case_speedup") or 0 for e in keeps), default=None)
        last = ev[-1] if ev else {}
        L.append(f"| {op} | {phase[:60]} | {anc} | {len(ev)} | {len(its)}/{len(keeps)} | {best} | "
                 f"{_age(rd / 'logs/forge.log')} | {last.get('ts', '-')} {last.get('type', '')} "
                 f"{last.get('decision', '')} |")
    L += ["", "## Independent re-measures (GPU 3, sealed workset, base/cand/base interleaved)", ""]
    for p in sorted((fr / "remeasure").glob("*/*/compare.json")):
        d = json.loads(p.read_text())
        L.append(f"- {p.parent.parent.name} {p.parent.name[:10]}: correctness {d['correctness_passed']}, "
                 + ", ".join(f"{b} {v['weighted_speedup']}x {v['verdict']} (min case {v['min_case']})"
                             for b, v in d["bins"].items()) + f", noise {d['noise_floor']}")
    for p in sorted((fr / "remeasure").glob("*/*/FAILED")):
        L.append(f"- {p.parent.parent.name} {p.parent.name[:10]}: FAILED {p.read_text().strip()[:120]}")
    smi = fr / "state/rocm_smi.txt"
    if smi.is_file():
        L += ["", "## GPUs (rocm-smi, monitor container)", "", "```", smi.read_text()[-2500:], "```"]
    hb = sorted(fr.glob("state/heartbeat_*"))
    if hb:
        L += ["", "## heartbeats", ""] + [f"- {p.name[10:]}: {p.read_text().strip()} ({_age(p)} ago)" for p in hb]
    ns.mkdir(parents=True, exist_ok=True)
    tmp = ns / ".STATUS.md.tmp"
    tmp.write_text("\n".join(L) + "\n")
    tmp.replace(ns / "STATUS.md")
    return 0


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    fn = {"anchor": anchor, "compare": compare, "srccheck": srccheck, "status": status}[cmd]
    sys.exit(fn(*args))


if __name__ == "__main__":
    main()
