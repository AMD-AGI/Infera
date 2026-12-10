#!/usr/bin/env python3
"""moe_load.py: MoE expert-load statistics per arm from SGLang expert-distribution-recorder dumps (gap kit v3b, 12-10).

Usage: moe_load.py --arm <name>=<run dir>[,<run dir>...] [--arm ...] [--ep 4] --out <prefix>   (needs torch: run it in
       the image; the dumps are torch.save dicts)
Input: <run dir>/calib/expert/expert_distribution_recorder_<time>.pt (calib_finalize.sh copies them from D's
/tmp/calib/expert; calib_window.sh dumps one per profile window, mode "stat"): dict(rank, logical_count[, ...]);
logical_count = [buffered passes, layers, logical experts] (summed over passes here) or [layers, experts].
Per arm / run / dump: routed-token count, per-layer imbalance max/mean over experts, per-layer EP max-rank share
(experts split into --ep contiguous groups, max group / mean group), each averaged over layers; per arm: the
normalized per-layer distribution (all dumps summed) and its mean L1 distance to the first arm's (0 = same, 2 = disjoint).
Arithmetic only; zero counts are reported as such (e.g. a MoE path that does not call select_experts).
Writes <prefix>.md and <prefix>.json; exit 2 on input errors, 0 otherwise.
"""
import argparse
import json
import sys
from pathlib import Path


def load_counts(p, torch):
    d = torch.load(str(p), map_location="cpu", weights_only=False)
    lc = d["logical_count"] if isinstance(d, dict) else d
    lc = lc.to(torch.float64)
    n = None
    if lc.dim() == 3:
        n = int(lc.shape[0])
        lc = lc.sum(0)
    return lc, n


def stats(lc, ep):
    tot = float(lc.sum())
    if tot <= 0:
        return {"tokens": 0.0}
    L, E = lc.shape
    mean = lc.mean(1)
    ok = mean > 0
    imb = (lc.max(1).values[ok] / mean[ok])
    g = lc[:, : (E // ep) * ep].reshape(L, ep, E // ep).sum(2)
    gm = g.mean(1)
    ok2 = gm > 0
    ep_share = (g.max(1).values[ok2] / gm[ok2])
    return {"tokens": tot, "layers": L, "experts": E, "imbalance_mean": float(imb.mean()), "imbalance_max": float(imb.max()),
            "ep_max_over_mean_mean": float(ep_share.mean()), "ep_max_over_mean_max": float(ep_share.max())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--ep", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    arms = {}
    for x in a.arm:
        k, v = x.split("=", 1)
        arms.setdefault(k, []).extend(p for p in v.split(",") if p)
    res, L = {"arms": {}}, ["# MoE expert load per arm (moe_load.py; SGLang expert distribution recorder, mode stat)", "",
                            "| arm | run | dump | passes | routed tokens | imbalance max/mean (mean over layers) | worst layer | "
                            f"EP{a.ep} max-rank / mean (mean over layers) | worst layer |", "|---|---|---|---|---|---|---|---|---|"]
    norm = {}
    for name, runs in arms.items():
        res["arms"][name] = []
        acc = None
        for ri, rd in enumerate(runs, 1):
            ds = sorted((Path(rd) / "calib" / "expert").glob("*.pt"))
            if not ds:
                L.append(f"| {name} | {ri} | none | | | | | | |")
                continue
            for p in ds:
                lc, n = load_counts(p, torch)
                s = stats(lc, a.ep)
                res["arms"][name].append({"run": rd, "dump": p.name, "passes": n, **s})
                L.append(f"| {name} | {ri} | {p.name} | {n} | {s['tokens']:.0f} | " + (
                    f"{s['imbalance_mean']:.3f} | {s['imbalance_max']:.3f} | {s['ep_max_over_mean_mean']:.4f} | {s['ep_max_over_mean_max']:.4f} |"
                    if s["tokens"] > 0 else "ZERO counts | | | |"))
                if s["tokens"] > 0:
                    acc = lc if acc is None else acc + lc
        if acc is not None:
            norm[name] = acc / acc.sum(1, keepdim=True).clamp_min(1)
            s = stats(acc, a.ep)
            res["arms"][name + ":all"] = s
            L.append(f"| **{name}** | all | sum | | {s['tokens']:.0f} | {s['imbalance_mean']:.3f} | {s['imbalance_max']:.3f} | "
                     f"{s['ep_max_over_mean_mean']:.4f} | {s['ep_max_over_mean_max']:.4f} |")
    names = list(norm)
    if len(names) >= 2:
        ref = names[0]
        L += ["", f"## Routing distribution distance to arm {ref} (per-layer L1 of normalized expert counts; 0 = identical, 2 = disjoint)", "",
              "| arm | mean L1 over layers | max L1 (layer) |", "|---|---|---|"]
        res["l1_to_" + ref] = {}
        for n in names[1:]:
            if norm[n].shape != norm[ref].shape:
                L.append(f"| {n} | shape {tuple(norm[n].shape)} != {tuple(norm[ref].shape)} | |")
                continue
            l1 = (norm[n] - norm[ref]).abs().sum(1)
            res["l1_to_" + ref][n] = {"mean": float(l1.mean()), "max": float(l1.max()), "argmax_layer": int(l1.argmax())}
            L.append(f"| {n} | {float(l1.mean()):.4f} | {float(l1.max()):.4f} ({int(l1.argmax())}) |")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".json").write_text(json.dumps(res, indent=1))
    Path(a.out + ".md").write_text("\n".join(L) + "\n")
    print(a.out + ".md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
