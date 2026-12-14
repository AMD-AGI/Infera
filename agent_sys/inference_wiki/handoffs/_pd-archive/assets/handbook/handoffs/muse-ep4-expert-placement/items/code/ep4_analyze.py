# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""KF2 phase3: EP4 expert-placement balance from kf2-a4hist-1106 dumps (TP4/EP4, 64 local experts per rank, 1106).
Merges all dumps of a run by absolute call index per layer (rings overlap), drops the first --skip calls per layer
(CUDA-graph capture / warm-up), splits the remaining calls in time: fit = first --fit fraction, eval = the rest.
Per layer, fit a static placement (LPT on mean compact-A4 blocks per expert: experts in decreasing load, each to the
least-loaded rank with a free slot, 64 slots per rank), then on eval compare per call:
  identity placement (rank = id // 64) vs fitted: max over ranks of blocks, and (max - mean) over ranks.
Blocks per expert = ceil(routes / BM), BM = 16 below 384 rows else 32 (1106 compact A4). Time model: US_PER_BLOCK
(default 4.3 us = in-server 206 us per layer / ~48 touched experts, v3-006 p1 trace + M4) - an approximation.
The serving step waits for the slowest rank, so (max - mean) x US_PER_BLOCK summed over layers is the imbalance cost.
Writes <out>/ep4_balance.json and <out>/perm_ep4.json ({"<model layer>": [physical id of logical expert e]},
physical = rank * 64 + slot; model layer = call-order layer + 1, MXFP4 layers 1..60).
Usage: python3 ep4_analyze.py <dump_dir> <out_dir> [--skip 300] [--fit 0.5]
"""

import argparse
import glob
import json
import os

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("dump_dir")
p.add_argument("out_dir")
p.add_argument("--skip", type=int, default=300)
p.add_argument("--fit", type=float, default=0.5)
p.add_argument("--us-per-block", type=float, default=4.3)
p.add_argument("--ranks", type=int, default=4)
p.add_argument(
    "--perm", default="", help="evaluate this perm json (no fit) on all calls after --skip"
)
a = p.parse_args()
os.makedirs(a.out_dir, exist_ok=True)
R_ = a.ranks
SLOTS = 256 // R_

files = sorted(glob.glob(os.path.join(a.dump_dir, "a4hist_rank0_*.npz")))
# merge by absolute call index per layer, keeping only calls newer than those already taken (memory-light)
parts, last = {}, {}
nl = 0
for f in files:
    d = np.load(f)
    ring, count = d["ring"], d["count"]
    nl = max(nl, len(d["layer_keys"]))
    R = ring.shape[1]
    for layer in range(len(d["layer_keys"])):
        c = int(count[layer])
        n = min(c, R)
        idx = np.arange(c - n, c)
        keep = idx[(idx > last.get(layer, -1)) & (idx >= a.skip)]
        if len(keep):
            parts.setdefault(layer, []).append(ring[layer, keep % R].copy())
            last[layer] = int(keep[-1])
    del ring, d
calls = {layer: np.concatenate(v) for layer, v in parts.items()}  # int16
del parts


def blocks(h):
    rows = h.sum(-1, keepdims=True) // 8
    bm = np.where(rows >= 384, 32, 16)
    return -(-h // bm)


GIVEN = json.load(open(a.perm)) if a.perm else {}
res, perms = [], {}
tot = {"cur_gap_us": 0.0, "new_gap_us": 0.0, "cur_max_us": 0.0, "new_max_us": 0.0}
for layer in range(nl):
    if layer not in calls or len(calls[layer]) < 40:
        continue
    H = calls[layer].astype(np.int64)
    H = H[H.sum(1) > 0]
    if a.perm:
        given = GIVEN.get(str(layer + 1))
        if given is None:
            continue
        nf, ev = 0, H
        phys = np.array(given, dtype=np.int64)
    else:
        nf = int(len(H) * a.fit)
        fit, ev = H[:nf], H[nf:]
        load = blocks(fit).mean(0)
        order = np.argsort(-load)
        rank_load = np.zeros(R_)
        free = np.full(R_, SLOTS)
        phys = np.zeros(256, dtype=np.int64)
        for e in order:
            r = min((r for r in range(R_) if free[r] > 0), key=lambda r: rank_load[r])
            phys[e] = r * SLOTS + (SLOTS - free[r])
            free[r] -= 1
            rank_load[r] += load[e]
    B = blocks(ev)
    cur = B.reshape(len(ev), R_, SLOTS).sum(2)
    new = np.zeros_like(cur)
    for e in range(256):
        new[:, phys[e] // SLOTS] += B[:, e]
    u = a.us_per_block
    rec = {
        "model_layer": layer + 1,
        "fit_calls": int(nf),
        "eval_calls": int(len(ev)),
        "rows_median": float(np.median(ev.sum(1) / 8)),
        "cur_max_us": float(cur.max(1).mean() * u),
        "new_max_us": float(new.max(1).mean() * u),
        "cur_gap_us": float((cur.max(1) - cur.mean(1)).mean() * u),
        "new_gap_us": float((new.max(1) - new.mean(1)).mean() * u),
        "mean_us": float(cur.mean(1).mean() * u),
    }
    for k in tot:
        tot[k] += rec[k]
    res.append(rec)
    perms[str(layer + 1)] = phys.tolist()
# uniform-noise floor: same per-call row counts, ids drawn uniformly (8 distinct per row)
rng = np.random.default_rng(0)
noise = 0.0
for rec in res:
    rows = int(rec["rows_median"])
    g = []
    for _ in range(50):
        h = np.zeros(256, dtype=np.int64)
        for _r in range(rows):
            h[rng.choice(256, 8, replace=False)] += 1
        b = blocks(h[None])[0].reshape(R_, SLOTS).sum(1)
        g.append(b.max() - b.mean())
    noise += float(np.mean(g)) * a.us_per_block
summary = {
    "files": len(files),
    "layers": len(res),
    "us_per_block": a.us_per_block,
    "per_call_sum_over_layers_ms": {k.replace("_us", ""): v / 1e3 for k, v in tot.items()},
    "uniform_noise_gap_ms": noise / 1e3,
    "saving_ms_per_step_model": (tot["cur_max_us"] - tot["new_max_us"]) / 1e3,
}
print(json.dumps(summary, indent=1))
json.dump(
    {"summary": summary, "layers": res},
    open(os.path.join(a.out_dir, "ep4_balance.json"), "w"),
    indent=1,
)
json.dump(perms, open(os.path.join(a.out_dir, "perm_ep4.json"), "w"))
