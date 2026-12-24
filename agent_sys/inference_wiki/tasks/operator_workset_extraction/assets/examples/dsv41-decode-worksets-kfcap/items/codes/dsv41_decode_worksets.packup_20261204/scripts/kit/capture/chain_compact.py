#!/usr/bin/env python3
"""Compact captured indexer chains: truncate the paged index-K pools to the pages the chain's page tables reference.

usage: chain_compact.py IN_DIR OUT_DIR      (idx.*.pt; existing outputs are skipped; never modifies IN_DIR)
A pool is every tensor whose first dimension equals the largest first dimension among the chain's >= 1 MiB tensors
(k_payload [pages, ...] and k_scale [pages, ...] share it). Its rows are cut to max(page id) + 1, where the page ids are
the values of every integer tensor whose path names a page table ("page_table", "table", "page8"). Page ids are not
remapped, so every index stays valid. Correctness is re-checked where the chain is replayed: the indexer workset's
correctness run compares each replay with the engine's recorded outputs (reads past the cut would fail it).
"""
import pathlib
import sys

import torch


def walk(v, path, out):
    if isinstance(v, torch.Tensor):
        out.append((path, v))
    elif isinstance(v, dict):
        for k, x in v.items():
            walk(x, f"{path}.{k}", out)
    elif isinstance(v, (list, tuple)):
        for i, x in enumerate(v):
            walk(x, f"{path}[{i}]", out)
    return out


def cut(v, dim0, keep):
    if isinstance(v, torch.Tensor):
        return v[:keep].clone() if v.dim() >= 1 and v.shape[0] == dim0 and v.numel() * v.element_size() >= 2**20 else v
    if isinstance(v, dict):
        return {k: cut(x, dim0, keep) for k, x in v.items()}
    if isinstance(v, list):
        return [cut(x, dim0, keep) for x in v]
    if isinstance(v, tuple):
        return tuple(cut(x, dim0, keep) for x in v)
    return v


def compact(d):
    ts = walk(d, "", [])
    big = [t for _, t in ts if t.dim() >= 1 and t.numel() * t.element_size() >= 2**20]
    if not big:
        return d, None
    dim0 = max(t.shape[0] for t in big)
    ids = [t for p, t in ts if not t.is_floating_point() and t.dtype not in (torch.uint8, torch.int8)
           and t.numel() and any(k in p.lower() for k in ("page_table", "table", "page8"))]
    if not ids:
        return d, None
    keep = int(max(int(t.max()) for t in ids)) + 1
    if keep >= dim0:
        return d, (dim0, dim0)
    return cut(d, dim0, keep), (dim0, keep)


def main():
    src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    tot_in = tot_out = 0
    for f in sorted(src.glob("idx.*.pt")):
        o = dst / f.name
        if o.exists():
            continue
        d = torch.load(f, map_location="cpu", weights_only=True)
        c, info = compact(d)
        torch.save(c, o)
        a, b = f.stat().st_size, o.stat().st_size
        tot_in += a
        tot_out += b
        print(f"{f.name}: {a / 1e9:.2f} GB -> {b / 1e9:.3f} GB (pool rows {info})", flush=True)
    print(f"total {tot_in / 1e9:.1f} GB -> {tot_out / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
