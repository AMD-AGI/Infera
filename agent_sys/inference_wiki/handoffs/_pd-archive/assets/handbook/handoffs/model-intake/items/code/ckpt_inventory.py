#!/usr/bin/env python3
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""Header-only checkpoint inventory: bytes AND dtypes per weight category.

Reads only the JSON header of every *.safetensors shard (8-byte little-endian
length + JSON with dtype / shape / data_offsets). No tensor is materialized,
no GPU is needed, so it runs on a login or CPU host in seconds.

Generalized from the GLM-5.2 memory-accounting script used in the campaign
(that one reported bytes only, for GLM-5.2's layer naming and a synthetic
8-expert variant). The dtype column is an addition for the intake checklist.

Usage:
  python3 ckpt_inventory.py ${MODEL_DIR} [--num-hidden-layers N] [--ep 4] [--json OUT]

Categories follow DeepSeek/GLM-style names (model.layers.<i>.mlp.experts.<e>.,
.mlp.shared_experts., .mlp.gate., .self_attn., .mlp.); adjust CATEGORIES for a
new model. Layers with index >= num_hidden_layers are counted as draft (MTP/NextN).
"""

import argparse
import collections
import json
import re
import struct
from pathlib import Path

LAYER = re.compile(r"^model\.layers\.(\d+)\.")
EXPERT = re.compile(r"\.mlp\.experts\.(\d+)\.")
# (category, predicate on tensor name) in priority order; first match wins.
CATEGORIES = [
    ("routed_experts", lambda n: EXPERT.search(n) is not None),
    ("router_gate", lambda n: ".mlp.gate." in n),
    ("shared_experts", lambda n: ".mlp.shared_experts." in n),
    (
        "attention",
        lambda n: ".self_attn." in n,
    ),  # includes a sparse-attention indexer if nested here
    ("dense_mlp", lambda n: ".mlp." in n),
    ("embedding_norm_head_other", lambda n: True),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument(
        "--num-hidden-layers",
        type=int,
        default=None,
        help="target layers; default: read num_hidden_layers from config.json",
    )
    ap.add_argument(
        "--ep", type=int, default=4, help="expert-parallel size for the per-rank column"
    )
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    root = Path(a.model_dir)
    nl = a.num_hidden_layers or json.loads((root / "config.json").read_text())["num_hidden_layers"]
    stats = collections.defaultdict(
        lambda: {"bytes": 0, "tensors": 0, "dtypes": collections.Counter()}
    )
    shards = 0
    for path in sorted(root.glob("*.safetensors")):
        with path.open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
        shards += 1
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            size = meta["data_offsets"][1] - meta["data_offsets"][0]
            m = LAYER.match(name)
            draft = m is not None and int(m.group(1)) >= nl
            cat = next(c for c, pred in CATEGORIES if pred(name))
            key = ("draft/" if draft else "target/") + cat
            s = stats[key]
            s["bytes"] += size
            s["tensors"] += 1
            s["dtypes"][meta["dtype"]] += size
    gib = float(1 << 30)
    print(f"shards={shards} target_layers={nl}")
    print(f"{'category':40s} {'GiB':>10s} {'tensors':>8s}  dtypes (share of bytes)")
    for key in sorted(stats):
        s = stats[key]
        dt = ", ".join(f"{d} {b / s['bytes']:.0%}" for d, b in s["dtypes"].most_common())
        print(f"{key:40s} {s['bytes'] / gib:10.4f} {s['tensors']:8d}  {dt}")
    routed = stats.get("target/routed_experts", {"bytes": 0})["bytes"]
    rest = sum(s["bytes"] for k, s in stats.items() if k.startswith("target/")) - routed
    print(
        f"per rank at EP{a.ep} (routed / ep + rest replicated): "
        f"{(routed / a.ep + rest) / gib:.2f} GiB  [checkpoint bytes, NOT VRAM]"
    )
    if a.json:
        out = {
            k: {"bytes": v["bytes"], "tensors": v["tensors"], "dtypes": dict(v["dtypes"])}
            for k, v in stats.items()
        }
        Path(a.json).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
