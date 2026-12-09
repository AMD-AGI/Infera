"""cell_config.py: the room tool's cell config (Arbor packs/agentx/tools/inferasim_room.py --config), from InferaSim's
kernel report of the cell rather than by hand.

Each area's estimate and floor are the sum over its ops of one call at the operating point (the report row nearest
to it) times the op's calls per step (its calls over the replay's engine steps). An op's area comes from its name
(``AREAS``), else its kind (``BY_KIND``); the kernel-name patterns come from the engine's library (``PATTERNS``),
which a model's registry entry may override per area.

    python3 cell_config.py --kernels kernels.json --seqs 16 --q 8 --ctx 110000 --cell "..." --out config.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

# area: (label, ops). attn_decode is split by window: window 0 is full attention, any other is sliding-window.
AREAS = {
    "attn_full": ("Full-attention decode/verify", {"attn_decode_reduce"}),
    "attn_swa": ("Sliding-window attention", set()),
    "indexer": (
        "Sparse-attention indexer (logits, top-k)",
        {"indexer_decode", "indexer_prefill", "index_cache_write"},
    ),
    "moe_experts": ("MoE expert GEMMs", {"moe_gate_up", "moe_down"}),
    "moe_other": (
        "MoE small ops",
        {"moe_sum", "moe_topk", "moe_align", "moe_silu_and_mul", "moe_pad"},
    ),
    "allreduce": (
        "Collectives",
        {"tp_allreduce", "embed_allreduce", "logits_allgather", "ep_dispatch", "ep_combine"},
    ),
    "dense_gemm": (
        "Dense GEMMs",
        {
            "attn_qkv",
            "attn_o",
            "attn_gate",
            "moe_latent_down",
            "moe_latent_up",
            "moe_router",
            "lm_head",
            "mlp_gate_up",
            "mlp_down",
            "shared_gate_up",
            "shared_down",
        },
    ),
    "norm": ("Norms", {"rmsnorm", "moe_latent_rmsnorm", "qk_norm", "layernorm"}),
    "elementwise": ("Elementwise and sampling", set()),
}
BY_KIND = {
    "gemm": "dense_gemm",
    "collective": "allreduce",
    "norm": "norm",
    "moe": "moe_other",
    "attention": "attn_full",
    "indexer": "indexer",
    "elementwise": "elementwise",
    "sampling": "elementwise",
}
# Kernel-name patterns per engine, first match wins in this order (the room tool matches classes in config order).
PATTERNS = {
    "sglang-rocm": {
        "attn_full": r"unified_attention_3d|reduce_segments|paged_attention|pa_fwd|mla_(decode|a8w8)|decode_attention",
        "attn_swa": r"unified_attention_2d|_swa_",
        "indexer": r"paged_mqa_logits|topk_transform|indexer_k_quant|index_cache",
        "moe_experts": r"moe_(gate_up|down)|fused_moe|moe_gemm|ck_moe|fmoe|moe_stage|_moe_(a4w4|a8w8|mxfp4)",
        "moe_other": r"moe_finalize|routing_kernel|moe_align|topk|moe_sum|moe_sorting|silu_and_mul.*moe",
        "allreduce": r"cross_device_reduce|all_reduce|allreduce|allgather|all_gather|quick_reduce|nccl|rccl",
        "dense_gemm": r"^Cijk_|gemm|Gemm|wvSplitK|_gemv",
        "norm": r"norm",
        "elementwise": r"rotary|rope|elementwise|copy|fill|cat|softmax|sampl|argmax|embedding|kv_cache|store",
    },
    # vLLM on ROCm (aiter MLA and FP4 MoE, triton elementwise). A whole-layer "mono" kernel matches no area: it
    # stays unclassified, and the pre-flight's classified-time check says so.
    "vllm-rocm": {
        "attn_full": r"mla_a8w8|kn_mla_reduce|mla_metadata|unified_attention|paged_attention|pa_decode|pa_fwd",
        "attn_swa": r"sliding_window",
        "indexer": r"pa_sparse_block|idxr|indexer|paged_mqa_logits|topk_transform",
        "moe_experts": r"mfma_moe|fused_moe|moe_gemm|ck_moe|fmoe",
        "moe_other": r"moe_align|moe_sorting|topk_softmax|grouped_topk|moe_sum|routing",
        "allreduce": r"cross_device_reduce|all_reduce|allreduce|allgather|all_gather|quick_reduce|nccl|rccl|AllToAll|_a2a_",
        "dense_gemm": r"^Cijk_|gemm|Gemm|wvSplitK|_gemv|_linear_kernel",
        "norm": r"norm",
        "elementwise": r"rotary|rope|elementwise|copy|fill|cat|softmax|sampl|argmax|embedding|cache|store|gather|index|"
        r"triton_poi|topp|gumbel|rejection|resample|sigmoid|swiglu",
    },
}
ORDER = [
    "attn_full",
    "attn_swa",
    "indexer",
    "moe_experts",
    "moe_other",
    "allreduce",
    "dense_gemm",
    "norm",
    "elementwise",
]


def area_of(row: dict) -> str:
    op = row["op"]
    if op == "attn_decode":
        return "attn_swa" if row.get("window") else "attn_full"
    for name, (_, ops) in AREAS.items():
        if op in ops:
            return name
    return BY_KIND.get(row.get("kind"), "elementwise")


def target(row: dict, seqs: int, q: int, ctx: int, hidden: int, topk_rows: float) -> dict:
    """The fields a row at the operating point has, for the nearest-row match."""
    t = seqs * q
    op, kind = row["op"], row.get("kind")
    if op == "attn_decode":
        w = int(row.get("window") or 0)
        return {"batch": seqs, "q": q, "mean_kv": min(ctx, w) if w else ctx}
    if op == "attn_decode_reduce":
        return {"batch": t}
    if kind == "collective":
        return {"bytes": t * hidden * 2}
    if "rows" in row:
        return {"rows": t * topk_rows}
    if "m" in row:
        return {"m": t}
    if "tokens" in row:
        return {"tokens": t}
    return {}


def nearest(rows: list[dict], want: dict) -> dict | None:
    if not rows:
        return None
    return min(
        rows, key=lambda r: sum(abs((r.get(a) or 0) - v) / max(v, 1) for a, v in want.items())
    )


def build(report: dict, seqs: int, q: int, ctx: int, pool: str = "engine") -> dict:
    """Per area: estimate and floor ms per step at the operating point, and the ops it holds."""
    steps = float(report["steps"])
    rows = [k for k in report["kernels"] if k["pool"] == pool and k.get("est_us") is not None]
    norms = [r for r in rows if r["op"] == "rmsnorm"]
    hidden = max((r.get("width") or 0) for r in norms) if norms else 4096
    tk = next((r for r in rows if r["op"] == "moe_topk"), None)
    al = next((r for r in rows if r["op"] == "moe_align"), None)
    topk_rows = (
        (tk["topk"] * al["local_experts"] / tk["experts"])
        if tk and al and tk.get("experts")
        else 1.0
    )
    calls = defaultdict(float)
    for r in rows:
        calls[(r["op"], int(r.get("window") or 0) if r["op"] == "attn_decode" else 0)] += r["calls"]
    groups = defaultdict(list)
    for r in rows:
        if (
            r["op"].endswith("_prefill")
            or r.get("kind") == "attention"
            and r["op"].startswith("attn_prefill")
        ):
            continue  # a prefill op runs no kernel in a decode or verify step
        groups[(r["op"], int(r.get("window") or 0) if r["op"] == "attn_decode" else 0)].append(r)
    areas = {a: {"estimate_ms": 0.0, "floor_ms": 0.0, "ops": []} for a in ORDER}

    def add(area, op, per_step, r, **extra):
        a = areas[area]
        a["estimate_ms"] += per_step * r["est_us"] / 1000
        a["floor_ms"] += per_step * (r.get("floor_us") or 0.0) / 1000
        a["ops"].append(
            {
                "op": op,
                **extra,
                "calls_per_step": round(per_step, 2),
                "est_us": r["est_us"],
                "floor_us": r.get("floor_us"),
            }
        )

    for (op, w), rs in sorted(groups.items()):
        if op == "attn_decode_reduce" or all(not r["est_us"] for r in rs):
            continue  # the reduce is split below; an op the engine prices at 0 runs no kernel of its own
        r = nearest(rs, target(rs[0], seqs, q, ctx, hidden, topk_rows))
        add(
            area_of(r),
            op,
            calls[(op, w)] / steps,
            r,
            **({"window": w} if op == "attn_decode" else {}),
        )
    # The split-KV reduce follows every decode attention call, full and windowed: its calls go to each in proportion
    # to their decode calls, at the partition count of each one's span (partition size from the widest decode row).
    red = groups.get(("attn_decode_reduce", 0), [])
    dec = {w: c for (op, w), c in calls.items() if op == "attn_decode"}
    if red and dec:
        spans = [r for r in rows if r["op"] == "attn_decode" and r.get("max_kv")]
        part = max(r["max_kv"] for r in spans) / max(r["partitions"] for r in red) if spans else 1.0
        total = sum(dec.values())
        for w, c in dec.items():
            span = min(ctx, w) if w else ctx
            r = nearest(red, {"batch": seqs * q, "partitions": max(1.0, span / part)})
            add(
                "attn_swa" if w else "attn_full",
                "attn_decode_reduce",
                calls[("attn_decode_reduce", 0)] * c / total / steps,
                r,
            )
    return areas


def fuse(areas: dict, pats: dict, fused: dict) -> tuple[dict, dict, list]:
    """The areas a whole-layer kernel runs merged into one ``layer`` area, priced by one factor (its measured time
    over their summed estimate): no kernel boundary separates them to calibrate each. ``fused`` is the registry's
    ``{pattern, areas}``; the kernels those areas still launch on their own match the layer too."""
    names = [n for n in ORDER if n in fused["areas"]]
    layer = {
        "estimate_ms": sum(areas[n]["estimate_ms"] for n in names),
        "floor_ms": sum(areas[n]["floor_ms"] for n in names),
        "ops": [o for n in names for o in areas[n]["ops"]],
    }
    pattern = "|".join([fused["pattern"]] + [pats[n] for n in names])
    return (
        {"layer": layer} | {n: a for n, a in areas.items() if n not in names},
        {**pats, "layer": pattern},
        ["layer"] + [n for n in ORDER if n not in names],
    )


def config(
    areas: dict,
    engine: str,
    cell: str,
    step: str,
    op_point: str,
    overrides: dict | None = None,
    fused: dict | None = None,
) -> dict:
    pats = dict(PATTERNS[engine]) | dict(overrides or {})
    order, labels = ORDER, {n: label for n, (label, _) in AREAS.items()}
    if fused:
        areas, pats, order = fuse(areas, pats, fused)
        labels["layer"] = fused.get("label", "Whole-layer kernel and the areas it fuses")
    classes = []
    for name in order:
        a = areas[name]
        if a["estimate_ms"] <= 0:
            continue
        factors = []
        for o in a["ops"]:
            t = {"op": o["op"], "pool": "engine"}
            if o["op"] == "attn_decode":
                t["dims"] = {"window": o["window"]}
            if t not in factors:
                factors.append(t)
        classes.append(
            {
                "name": name,
                "label": labels[name],
                "pattern": pats[name],
                "estimate_ms": round(a["estimate_ms"], 3),
                "floor_ms": round(a["floor_ms"], 3),
                "factors": factors,
                "ops": a["ops"],
            }
        )
    return {"cell": cell, "step": step, "operating_point": op_point, "classes": classes}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--kernels",
        required=True,
        help="InferaSim's kernel report (--des-kernel-shapes) of the cell",
    )
    ap.add_argument("--seqs", type=int, required=True)
    ap.add_argument(
        "--q",
        type=int,
        required=True,
        help="query tokens per sequence in the step (1 + draft tokens)",
    )
    ap.add_argument("--ctx", type=int, required=True, help="mean KV span per sequence")
    ap.add_argument("--engine", default="sglang-rocm", choices=sorted(PATTERNS))
    ap.add_argument(
        "--step", default="VERIFY", help="the profiler's step annotation the room tool times"
    )
    ap.add_argument("--cell", default="")
    ap.add_argument("--patterns", help="JSON of per-area pattern overrides")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    areas = build(json.loads(Path(a.kernels).read_text()), a.seqs, a.q, a.ctx)
    cfg = config(
        areas,
        a.engine,
        a.cell,
        a.step,
        f"{a.seqs} sequences x {a.q} tokens, mean KV span {a.ctx}",
        json.loads(a.patterns) if a.patterns else None,
    )
    Path(a.out).write_text(json.dumps(cfg, indent=1) + "\n")
    for c in cfg["classes"]:
        print(
            f"{c['name']:12s} estimate {c['estimate_ms']:7.2f} ms  floor {c['floor_ms']:6.2f} ms  ({len(c['ops'])} ops)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
