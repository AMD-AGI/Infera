###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Where a deployment's next gain is: one projection per change, ranked.

A projection says what a deployment does. This asks the next question -- what
to change -- of the same model, for one point of a sweep (:mod:`pareto`): it
replays the point once as it is, then once per change, and ranks the changes by
what they move. Two kinds of change are priced.

**Settings** (the deployment's own knobs), each simulated as it would be
served: the running-request cap, the step token budget, chunked prefill, the
scheduler's policy, the stream interval, the draft depth, the layouts the same
GPUs allow, what the prefix cache would give if it kept everything, and what
the host's time before a prompt's first step costs (``--tokenize-overhead-us``,
where the point states one).

**Kernels**, by area of the step (expert GEMMs, dense GEMMs, attention, the
sparse-attention indexer, collectives, norms, ..., the drafter, the engine's
own kernels) and by lever (:mod:`ceiling`, held to the area's kernels). The
levers are the ceiling's own: the simulated step with its element-wise passes
fused and its collectives hidden, every kernel priced by the model of it
(Origami for a GEMM, the SDPA simulator for attention, the collectives model).

  * ``fuse``  -- the area's small passes folded into their neighbours.
  * ``overlap`` -- its collectives hidden behind the step's compute.
  * ``tune``  -- its kernel bodies at their estimate, where a
    ``--kernel-calibration`` says the stack runs them above it. A call still
    costs what launching one costs: its own measured launch, or the cheapest
    launch the profile saw on the stack.
  * ``lean``  -- its kernels at that estimate outright: the bodies, and calls
    as light to launch as the simulators assume.
  * ``launch`` -- the gap between a step's kernels; ``remove`` -- the kernels
    the engine adds.

**Techniques** (``--techniques FILE``): the techniques you want priced, written
in a YAML file of your own (:mod:`techniques` says how; InferaSim ships no list,
``examples/techniques.example.yaml`` is one to start from). Each is given an
estimate on the point by the model its entry gives it: the kernels it acts on at
an effect measured elsewhere, at the simulators' estimate of them, folded into
their neighbours, hidden behind compute or moving fewer bytes, or its setting
changed. They are to be tried one by one, in the order of the estimates.

The estimate of a kernel is its model's. A kernel the simulators have no model
of is not left out: its estimate is the roofline (bytes over the HBM bandwidth
and FLOPs over the peak a kernel reaches in practice). Each lever says how much
of its room is that roofline's, and one that rests mostly on it is labelled so.
A roofline says what the hardware allows, a model what an implementation takes:
such a lever ranks its area only where it is ahead of the area's fold and of a
kernel model's estimate by a gain worth ranking. For a kernel at launch
cost the roofline is no target at all (its bytes take a hundredth of a launch),
which is why ``tune`` never prices a call under a launch; ``lean`` does, and
on such kernels it is a bound.

``--peak-bounds`` adds each area at datasheet peak beside these, as bounds:
``reach`` (``--reach-efficiency`` of peak, plus a launch) and ``floor`` (peak).

Beside the gains, each area carries what the kernel report says of it: its
share of the step, which model prices it and how far over that estimate it
runs, and how much of it is the cost of launching a kernel. That is the
direction: which area, which lever, how much. It does not say how.

Usage, the point's own sweep arguments and projection flags::

    python -m infera.projection.core.projection.inference_projection.directions \\
        --model glm5@GLM-5.2-MXFP4 --engine sglang --parallelism tp4ep4 --concurrency 1 \\
        --scenario 'trace:lanes_c{c}.jsonl' --trace-duration-s 3600 --spec eagle:3 \\
        --metric e2e_per_token_p90_band_ms total_tput_per_gpu --out-dir out \\
        -- --max-num-seqs 1 --kernel-calibration stack.json

It writes ``directions.json``, ``directions.md``, the kernel report it read
(``kernels.json``) and every projected point (``points.json``) to ``--out-dir``.
Every number is a simulation of the point, not a measurement of it.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from . import pareto as P
from . import step_mix

SCHEMA = "inferasim.directions"
VERSION = 1

DEFAULT_METRICS = ("e2e_per_token_p90_band_ms", "total_tput_per_gpu")
#: The fraction of peak the ``reach`` lever prices a kernel at (``--peak-bounds``).
REACH_EFFICIENCY = 0.85
#: The kernel models an estimate comes from (a kernel report's ``est_source``).
MODELS = {
    "origami": "Origami",
    "sdpa": "the SDPA simulator",
    "collectives": "the collectives model",
    "roofline": "roofline only",
}
#: A change under this gain is reported as tried, not as a direction.
MIN_GAIN_PCT = 1.0
#: A lever whose kernels hold less than this share of the step is not simulated.
MIN_ROOM_PCT = 0.5

#: The areas of a step, first match first. A matcher names kernel-report
#: ``pools``, ``kinds`` and ``ops`` (``fnmatch`` patterns); all it names must match.
AREAS: tuple[dict, ...] = (
    {"name": "drafter", "title": "the draft model's kernels", "match": [{"pools": ["*/draft"]}]},
    {
        "name": "engine",
        "title": "kernels the engine adds beside the model's",
        "match": [{"kinds": ["engine"]}],
    },
    {
        "name": "moe_experts",
        "title": "MoE expert GEMMs",
        "match": [{"kinds": ["gemm"], "ops": ["moe_gate_up", "moe_down", "moe_latent_*"]}],
    },
    {
        "name": "indexer",
        "title": "sparse-attention indexer",
        "match": [{"kinds": ["indexer"]}, {"kinds": ["gemm"], "ops": ["idx_*"]}],
    },
    {
        "name": "dense_gemm",
        "title": "dense GEMMs (attention projections, MLP, shared expert, LM head)",
        "match": [{"kinds": ["gemm"]}],
    },
    {"name": "attention", "title": "attention kernels", "match": [{"kinds": ["attention"]}]},
    {
        "name": "linear_attention",
        "title": "linear-attention kernels",
        "match": [{"kinds": ["linear_attention"]}],
    },
    {"name": "collectives", "title": "collectives", "match": [{"kinds": ["collective"]}]},
    {"name": "norms", "title": "norms", "match": [{"kinds": ["norm"]}]},
    {"name": "act_quant", "title": "activation quantisation", "match": [{"kinds": ["quant"]}]},
    {
        "name": "moe_small",
        "title": "MoE small ops (top-k, align, sum, activation)",
        "match": [{"kinds": ["moe"]}],
    },
    {
        "name": "elementwise",
        "title": "element-wise ops and sampling",
        "match": [{"kinds": ["elementwise", "sampling"]}],
    },
)

#: What a gain rests on, most plannable first.
BASIS = {
    "setting": "simulated setting",
    "restructure": "restructuring at its best",
    "estimate": "kernels at their model's estimate",
    "roofline": "kernels at their roofline estimate (no kernel model)",
    "reachable": "kernels at a fraction of datasheet peak",
    "sensitivity": "sensitivity",
    "bound": "upper bound",
}
_LEVER_BASIS = {
    "fuse": "restructure",
    "overlap": "restructure",
    "tune": "estimate",
    "lean": "estimate",
    "reach": "reachable",
    "floor": "bound",
    "remove": "bound",
    "launch": "bound",
}
_LEVER_ORDER = ("fuse", "overlap", "tune", "lean", "reach", "floor", "remove", "launch")
_LEVER_HELP = {
    "fuse": "the area's small passes folded into their neighbours",
    "overlap": "collectives hidden behind compute",
    "tune": "its kernel bodies at their estimate (a kernel model's: Origami, SDPA, the "
    "collectives model; the roofline where there is no model), a call still paying a launch",
    "lean": "its kernels at that estimate outright, launches as light as the simulators assume",
    "reach": "its kernels at a fraction of datasheet peak, plus a launch",
    "floor": "its kernels at datasheet peak",
    "remove": "the engine's extra kernels gone",
    "launch": "nothing between a step's kernels",
}


@dataclass(frozen=True)
class Variant:
    """One change to the point, and the projection that prices it."""

    id: str
    group: str  # kernel | config | reference
    family: str  # the area, or the setting
    lever: str  # fuse | tune | reach | floor | ... , or the setting's value
    basis: str  # a BASIS key
    what: str  # the change, in a sentence
    tier: str = "kernel"  # kernel | config | framework | feature
    extra: tuple = ()  # projection flags, after the point's own
    knobs: tuple = ()  # ((pareto knob, value), ...), replacing the point's
    par: str | None = None
    spec: Any = None
    concurrency: int | None = None
    caveat: str = ""
    roofline_pct: float | None = None  # the share of the lever's room no kernel model prices
    # A setting change's name whatever the point's values (running_cap.x2): what a
    # technique's ``setting`` effect names.
    key: str = ""


@dataclass
class Base:
    """The point the directions are for, as the sweep was asked for it."""

    model: Any
    engine: str
    precision: str
    par: Any
    concurrency: int
    scenario: Any
    mode: str
    kv: Any
    spec: Any
    knobs: dict
    hbm_gb: float
    extra: list
    anchors: list = field(default_factory=list)
    weights: dict = field(default_factory=dict)


# -- the step, by area -----------------------------------------------------


def load_areas(path: str | None) -> tuple[dict, ...]:
    """The area rules: :data:`AREAS`, or a JSON/YAML file ``{"areas": [...]}`` of the same form."""
    if not path:
        return AREAS
    with open(path) as fh:
        if path.endswith((".yaml", ".yml")):
            import yaml

            doc = yaml.safe_load(fh)
        else:
            doc = json.load(fh)
    rules = doc.get("areas") if isinstance(doc, dict) else doc
    if not isinstance(rules, list) or not rules:
        raise ValueError(f"{path}: expected {{'areas': [{{'name': ..., 'match': [...]}}, ...]}}")
    for r in rules:
        if not r.get("name") or not isinstance(r.get("match"), list):
            raise ValueError(f"{path}: an area needs a name and a list of matchers: {r!r}")
    return tuple(rules)


def _any(value, patterns) -> bool:
    return any(fnmatch.fnmatchcase(str(value or ""), p) for p in patterns)


def area_of(row: dict, rules: Sequence[dict] = AREAS) -> str:
    """The area a kernel-report row belongs to ("other" when no rule names it)."""
    for rule in rules:
        for m in rule["match"]:
            if all(
                _any(row.get(key), m[plural])
                for key, plural in (("pool", "pools"), ("kind", "kinds"), ("op", "ops"))
                if m.get(plural)
            ):
                return rule["name"]
    return "other"


def _names(rows: Sequence[dict]) -> tuple[str, ...]:
    """The rows' kernels as ``POOL:OP``, the form a scoped lever takes."""
    return tuple(sorted({f"{r['pool']}:{r['op']}" for r in rows}))


def summarise(report: dict, rules: Sequence[dict] = AREAS, peak: bool = False) -> dict:
    """The kernel report by area, per step of the replay (ms unless said).

    ``today_ms`` is the area as the point runs it and ``model_ms`` as the simulators
    estimate the same kernels. ``modelled_ms`` is the part of today a kernel model
    prices (``priced_by``: today's time by model) and ``roofline_ms`` the part none
    does, whose estimate is the roofline; ``over_estimate`` and ``over_roofline``
    say how far over each the stack runs. ``launch_ms`` is the part of today's
    that is calls costing what a launch costs (a calibration's ``min_us``);
    ``fusable_ms`` the part a neighbour can absorb. ``tune_ms`` is what the
    estimate would take off with a launch still paid per call, ``lean_ms`` without
    one, and ``tune_roofline_ms`` / ``lean_roofline_ms`` the part of each that
    rests on the roofline. ``floor_ms`` is the area at datasheet peak, which
    ``peak`` has the reading speak of.
    """
    steps = max(1, int(report.get("steps") or 1))
    titles = {r["name"]: r.get("title") or r["name"] for r in rules}
    acc: dict[str, dict] = {}
    for row in report.get("kernels") or []:
        n = float(row.get("calls") or 0.0)
        us = row.get("est_us")
        if not n or us is None:
            continue
        name = area_of(row, rules)
        a = acc.setdefault(
            name,
            {
                "name": name,
                "title": titles.get(name, "kernels no area names"),
                "rows": [],
                "today_ms": 0.0,
                "model_ms": 0.0,
                "modelled_ms": 0.0,
                "estimate_ms": 0.0,
                "roofline_ms": 0.0,
                "roofline_at_ms": 0.0,
                "floor_ms": 0.0,
                "launch_ms": 0.0,
                "fusable_ms": 0.0,
                "tune_ms": 0.0,
                "lean_ms": 0.0,
                "tune_roofline_ms": 0.0,
                "lean_roofline_ms": 0.0,
                "calls": 0.0,
                "floor_by": {},
                "priced_by": {},
                "by_op": {},
            },
        )
        total = us * n / 1000.0
        source = str(row.get("est_source") or "").split("+", 1)[0]
        # The estimate of a kernel is its model's; the roofline's where no model prices it.
        engine = name == "engine" or row.get("kind") == "engine"
        modelled = not engine and step_mix.modelled(row)
        model = row.get("model_us")
        model = us if model is None else float(model)
        own = float(row.get("min_us") or 0.0)
        # A body costs no less than a launch: the kernel's own, or the cheapest the profile saw.
        least = max(own, float(row.get("launch_us") or 0.0))
        floor = row.get("floor_us")
        a["rows"].append(row)
        a["today_ms"] += total
        a["model_ms"] += min(us, model) * n / 1000.0
        if modelled:
            a["modelled_ms"] += total
            a["estimate_ms"] += min(us, model) * n / 1000.0
        if not engine:
            by = source or "model"
            a["priced_by"][by] = a["priced_by"].get(by, 0.0) + total
            if not modelled:
                a["roofline_ms"] += total
                a["roofline_at_ms"] += min(us, model) * n / 1000.0
        a["calls"] += n
        if floor is not None:
            fl = min(us, float(floor)) * n / 1000.0
            a["floor_ms"] += fl
            bound = row.get("floor_bound") or "bytes"
            a["floor_by"][bound] = a["floor_by"].get(bound, 0.0) + fl
        else:
            a["floor_ms"] += total  # no floor known: a lever leaves it as it is
        if own > 0.0 and us <= own * (1.0 + 1e-6):
            a["launch_ms"] += total
        if name == "engine" or step_mix.fusable(row):
            a["fusable_ms"] += total
        tune = max(0.0, us - max(model, least)) * n / 1000.0
        lean = max(0.0, us - model) * n / 1000.0
        a["tune_ms"] += tune
        a["lean_ms"] += lean
        if not modelled and not engine:
            a["tune_roofline_ms"] += tune
            a["lean_roofline_ms"] += lean
        key = f"{row['pool']}:{row['op']}"
        op = a["by_op"].setdefault(key, [0.0, 0.0])
        op[0] += total
        op[1] += n
    out = {}
    kernels_ms = sum(a["today_ms"] for a in acc.values()) / steps
    for name, a in sorted(acc.items(), key=lambda kv: -kv[1]["today_ms"]):
        rows = a.pop("rows")
        by_op = a.pop("by_op")
        floor_by = a.pop("floor_by")
        a["priced_by"] = {
            k: round(v / steps, 4) for k, v in sorted(a["priced_by"].items(), key=lambda kv: -kv[1])
        }
        for key in (
            "today_ms",
            "model_ms",
            "modelled_ms",
            "estimate_ms",
            "roofline_ms",
            "roofline_at_ms",
            "floor_ms",
            "launch_ms",
            "fusable_ms",
            "tune_ms",
            "lean_ms",
            "tune_roofline_ms",
            "lean_roofline_ms",
        ):
            a[key] = a[key] / steps
        a["calls"] = a["calls"] / steps
        a["us_per_call"] = 1000.0 * a["today_ms"] / a["calls"] if a["calls"] else 0.0
        a["share_pct"] = 100.0 * a["today_ms"] / kernels_ms if kernels_ms else 0.0
        # Over the estimate of the kernels a model prices; 1 where none does.
        a["over_estimate"] = a["modelled_ms"] / a["estimate_ms"] if a["estimate_ms"] > 0 else 1.0
        # The same for the kernels no model prices, over their roofline.
        a["over_roofline"] = (
            a["roofline_ms"] / a["roofline_at_ms"] if a["roofline_at_ms"] > 0 else 1.0
        )
        known = sum(floor_by.values())
        a["floor_bound"] = max(floor_by, key=floor_by.get) if known else None
        a["floor_bound_share"] = max(floor_by.values()) / known if known else 0.0
        a["ops"] = _names(rows)
        a["modelled_ops"] = _names([r for r in rows if name != "engine" and step_mix.modelled(r)])
        a["fusable_ops"] = _names([r for r in rows if name == "engine" or step_mix.fusable(r)])
        a["top_ops"] = [
            {"op": k, "ms": v[0] / steps, "calls": v[1] / steps}
            for k, v in sorted(by_op.items(), key=lambda kv: -kv[1][0])[:5]
        ]
        a["reading"] = reading(a, peak)
        out[name] = a
    return {"steps": steps, "kernels_ms": kernels_ms, "areas": out}


def priced_by(a: dict) -> str:
    """The models that price an area's kernels, by today's time: "Origami", or
    "Origami 70%, roofline only 30%" where more than one does."""
    by = {k: v for k, v in (a.get("priced_by") or {}).items() if v > 0.0}
    total = sum(by.values())
    if not total:
        return ""
    names = [(MODELS.get(k, k), v / total) for k, v in by.items()]
    if names[0][1] >= 0.95:
        return names[0][0]
    return ", ".join(f"{n} {s:.0%}" for n, s in names if s >= 0.05)


def reading(a: dict, peak: bool = False) -> str:
    """What the kernel report says of an area, in a sentence or two. ``peak`` adds
    where datasheet peak puts the area's floor."""
    today = a["today_ms"]
    if today <= 0.0:
        return ""
    if a["name"] == "engine":
        return (
            "Kernels the engine launches beside the model's own (fills, pads, layout "
            "copies). The model needs none of them; removing them is an engine change."
        )
    parts = []
    launch = a["launch_ms"] / today
    if launch >= 0.5:
        # Its floor is the bytes of a few rows: next to the launches, nothing.
        return (
            f"{a['calls']:.0f} calls a step at {a['us_per_call']:.1f} us each, {launch:.0%} of "
            "it at what launching a kernel costs: fewer or lighter launches (folded into a "
            "neighbour, batched) is the lever, a faster kernel body is not."
        )
    modelled = a.get("modelled_ms", today) / today
    by = {k: v for k, v in (a.get("priced_by") or {}).items() if k != "roofline" and v > 0.0}
    model = MODELS.get(max(by, key=by.get), "the simulator") if by else "the simulator"
    whose = f"{model}'s estimate"
    if modelled >= 0.05:
        some = "" if modelled >= 0.95 else f"the {modelled:.0%} of it a kernel model prices "
        if a["over_estimate"] >= 1.3:
            parts.append(
                f"{some}runs {a['over_estimate']:.1f}x over {whose} of the same shapes: "
                "the implementation is the limit, not the hardware"
            )
        elif a["over_estimate"] >= 1.05:
            parts.append(f"{some}runs {a['over_estimate']:.2f}x over {whose}")
        else:
            parts.append(f"{some}runs at {whose}")
    if modelled < 0.95:
        rest = "" if modelled < 0.05 else "the rest of "
        over = a.get("over_roofline", 1.0)
        parts.append(
            f"the simulators have no model of {rest}these kernels and price them by the "
            "flop/byte roofline, "
            + (
                f"which they run {over:.1f}x over: what that leaves to gain is what the "
                "hardware allows, not an estimate of an implementation"
                if over >= 1.05
                else "which they run at"
            )
        )
    left = a["floor_ms"] / today
    bound = {
        "bytes": "bytes moved over HBM, so only moving fewer bytes lowers it",
        "flops": "compute at peak, so only doing less arithmetic lowers it",
        "link": "bytes over the link, so only fewer or smaller messages lower it",
    }.get(a["floor_bound"] or "")
    if peak and bound and left < 0.98:
        parts.append(f"at datasheet peak it is {left:.0%} of today's time, set by {bound}")
    elif peak and bound:
        parts.append(f"it is at datasheet peak, set by {bound}")
    return ". ".join(p[0].upper() + p[1:] for p in parts) + "."


# -- the changes -----------------------------------------------------------


def _ceiling(levers: str, *flags: str) -> tuple:
    return ("--bound", "ceiling", "--ceiling-levers", levers, *flags)


def _share(part: float, whole: float) -> float:
    return 100.0 * part / whole if whole > 0.0 else 0.0


def _whose(roofline_pct: float) -> str:
    """Whose estimate a lever takes its kernels to, by the share of its room that is the roofline's."""
    if roofline_pct < 5.0:
        return "its model's estimate"
    if roofline_pct >= 95.0:
        return "its roofline estimate (no kernel model of it)"
    return (
        f"its estimate ({100.0 - roofline_pct:.0f}% of the room a kernel model's, "
        f"{roofline_pct:.0f}% the roofline's where there is no model)"
    )


def kernel_variants(
    summary: dict,
    *,
    calibrated: bool,
    peak: bool = False,
    reach_efficiency: float = REACH_EFFICIENCY,
    min_room_pct: float = MIN_ROOM_PCT,
) -> tuple[list[Variant], list[dict]]:
    """The lever-by-area grid, and the cells left out (too small to move the step).
    ``peak`` adds each area at datasheet peak (``reach``, ``floor``)."""
    out: list[Variant] = []
    skipped: list[dict] = []
    total = summary["kernels_ms"] or 1.0
    for name, a in summary["areas"].items():
        ops = ",".join(a["ops"])
        title = a["title"]
        cells = []
        if name == "engine":
            cells.append(
                (
                    "remove",
                    a["today_ms"],
                    _ceiling("fusion", "--ceiling-fused-ops", ops),
                    f"{title}: none of them launched",
                )
            )
        else:
            if a["fusable_ops"]:
                cells.append(
                    (
                        "fuse",
                        a["fusable_ms"],
                        _ceiling("fusion", "--ceiling-fused-ops", ",".join(a["fusable_ops"])),
                        f"{title}: its small passes folded into the kernels beside them",
                    )
                )
            if calibrated:
                scoped = ("--ceiling-kernel-ops", ops, "--ceiling-kernel-target")
                # How much of the lever's room is the roofline's (kernels no model prices).
                pct = _share(a["tune_roofline_ms"], a["tune_ms"])
                cells.append(
                    (
                        "tune",
                        a["tune_ms"],
                        _ceiling("kernel", *scoped, "body"),
                        f"{title}: each kernel body at {_whose(pct)}"
                        + (", a call still paying a launch" if pct >= 5.0 else ""),
                        "roofline" if pct >= 50.0 else "estimate",
                        pct,
                    )
                )
                # Only where it says more than the body alone: the area's launches, when
                # they hold enough of the step to move it. On kernels at launch cost
                # with no model, that is the launches gone: a bound.
                tuned = 100.0 * a["tune_ms"] / total >= min_room_pct
                launches = 100.0 * (a["lean_ms"] - a["tune_ms"]) / total
                if launches >= min_room_pct or (not tuned and launches > 1e-9):
                    pct = _share(a["lean_roofline_ms"], a["lean_ms"])
                    cells.append(
                        (
                            "lean",
                            a["lean_ms"],
                            _ceiling("kernel", *scoped, "estimate"),
                            f"{title}: each call at {_whose(pct)}, "
                            + (
                                "no launch paid"
                                if pct >= 50.0
                                else "its launch as light as the body"
                            ),
                            "bound" if pct >= 50.0 else "estimate",
                            pct,
                        )
                    )
            if peak:
                room = a["today_ms"] - a["floor_ms"]
                cells.append(
                    (
                        "reach",
                        room,
                        _ceiling(
                            "kernel",
                            "--ceiling-kernel-ops",
                            ops,
                            "--ceiling-kernel-efficiency",
                            f"{reach_efficiency:g}",
                        ),
                        f"{title}: each kernel at {reach_efficiency:.0%} of datasheet peak",
                    )
                )
                cells.append(
                    (
                        "floor",
                        room,
                        _ceiling("kernel", "--ceiling-kernel-ops", ops),
                        f"{title}: each kernel at datasheet peak",
                    )
                )
        for lever, room_ms, flags, what, *rests in cells:
            room_pct = 100.0 * room_ms / total
            if room_pct < min_room_pct:
                skipped.append({"area": name, "lever": lever, "room_pct": round(room_pct, 3)})
                continue
            basis, roofline = rests or (_LEVER_BASIS[lever], None)
            out.append(
                Variant(
                    f"{name}.{lever}",
                    "kernel",
                    name,
                    lever,
                    basis,
                    what,
                    extra=flags,
                    roofline_pct=roofline,
                )
            )
    if "collectives" in summary["areas"]:
        out.append(
            Variant(
                "collectives.overlap",
                "kernel",
                "collectives",
                "overlap",
                "restructure",
                "collectives: hidden behind the step's compute",
                extra=_ceiling("overlap"),
            )
        )
    out.append(
        Variant(
            "step_gap.launch",
            "kernel",
            "step_gap",
            "launch",
            "bound",
            "nothing between a step's kernels: the per-step gap and the launches removed",
            tier="framework",
            extra=_ceiling("launch"),
            key="step_gap.launch",
        )
    )
    return out, skipped


def reference_variants(
    calibrated: bool,
    reach_efficiency: float = REACH_EFFICIENCY,
    *,
    summary: dict | None = None,
    peak: bool = False,
) -> list[Variant]:
    """The whole-step lines the single changes are read against.

    ``ceiling.overlap_fusion`` is the ceiling: the step as it is simulated with its
    element-wise passes fused and its collectives hidden. ``ceiling.model`` is every
    lever of the grid that can be planned on at once -- each pass an area can fold
    (``summary``), every collective hidden and, under a calibration, each kernel body
    at its estimate with a launch still paid -- so no fold, overlap or tune of one
    area beats it. ``peak`` adds the bounds: every launch gone too
    (``ceiling.lean``), and the kernels at datasheet peak."""
    fold = sorted(
        {
            op
            for name, a in ((summary or {}).get("areas") or {}).items()
            if name != "engine"
            for op in a["fusable_ops"]
        }
    )
    folded = ("--ceiling-fused-ops", ",".join(fold)) if fold else ()
    areas = [a for n, a in ((summary or {}).get("areas") or {}).items() if n != "engine"]
    # Of what the kernels' estimates take off the step, the part that is the roofline's.
    rests = _share(sum(a["tune_roofline_ms"] for a in areas), sum(a["tune_ms"] for a in areas))
    out = [
        Variant(
            "ceiling.overlap_fusion",
            "reference",
            "ceiling",
            "overlap+fusion",
            "restructure",
            "the ceiling: every element-wise pass fused into its neighbour and every "
            "collective hidden, the kernels as they run today",
            extra=_ceiling("overlap,fusion"),
        ),
        Variant(
            "ceiling.model",
            "reference",
            "ceiling",
            "model",
            "estimate" if calibrated else "restructure",
            (
                "the ceiling with each kernel body at its estimate too (Origami, SDPA, the "
                "collectives model; the roofline where there is no model), a launch still "
                "paid per call"
                if calibrated
                else "every pass an area can fold fused and every collective hidden"
            ),
            extra=(
                _ceiling("overlap,fusion,kernel", "--ceiling-kernel-target", "body", *folded)
                if calibrated
                else _ceiling("overlap,fusion", *folded)
            ),
            roofline_pct=rests if calibrated and summary else None,
        ),
    ]
    if peak and calibrated:
        out.append(
            Variant(
                "ceiling.lean",
                "reference",
                "ceiling",
                "lean",
                "bound",
                "the ceiling with each kernel at its estimate outright, no launch paid",
                extra=_ceiling(
                    "overlap,fusion,kernel", "--ceiling-kernel-target", "estimate", *folded
                ),
            )
        )
    if peak:
        out += [
            Variant(
                "ceiling.reach",
                "reference",
                "ceiling",
                "reach",
                "reachable",
                f"every kernel at {reach_efficiency:.0%} of datasheet peak",
                extra=_ceiling("kernel", "--ceiling-kernel-efficiency", f"{reach_efficiency:g}"),
            ),
            Variant(
                "ceiling.all",
                "reference",
                "ceiling",
                "all",
                "bound",
                "every lever at its physical best, the kernels at datasheet peak",
                extra=("--bound", "ceiling"),
            ),
        ]
    return out


def _last(extra: Sequence[str], flag: str) -> str | None:
    """The value the projection ends up with for ``flag`` among the passthrough flags."""
    value = None
    for i, tok in enumerate(extra):
        if tok == flag and i + 1 < len(extra):
            value = extra[i + 1]
        elif tok.startswith(flag + "="):
            value = tok.split("=", 1)[1]
    return value


def _par(tp: int, ep: int = 1, dp: int = 1, dcp: int = 1, pp: int = 1) -> str:
    s = f"tp{tp}"
    for tag, v in (("ep", ep), ("dp", dp), ("dcp", dcp), ("pp", pp)):
        if v > 1:
            s += f"{tag}{v}"
    return s


def config_variants(base: Base, *, layouts: bool = True) -> tuple[list[Variant], list[str]]:
    """One projection per setting value around the point's own, and what was left out."""
    out: list[Variant] = []
    notes: list[str] = []
    extra = base.extra

    def knob(
        family: str,
        name: str,
        value,
        what: str,
        tier: str = "config",
        caveat: str = "",
        key: str = "",
    ):
        out.append(
            Variant(
                f"{family}.{value}",
                "config",
                family,
                str(value),
                "setting",
                what,
                tier=tier,
                knobs=((name, str(value)),),
                caveat=caveat,
                key=f"{family}.{key}" if key else "",
            )
        )

    def times(base_value: int, v: int) -> str:
        return {base_value * 2: "x2", base_value * 4: "x4", base_value // 2: "half"}.get(v, "")

    cap = int(float(base.knobs.get("maxseqs") or _last(extra, "--max-num-seqs") or 0))
    if cap > 0:
        for v in sorted({cap * 2, cap * 4} | ({cap // 2} if cap >= 2 else set())):
            knob(
                "running_cap", "maxseqs", v, f"running-request cap {cap} -> {v}", key=times(cap, v)
            )
    else:
        notes.append("running cap: none set, the clients bound it; not swept")

    budget = int(float(base.knobs.get("budget") or 0)) or P.ENGINE_STEP_BUDGET.get(
        base.engine.lower(), 8192
    )
    for v in (budget // 2, budget * 2, budget * 4):
        knob("step_budget", "budget", v, f"step token budget {budget} -> {v}", key=times(budget, v))

    chunk = base.knobs.get("chunk") or _last(extra, "--chunked-prefill-size")
    chunk = int(float(chunk)) if chunk not in (None, "") else None
    for v in sorted({4096, budget // 2} - {chunk}):
        if 0 < v < budget:
            knob(
                "chunked_prefill",
                "chunk",
                v,
                f"a prompt prefilled {v} tokens a step"
                + (f" (today {chunk})" if chunk else " (today: in one step, under the budget)"),
            )
    if chunk:
        knob("chunked_prefill", "chunk", 0, f"chunked prefill off (today {chunk})", key="off")

    exclusive = "--des-exclusive-prefill" in extra or str(base.knobs.get("sched", "")).startswith(
        "exclusive"
    )
    knob(
        "scheduler",
        "sched",
        "unified" if exclusive else "exclusive",
        "prefill batched into the decode steps"
        if exclusive
        else "prefill in steps of its own, the running decodes waiting",
        tier="framework",
        caveat="a scheduler policy, not a launch flag, on most engines",
        key="unified" if exclusive else "exclusive",
    )

    stream = int(float(base.knobs.get("stream") or _last(extra, "--stream-interval") or 1))
    for v in (4, 10) if stream <= 1 else (1, stream * 2):
        knob("stream_interval", "stream", v, f"stream interval {stream} -> {v} tokens a flush")

    spec = base.spec
    if spec is not None and spec.method != "none":
        stated = float(_last(extra, "--speculative-acceptance-length") or 0.0)
        pin = ("--speculative-acceptance-depth", str(spec.k)) if stated > 1.0 else ()
        how = (
            "acceptance read off the curve through the measured point"
            if stated > 1.0
            else "acceptance from the curve the projection resolves"
        )
        # Around the served depth, and around half of it: a drafter that is
        # accepted a few tokens in is cheaper drafting about that many.
        half = spec.k // 2
        near = {spec.k - 2, spec.k - 1, spec.k + 1, spec.k + 2, half - 1, half, half + 1}
        for k in sorted(near):
            if k >= 1 and k != spec.k:
                out.append(
                    Variant(
                        f"draft_depth.{k}",
                        "config",
                        "draft_depth",
                        str(k),
                        "setting",
                        f"draft depth {spec.k} -> {k}",
                        tier="config",
                        extra=pin,
                        spec=replace(spec, k=k, sweep=False),
                        caveat=how,
                        key=f"draft_depth.{k}",
                    )
                )
        if stated > 1.0:
            up = min(float(spec.k + 1), 1.0 + (stated - 1.0) * 1.1)
            out.append(
                Variant(
                    "acceptance.up10",
                    "config",
                    "acceptance",
                    "+10%",
                    "sensitivity",
                    f"10% more drafted tokens accepted a step ({stated:.3f} -> {up:.3f})",
                    tier="feature",
                    extra=("--speculative-acceptance-length", f"{up:.4f}"),
                    caveat="what a better drafter is worth, not a setting",
                    key="acceptance.up10",
                )
            )
    else:
        notes.append("speculation: off at this point; draft depth not swept")

    out.append(
        Variant(
            "prefix_cache.keep_all",
            "config",
            "prefix_cache",
            "keep all",
            "bound",
            "every reusable prefix still cached when its next turn arrives",
            tier="config",
            extra=_ceiling("cache"),
            key="prefix_cache.keep_all",
        )
    )

    # The host's time before a prompt's first step, where the point states one
    # (a calibration fits it to the measured time to first token): tokenising,
    # the chat template, and whatever else the kernels do not explain there.
    # Priced as gone: a bound, and on a latency metric of a short reply often
    # the largest one. The caveat names no cause: the tool does not know one.
    host = float(_last(extra, "--tokenize-overhead-us") or 0.0)
    if host > 0.0:
        out.append(
            Variant(
                "host_time.none",
                "config",
                "host_time",
                "none",
                "bound",
                f"no host time before a prompt's first step (today {host:g} us a prompt token)",
                tier="framework",
                extra=("--tokenize-overhead-us", "0"),
                caveat="the time to first token the kernels do not explain, all of it removed: "
                "look for what the host does per prompt before planning on any of it",
                key="host_time.none",
            )
        )

    par = base.par
    if layouts and not getattr(base, "disagg", None):
        tried: dict[str, tuple[str, int | None, str, str]] = {}

        def layout(spec_: str, what: str, conc: int | None = None, caveat: str = "", key: str = ""):
            if spec_ != _par(par.tp, par.ep, par.dp_attn, par.dcp, par.pp):
                tried.setdefault(spec_ + (f"@c{conc}" if conc else ""), (what, conc, caveat, key))

        fitted = "priced with a calibration fitted on the served layout"
        if par.ep > 1:
            layout(
                _par(par.tp, 1, par.dp_attn, par.dcp, par.pp),
                "expert parallelism off",
                None,
                fitted,
                "ep_off",
            )
        elif par.tp > 1:
            layout(
                _par(par.tp, par.tp, par.dp_attn, par.dcp, par.pp),
                f"expert parallelism over the {par.tp} GPUs",
                None,
                fitted,
                "ep_on",
            )
        if par.dp_attn > 1:
            layout(
                _par(par.tp, par.ep, 1, par.dcp, par.pp),
                "attention data parallelism off",
                None,
                fitted,
                "dp_off",
            )
        for d in (2, 4, 8):
            if d <= par.tp and d <= base.concurrency and d != par.dp_attn:
                layout(
                    _par(par.tp, par.ep, d, par.dcp, par.pp),
                    f"attention data parallel over {d} ranks",
                    None,
                    fitted,
                    f"dp{d}",
                )
        # Decode context parallelism is priced when the point runs it and only
        # switched off: its exchange is the least validated collective here, so
        # turning it on is not offered as a direction.
        if par.dcp > 1:
            layout(
                _par(par.tp, par.ep, par.dp_attn, 1, par.pp),
                "decode context parallelism off",
                None,
                fitted + "; the context-parallel exchange is the least validated collective",
                "dcp_off",
            )
        else:
            notes.append(
                "layouts: decode context parallelism is not offered, its exchange being the "
                "least validated collective in the model"
            )
        if par.tp >= 2 and par.tp % 2 == 0 and par.pp == 1 and base.concurrency >= 2:
            half = par.tp // 2
            layout(
                _par(
                    half,
                    min(par.ep, half),
                    min(par.dp_attn, half),
                    1 if half % par.dcp else par.dcp,
                ),
                f"two replicas of TP{half}, half the clients each",
                -(-base.concurrency // 2),
                fitted + "; the model must fit on half the GPUs",
                "two_replicas",
            )
        for key, (what, conc, caveat, name) in tried.items():
            out.append(
                Variant(
                    f"layout.{key}",
                    "config",
                    "layout",
                    key,
                    "setting",
                    what,
                    tier="config",
                    par=key.split("@", 1)[0],
                    concurrency=conc,
                    caveat=caveat,
                    key=f"layout.{name}" if name else "",
                )
            )
    return out, notes


# -- projecting ------------------------------------------------------------


def base_from_args(a: argparse.Namespace) -> Base:
    """The single point the arguments name; anything that names several is an error."""
    specs = list(dict.fromkeys(c for s in a.spec for c in P.SpecConfig.parse_many(s)))
    for name, values in (
        ("--model", a.model),
        ("--engine", a.engine),
        ("--precision", a.precision),
        ("--parallelism", a.parallelism),
        ("--concurrency", a.concurrency),
        ("--scenario", a.scenario),
        ("--mode", a.mode),
        ("--kv-config", a.kv_config),
        ("--spec", specs),
    ):
        if len(values) != 1:
            raise SystemExit(
                f"[inferasim:directions] {name} must name one value, the point the directions "
                f"are for; got {len(values)}"
            )
    if a.disagg:
        raise SystemExit("[inferasim:directions] a disaggregated layout is not supported yet")
    axes, hbm_gb = P.knob_axes_from_args(a)
    many = [x.name for x in axes if len(x.values) != 1]
    if many:
        raise SystemExit(f"[inferasim:directions] knob(s) with several values: {many}")
    weights = {}
    for item in a.checkpoint_dtypes:
        preset, _, path = item.rpartition("=")
        weights[preset] = P.CheckpointDtypes.load(path)
    return Base(
        model=P.ModelSpec.parse(a.model[0]),
        engine=a.engine[0],
        precision=a.precision[0],
        par=P.Parallelism.parse(a.parallelism[0]),
        concurrency=int(a.concurrency[0]),
        scenario=P.Scenario.parse(a.scenario[0], a.trace_max_requests),
        mode=a.mode[0],
        kv=P.KvConfig.parse(a.kv_config[0]),
        spec=specs[0],
        knobs={x.name: x.values[0] for x in axes},
        hbm_gb=hbm_gb,
        extra=P.projection_extra(a),
        anchors=[m for m in (P._anchor_meta(p) for p in P._anchor_files(a.anchors)) if m],
        weights=weights,
    )


def task_for(
    a: argparse.Namespace, base: Base, v: Variant | None, vid: str, extra: Sequence[str] = ()
):
    """The sweep task that projects the point with ``v`` applied, or why there is none."""
    knobs = {**base.knobs, **(dict(v.knobs) if v else {})}
    par = P.Parallelism.parse(v.par) if v and v.par else base.par
    tasks, uncovered = P.build_tasks(
        models=[base.model],
        engines=[base.engine],
        precisions=[base.precision],
        parallelisms=[par],
        concurrencies=[(v.concurrency if v and v.concurrency else base.concurrency)],
        scenarios=[base.scenario],
        modes=[base.mode],
        anchors=base.anchors,
        kv_configs=[base.kv],
        gpu_arch=a.gpu_arch,
        hbm_gb=base.hbm_gb,
        max_gpus=a.max_gpus,
        max_anchor_tp=a.max_anchor_tp,
        requests_per_client=a.requests_per_client,
        min_requests=a.min_requests,
        warmup_requests=a.warmup_requests,
        trace_max_requests=a.trace_max_requests,
        trace_duration_s=a.trace_duration_s,
        workdir=os.path.join(a.out_dir, "traces"),
        gpu_cost_per_hour=a.gpu_cost_per_hour,
        specs=[v.spec if v and v.spec is not None else base.spec],
        knob_axes=[P.KnobAxis(n, (str(val),)) for n, val in knobs.items()],
        extra=[*base.extra, *(v.extra if v else ()), *extra],
        golden_thinking=a.golden_thinking,
        checkpoint_dtypes=base.weights,
    )
    if not tasks:
        why = uncovered[0].reason if uncovered else f"needs more than --max-gpus {a.max_gpus}"
        return None, why
    task = tasks[0]
    # The sweep's own knob label is free text: it carries the change's name through the run.
    task["point"]["knobs"] = vid
    return task, ""


def gain_pct(metric: str, base: float, new: float) -> float | None:
    """How much better ``new`` is than ``base`` on ``metric``, in percent of a rate:
    a time's gain is the speed-up it gives (``base / new``)."""
    if not base or not new or base <= 0.0 or new <= 0.0:
        return None
    better = P.METRICS[metric][1]
    return 100.0 * ((new / base) if better else (base / new)) - 100.0


def _kind(reason: str) -> str:
    """A reason with its numbers taken out: the same check failing, by whatever amount."""
    return re.sub(r"\d+(?:\.\d+)?", "#", reason or "")


def usable(point: dict | None, tolerated: str = "") -> bool:
    """Whether a projected point can be read: feasible, or infeasible for the reason
    the point as given is (``tolerated``, the same check by whatever amount), which a
    served point outlives."""
    if not point:
        return False
    if point.get("feasible"):
        return True
    return bool(tolerated) and _kind(str(point.get("reason") or "")) == _kind(tolerated)


def _gains(metrics: Sequence[str], base: dict, point: dict | None, tolerated: str = "") -> dict:
    if not usable(point, tolerated):
        return {m: None for m in metrics}
    return {m: _round(gain_pct(m, base.get(m, 0.0), point.get(m, 0.0))) for m in metrics}


def _round(v: float | None, nd: int = 2) -> float | None:
    return None if v is None else round(v, nd)


#: Levers of one area where the second prices its kernels no slower than the first.
#: A kernel's estimate and datasheet peak are two models of it, and neither is held
#: under the other.
_CONTAINS = (("tune", "lean"), ("reach", "floor"))


#: The levers ``ceiling.model`` holds all of, on every area at once.
_IN_MODEL = ("fuse", "overlap", "tune")


def scatter_pct(
    kernel_cells: Sequence[Sequence[dict]],
    whole: float | None,
    metric: str,
    model: float | None = None,
) -> float:
    """How far the replay's own scatter moves ``metric``, read off the kernel levers.

    A kernel lever only makes steps shorter, a lever that contains another makes them
    no longer than it does, no fold, overlap or tuned body of one area beats them all
    on every area (``model``, ``ceiling.model``), and no lever beats every lever at
    its physical best (``whole``, ``ceiling.all``). A replay is a queue, though:
    shorter steps reorder what waits behind what, and a tail metric can come out
    worse. The largest such inversion is the size under which a gain on this metric
    says nothing.
    """
    worst = 0.0
    for cells in kernel_cells:
        by = {c["lever"]: c["gain_pct"].get(metric) for c in cells}
        for lever, g in by.items():
            if g is not None:
                worst = max(worst, -g, (g - whole) if whole is not None else 0.0)
                if model is not None and lever in _IN_MODEL:
                    worst = max(worst, g - model)
        for inner, outer in _CONTAINS:
            if by.get(inner) is not None and by.get(outer) is not None:
                worst = max(worst, by[inner] - by[outer])
    return worst


# -- reading the projections ----------------------------------------------


def assemble(
    *,
    metrics: Sequence[str],
    baseline: dict,
    summary: dict,
    variants: Sequence[Variant],
    points: dict[str, dict],
    unprojected: dict[str, str],
    min_gain_pct: float = MIN_GAIN_PCT,
    tolerated: str = "",
) -> dict:
    """The directions: per area and per setting, the gains of its changes and the one to rank it by."""
    rank = metrics[0]
    cells: dict[tuple[str, str], list[dict]] = {}
    for v in variants:
        p = points.get(v.id)
        cell = {
            "id": v.id,
            "lever": v.lever,
            "basis": v.basis,
            "what": v.what,
            "gain_pct": _gains(metrics, baseline, p, tolerated),
            "flags": [*(f"{n}={val}" for n, val in v.knobs), *v.extra],
        }
        if v.par:
            cell["parallelism"] = v.par
        if v.concurrency:
            cell["concurrency"] = v.concurrency
        if v.spec is not None:
            cell["spec"] = v.spec.label
        if v.caveat:
            cell["caveat"] = v.caveat
        if v.roofline_pct is not None:
            cell["roofline_pct"] = round(v.roofline_pct, 1)
        if p is None:
            cell["not_projected"] = unprojected.get(v.id, "not projected")
        elif not usable(p, tolerated):
            cell["infeasible"] = p.get("reason") or "infeasible"
        else:
            cell["values"] = {m: _round(p.get(m), 4) for m in metrics}
            for side in ("queue_wait_ms", "prefix_hit_rate", "spec_tokens_per_step"):
                if abs(float(p.get(side) or 0.0) - float(baseline.get(side) or 0.0)) > 1e-9:
                    cell.setdefault("moved", {})[side] = _round(p.get(side), 4)
        cells.setdefault((v.group, v.family), []).append(dict(cell, tier=v.tier))

    def g(cell) -> float:
        v = cell["gain_pct"].get(rank)
        return float("-inf") if v is None else v

    refs = {
        c["id"]: c["gain_pct"].get(rank)
        for (group, _), cs in cells.items()
        if group == "reference"
        for c in cs
    }
    scatter = scatter_pct(
        [cs for (group, _), cs in cells.items() if group == "kernel"],
        refs.get("ceiling.all"),
        rank,
        refs.get("ceiling.model"),
    )
    directions, tried, references = [], [], []
    for (group, family), cs in cells.items():
        if group == "reference":
            references += [{k: c[k] for k in c if k != "tier"} for c in cs]
            continue
        entry: dict[str, Any] = {"id": f"{group}-{family}", "group": group, "family": family}
        if group == "kernel":
            area = summary["areas"].get(family)
            entry["tier"] = cs[0]["tier"]
            entry["title"] = area["title"] if area else "the gap between a step's kernels"
            if area:
                entry["share_pct"] = _round(area["share_pct"])
                entry["reading"] = area["reading"]
            cs.sort(key=lambda c: _LEVER_ORDER.index(c["lever"]))
            entry["levers"] = {
                c["lever"]: {k: c[k] for k in c if k not in ("lever", "tier")} for c in cs
            }
            # Ranked by what can be planned on: a restructuring or an estimate first,
            # then (``--peak-bounds``) the fraction of datasheet peak, then a bound --
            # the first of them whose gain clears the floor and the replay's scatter.
            # Among estimates a kernel model's is preferred to the roofline's, which
            # says what the hardware allows and not what an implementation takes: a
            # lever that rests on the roofline ranks the area only where it is ahead
            # of the others by a gain worth ranking (other kernels carry it, and
            # leaving it out would miss them).
            pick = None
            for group_of in (("restructure", "estimate", "roofline"), ("reachable",), ("bound",)):
                ok = [
                    c
                    for c in cs
                    if c["basis"] in group_of and g(c) >= min_gain_pct and g(c) > scatter
                ]
                if ok:
                    pick = max((c for c in ok if c["basis"] != "roofline"), key=g, default=None)
                    by_roofline = max(
                        (c for c in ok if c["basis"] == "roofline"), key=g, default=None
                    )
                    if by_roofline is not None and (
                        pick is None or g(by_roofline) - g(pick) > max(min_gain_pct, scatter)
                    ):
                        pick = by_roofline
                    break
            pick = pick or max(cs, key=g)
            known = [g(c) for c in cs if c["gain_pct"].get(rank) is not None]
            entry["bound_pct"] = _round(max(known)) if known else None
        else:
            cs.sort(key=g, reverse=True)
            pick = cs[0]
            entry["tier"] = pick["tier"]
            entry["title"] = family.replace("_", " ")
            entry["tried"] = [{k: c[k] for k in c if k != "tier"} for c in cs]
        entry["lever"] = pick["lever"]
        entry["basis"] = pick["basis"]
        entry["what"] = pick["what"]
        entry["gain_pct"] = pick["gain_pct"]
        entry["flags"] = pick["flags"]
        for key in ("parallelism", "concurrency", "spec", "caveat", "moved", "roofline_pct"):
            if key in pick:
                entry[key] = pick[key]
        if g(pick) >= min_gain_pct and g(pick) <= scatter:
            entry["within_scatter"] = True
        (directions if g(pick) >= min_gain_pct else tried).append(entry)
    # Gains that clear the replay's scatter first, then the ones inside it.
    directions.sort(
        key=lambda e: (bool(e.get("within_scatter")), -(e["gain_pct"].get(rank) or 0.0))
    )
    for i, e in enumerate(directions, 1):
        e["rank"] = i
    tried.sort(key=lambda e: -(e["gain_pct"].get(rank) or float("-inf")))
    return {
        "directions": directions,
        "no_gain": tried,
        "references": references,
        "scatter_pct": _round(scatter),
    }


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v:+.1f}%"


def _label(metric: str) -> str:
    return P.METRICS[metric][0]


def _roofline_share(cell: dict) -> str:
    """Beside a basis: the part of a kernel lever's room that is the roofline's, where
    the basis does not already say all of it is."""
    pct = cell.get("roofline_pct")
    if pct is None or pct < 5.0 or cell.get("basis") == "bound":
        return ""
    if cell.get("basis") == "roofline":
        return "" if pct >= 95.0 else f": {pct:.0f}% of its room, the rest a kernel model's"
    return f"; {pct:.0f}% of its room on the roofline, no kernel model"


def _over(a: dict) -> str:
    """How far over its estimate an area runs: over the kernel models', and over the roofline of the rest."""
    today = a.get("today_ms") or 0.0
    parts = []
    if a.get("modelled_ms", today) > 0.0:
        parts.append(f"{a['over_estimate']:.2f}x")
    if today > 0.0 and a.get("roofline_ms", 0.0) >= 0.05 * today:
        x = a.get("over_roofline", 1.0)
        parts.append((f"{x:.1f}x" if x < 100.0 else "over 100x") + " its roofline")
    return ", ".join(parts)


def render_md(doc: dict) -> str:
    """The directions as a page: the ranking, where the step goes, the grid, what was tried."""
    metrics = doc["metrics"]
    rank = metrics[0]
    pt = doc["point"]
    out = [
        f"# Directions: {pt['model']} on {pt['engine']}, {pt['parallelism']}, "
        f"{pt['concurrency']} client(s), {pt['scenario']}",
        "",
        "Every number here is an InferaSim simulation of this point, not a measurement. "
        "A gain is against the point as it is simulated today, with one change made.",
        "",
        "Today, simulated: "
        + "; ".join(f"{_label(m)} {doc['baseline'].get(m, 0.0):.4g}" for m in metrics)
        + ".",
        "",
        f"## Ranked by {_label(rank)}",
        "",
    ]
    head = "| # | tier | change | " + " | ".join(f"gain, {m}" for m in metrics) + " | rests on |"
    out += [head, "|" + "---|" * (4 + len(metrics))]
    for e in doc["directions"]:
        out.append(
            f"| {e['rank']} | {e['tier']} | {e['what']} | "
            + " | ".join(_pct(e["gain_pct"].get(m)) for m in metrics)
            + f" | {BASIS[e['basis']]}"
            + _roofline_share(e)
            + ("; inside the replay's scatter" if e.get("within_scatter") else "")
            + " |"
        )
    if not doc["directions"]:
        out += ["", f"No change moved the point by {doc['min_gain_pct']:g}% or more."]
    if (doc.get("scatter_pct") or 0.0) >= 0.1:
        out += [
            "",
            f"The replay's own scatter on this metric is about {doc['scatter_pct']:.1f}%: kernel "
            "levers, which only shorten steps, came out that far out of order (a shorter step "
            "reorders what queues behind what, and a tail metric feels it). A gain of that "
            "size or less says nothing; such rows are ranked last.",
        ]
    out += [
        "",
        'How to read "rests on": a *simulated setting* is the point re-run with the setting '
        "changed. *Restructuring at its best* is a fusion or an overlap that removes the "
        "whole cost it targets. *Kernels at their model's estimate* prices the area as an "
        "efficient implementation of the same kernels would run: Origami for a GEMM, the "
        "SDPA simulator for attention, the collectives model. *Kernels at their roofline "
        "estimate* is the same lever on kernels the simulators have no model of: their "
        "bytes at the HBM bandwidth and FLOPs at the peak a kernel reaches, a launch still "
        "paid per call. It says what the hardware allows; how close an implementation gets "
        "is not modelled, so it ranks an area only where it is clearly ahead of the two "
        "above. An *upper bound* is what "
        "removing a cost outright would give, not what to plan on."
        + (
            " *A fraction of datasheet peak* is what the datasheet allows a kernel, "
            "whatever it takes to write: a bound as well."
            if doc.get("peak_bounds")
            else ""
        ),
        "",
        "## Where a step's time goes",
        "",
        f"Mean over the replay's {doc['step']['steps']} steps: "
        f"{doc['step']['kernels_ms']:.3f} ms of kernels a step"
        + (
            f", and a measured gap between them of {doc['step']['gap_us']['decode'] / 1000.0:.3f} ms "
            f"on a decode step ({doc['step']['gap_us']['mixed'] / 1000.0:.3f} ms on one with a prefill)"
            if doc["step"].get("gap_us")
            else ""
        )
        + ".",
        "",
        "| area | ms a step | share | calls a step | priced by | over that estimate | at launch cost |"
        + (" at datasheet peak, ms |" if doc.get("peak_bounds") else ""),
        "|---|---|---|---|---|---|---|" + ("---|" if doc.get("peak_bounds") else ""),
    ]
    for a in doc["step"]["areas"]:
        over = _over(a)
        out.append(
            f"| {a['title']} | {a['today_ms']:.3f} | {a['share_pct']:.1f}% | {a['calls']:.0f} | "
            f"{priced_by(a)} | {over} | "
            f"{100.0 * a['launch_ms'] / a['today_ms'] if a['today_ms'] else 0:.0f}% |"
            + (f" {a['floor_ms']:.3f} |" if doc.get("peak_bounds") else "")
        )
    out += [
        "",
        "\"Priced by\" is the model behind the simulator's estimate of the area's kernels, by "
        'today\'s time, and "over that estimate" how far above it they run. *Roofline only* '
        "means no kernel model: the estimate is bytes over HBM bandwidth or FLOPs over the "
        "peak a kernel reaches, which says what the hardware allows and not what an "
        "implementation takes. Such kernels are priced all the same, and every lever says how "
        "much of its room is theirs. A kernel at launch cost runs hundreds of times over its "
        "roofline: that is the launch, which only folding the kernel into another removes.",
        "",
    ]
    for a in doc["step"]["areas"]:
        if a.get("reading") and a["share_pct"] >= doc.get("min_room_pct", MIN_ROOM_PCT):
            top = ", ".join(f"{o['op']} {o['ms']:.3f} ms" for o in a["top_ops"][:3])
            out.append(f"- **{a['title']}** ({top}). {a['reading']}")
    levers = [lv for lv in _LEVER_ORDER if any(lv in e.get("levers", {}) for e in doc["_kernel"])]
    out += [
        "",
        f"## Kernel levers by area (gain on {_label(rank)})",
        "",
        "| area | " + " | ".join(levers) + " |",
        "|---|" + "---|" * len(levers),
    ]
    for e in doc["_kernel"]:
        out.append(
            f"| {e['title']} | "
            + " | ".join(
                _pct(e["levers"][lv]["gain_pct"].get(rank))
                + (" (r)" if (e["levers"][lv].get("roofline_pct") or 0.0) >= 50.0 else "")
                if lv in e["levers"]
                else ""
                for lv in levers
            )
            + " |"
        )
    marked = any(
        (c.get("roofline_pct") or 0.0) >= 50.0 for e in doc["_kernel"] for c in e["levers"].values()
    )
    out += [
        "",
        (
            "(r): most of the lever's room is on kernels priced by the roofline, with no "
            "kernel model behind it; under lean that is their launches gone, a bound. "
            if marked
            else ""
        )
        + " ".join(
            f"{lv}: {_LEVER_HELP[lv]}"
            + (f" ({doc['reach_efficiency']:.0%})" if lv == "reach" else "")
            + "."
            for lv in levers
        )
        + " An empty cell was not simulated: the lever's kernels hold too little of the "
        "step to move it, or the lever does not apply.",
        "",
        "## Settings tried",
        "",
        "| setting | change | " + " | ".join(f"gain, {m}" for m in metrics) + " | note |",
        "|---|---|" + "---|" * (len(metrics) + 1),
    ]
    for e in doc["_config"]:
        for c in e["tried"]:
            note = c.get("infeasible") or c.get("not_projected") or c.get("caveat") or ""
            out.append(
                f"| {e['title']} | {c['what']} | "
                + " | ".join(_pct(c["gain_pct"].get(m)) for m in metrics)
                + f" | {note} |"
            )
    if "techniques" in doc:
        from . import techniques as T

        out += T.render_md(doc)
    out += ["", "## The whole step, for scale", ""]
    for c in doc["references"]:
        out.append(
            f"- {c['what'][0].upper() + c['what'][1:]}: "
            + ", ".join(f"{_pct(c['gain_pct'].get(m))} {m}" for m in metrics)
            + f" ({BASIS[c['basis']]}{_roofline_share(c)})."
        )
    if doc.get("notes"):
        out += ["", "## Notes", ""] + [f"- {n}" for n in doc["notes"]]
    return "\n".join(out) + "\n"


# -- the tool ---------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = P.build_parser()
    ap.prog = "inferasim directions"
    ap.description = __doc__.split("\n\n")[0]
    ap.set_defaults(mode=["simulate"])
    grp = ap.add_argument_group("directions")
    grp.add_argument(
        "--metric",
        nargs="+",
        default=list(DEFAULT_METRICS),
        choices=sorted(P.METRICS),
        help="Metrics a gain is reported on; the first one ranks.",
    )
    grp.add_argument(
        "--only",
        nargs="+",
        default=["kernel", "config"],
        choices=["kernel", "config"],
        help="Price only the kernel levers, or only the settings.",
    )
    grp.add_argument(
        "--areas",
        default=None,
        help="JSON or YAML file of area rules replacing the built-in ones "
        "({'areas': [{'name', 'title', 'match': [{'pools', 'kinds', 'ops'}]}]}).",
    )
    grp.add_argument(
        "--reach-efficiency",
        type=float,
        default=REACH_EFFICIENCY,
        help="Fraction of peak the 'reach' lever prices a kernel at (with --peak-bounds).",
    )
    grp.add_argument(
        "--peak-bounds",
        action="store_true",
        help="Also price each area at datasheet peak: the 'reach' and 'floor' levers and the "
        "whole-step bounds. They are bounds, never ranked before a lever that rests on a "
        "kernel's estimate. Off by default.",
    )
    grp.add_argument(
        "--min-gain-pct",
        type=float,
        default=MIN_GAIN_PCT,
        help="A change under this gain on the ranking metric is listed as tried, not ranked.",
    )
    grp.add_argument(
        "--min-room-pct",
        type=float,
        default=MIN_ROOM_PCT,
        help="A kernel lever is simulated only when its kernels hold this share of the step.",
    )
    grp.add_argument(
        "--no-layouts", action="store_true", help="Leave the other layouts of the same GPUs out."
    )
    grp.add_argument(
        "--techniques",
        nargs="*",
        default=None,
        metavar="FILE",
        help="Also estimate each technique of your list on the point: one or more YAML files "
        "of the techniques to price (with no file, the ones INFERASIM_TECHNIQUES names). An "
        "entry names its kernels or a setting and how it is modelled: its kernels at a "
        "measured effect, at the simulators' estimate, fused, overlapped or moving fewer "
        "bytes, or its setting changed. No list is built in; "
        "examples/techniques.example.yaml shows the format.",
    )
    grp.add_argument(
        "--technique-outcomes",
        action="store_true",
        help="With --techniques: also read what campaigns measured after building a "
        "technique (its 'used' benches in the list) and give each technique its reach "
        "(measured over simulated) and the gain to expect. Off by default: the list is "
        "then priced by the simulation alone.",
    )
    return ap


def _calibration(extra: Sequence[str]) -> tuple[str | None, dict | None]:
    """The stack calibration among the projection flags, and its per-step part (None without one)."""
    path = _last(extra, "--kernel-calibration")
    if not path:
        return None, None
    try:
        with open(path) as fh:
            steps = json.load(fh).get("steps")
    except (OSError, ValueError):
        return path, None
    return path, steps if isinstance(steps, dict) else None


def _point_dict(p) -> dict:
    return asdict(p)


def _project(tasks: list[dict], a: argparse.Namespace, sink: str, done: dict[str, dict]) -> None:
    todo = [t for t in tasks if t["point"]["knobs"] not in done]
    if not todo:
        return
    for p in P.run(todo, jobs=a.jobs, sink=sink):
        done[p.knobs] = _point_dict(p)


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if not 0.0 < a.reach_efficiency <= 1.0:
        ap.error("--reach-efficiency must be in (0, 1]")
    base = base_from_args(a)
    rules = load_areas(a.areas)
    os.makedirs(a.out_dir, exist_ok=True)
    os.environ.setdefault("INFERASIM_PARETO_POINT_LOGS", os.path.join(a.out_dir, "logs"))
    sink = os.path.join(a.out_dir, "points.partial.jsonl")
    done: dict[str, dict] = {}
    if a.resume:
        done = {
            p.knobs: _point_dict(p)
            for p in P.load_partial(sink)
            if not p.reason.startswith("worker failed")
        }
    elif os.path.exists(sink):
        os.remove(sink)
    t0 = time.perf_counter()
    cal_path, cal_steps = _calibration(base.extra)
    calibrated = cal_steps is not None
    notes: list[str] = []

    # The point as it is, twice: once plain, once writing the kernel report the
    # areas are read from. The two must agree; the report is only an output.
    report_path = os.path.join(a.out_dir, "kernels.json")
    first = []
    for vid, extra in (("today", ()), ("today.report", ("--des-kernel-shapes", report_path))):
        task, why = task_for(a, base, None, vid, extra)
        if task is None:
            raise SystemExit(f"[inferasim:directions] the point cannot be projected: {why}")
        first.append(task)
    print(f"[inferasim:directions] the point as it is ({len(first)} projections)", flush=True)
    _project(first, a, sink, done)
    today = done.get("today") or {}
    missing = [m for m in a.metric if not today.get(m)]
    if missing:
        why = today.get("reason") or f"it has no {', '.join(missing)}"
        raise SystemExit(f"[inferasim:directions] the point cannot be read as given: {why}")
    # A point the memory model says does not fit, and that replays all the same: it is
    # taken as served, and a change is read unless it fails for another reason.
    tolerated = "" if today.get("feasible") else str(today.get("reason") or "")
    if tolerated:
        notes.append(
            f"The point is infeasible as modelled ({tolerated}) and replays all the same; it "
            "is read as served. A change that is infeasible for any other reason is left out."
        )
    twin = done.get("today.report") or {}
    drift = gain_pct(a.metric[0], today[a.metric[0]], twin.get(a.metric[0], 0.0))
    if drift is None or abs(drift) > 0.01:
        notes.append(
            "The replay that wrote the kernel report did not reproduce the plain one "
            f"({_pct(drift)} on {a.metric[0]}): read gains under that size as noise."
        )
    try:
        with open(report_path) as fh:
            report = json.load(fh)
        summary = summarise(report, rules, peak=a.peak_bounds)
    except (OSError, ValueError) as exc:
        raise SystemExit(
            f"[inferasim:directions] no kernel report at {report_path}: {exc}"
        ) from None

    variants: list[Variant] = []
    skipped: list[dict] = []
    if "kernel" in a.only:
        grid, skipped = kernel_variants(
            summary,
            calibrated=calibrated,
            peak=a.peak_bounds,
            reach_efficiency=a.reach_efficiency,
            min_room_pct=a.min_room_pct,
        )
        variants += grid + reference_variants(
            calibrated, a.reach_efficiency, summary=summary, peak=a.peak_bounds
        )
        if not cal_path:
            notes.append(
                "No --kernel-calibration: the step is the simulators' own estimate of the "
                "kernels, so there is no 'tune' lever: the kernel levers are the ceiling's "
                "fusion and overlap."
            )
        elif not calibrated:
            notes.append(
                "The --kernel-calibration has no 'steps': it moves the kernel report but not "
                "the replay's step time, so there is no 'tune' lever."
            )
    if "config" in a.only:
        settings, left = config_variants(base, layouts=not a.no_layouts)
        variants += settings
        notes += left
    listed: dict[str, Any] | None = None
    priced: list[dict] = []
    tech_variants: list[Variant] = []
    if a.techniques is not None:
        from . import techniques as T

        try:
            listed = T.load(a.techniques or None)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"[inferasim:directions] --techniques: {exc}") from None
        has = [
            name
            for name, there in (
                ("speculation", base.spec is not None and base.spec.method != "none"),
                ("context_parallel", base.par.dcp > 1),
            )
            if there
        ]
        tech_variants, priced, not_priced = T.plan(
            listed,
            report,
            calibrated=calibrated,
            peak=a.peak_bounds,
            min_room_pct=a.min_room_pct,
            settings={v.key: v.id for v in variants if v.key},
            has=has,
            reach_efficiency=a.reach_efficiency,
        )
    tasks, unprojected = [], {}
    for v in [*variants, *tech_variants]:
        task, why = task_for(a, base, v, v.id)
        if task is None:
            unprojected[v.id] = why
        else:
            tasks.append(task)
    print(
        f"[inferasim:directions] {len(tasks)} change(s) to project"
        + (f", {len(unprojected)} that cannot be" if unprojected else ""),
        flush=True,
    )
    _project(tasks, a, sink, done)

    result = assemble(
        metrics=a.metric,
        baseline=today,
        summary=summary,
        variants=variants,
        points=done,
        unprojected=unprojected,
        min_gain_pct=a.min_gain_pct,
        tolerated=tolerated,
    )
    if listed is not None:
        result.update(
            T.assemble(
                priced,
                done,
                metrics=a.metric,
                baseline=today,
                unprojected=unprojected,
                tolerated=tolerated,
                min_gain_pct=a.min_gain_pct,
                scatter_pct=result["scatter_pct"] or 0.0,
            )
        )
        result["techniques_not_priced"] = not_priced
        result["technique_list"] = {
            "files": listed["files"],
            "count": len(listed["techniques"]),
            "outcomes": bool(a.technique_outcomes),
        }
        if a.technique_outcomes:
            seen = T.outcomes(listed)
            for e in result["techniques"] + result["techniques_no_gain"]:
                runs = seen.get(e["id"]) or []
                r = T.reach(runs)
                if r is None:
                    continue
                gain = e["gain_pct"].get(a.metric[0])
                e["outcomes"] = {
                    "benches": len(runs),
                    "kept": sum(1 for x in runs if x.get("kept", True)),
                    "reach": round(r, 2),
                    "expected_pct": None if gain is None else _round(gain * r),
                }
        notes.append(
            "Each technique is estimated alone, on the kernels it acts on, the rest of the "
            "step as it runs today. One with an effect measured elsewhere takes that effect "
            "here, whatever the shapes and the stack it was measured on; one modelled by the "
            "simulators' estimate, a fold or an overlap is what the change gives at its best. "
            "Two techniques on the same kernels do not add."
        )
    areas = list(summary["areas"].values())
    priced = {v.family for v in variants if v.group == "kernel"}
    unpriced = {name: x for name, x in summary["areas"].items() if name not in priced}
    # Kernels of some size that no model prices: priced by the roofline, and said so.
    step_ms = summary["kernels_ms"] or 1.0
    by_roofline = [
        f"{x['title']} ({x['roofline_ms']:.3f} ms a step, "
        f"{100.0 * x['roofline_ms'] / step_ms:.1f}% of its kernel time)"
        for x in summary["areas"].values()
        if x["name"] != "engine" and 100.0 * x["roofline_ms"] / step_ms >= a.min_room_pct
    ]
    if "kernel" in a.only and by_roofline:
        notes.append(
            "Kernels the simulators have no model of are priced by the flop/byte roofline: "
            + "; ".join(by_roofline)
            + ". Their 'tune' is the body at that roofline with a launch still paid per call "
            "(the kernel's own, or the cheapest the profile measured), so one already at "
            "launch cost has nothing to tune: 'fuse' prices folding it into a neighbour, and "
            "'lean' its launch gone, a bound. A kernel model of them would turn these from "
            "what the hardware allows into an estimate."
        )
    small = [x["title"] for x in unpriced.values()]
    if small and "kernel" in a.only:
        notes.append(
            f"Areas with no lever simulated, each lever's kernels under {a.min_room_pct:g}% "
            "of the step: " + "; ".join(small) + "."
        )
    notes.append(
        "The kernel levers are the ceiling's: the simulated step with passes fused, "
        "collectives hidden and kernels at their estimate (Origami for a GEMM, the SDPA "
        "simulator for attention, the collectives model; the roofline where there is no "
        "model). A lever on one area leaves the rest of the step as it runs today. The "
        "levers of one area contain each other "
        "(lean >= tune" + (", floor >= reach" if a.peak_bounds else "") + "), so they do not "
        "add; changes to different areas or settings roughly compound, and a combination to "
        "plan on needs its own run."
    )
    doc = {
        "schema": SCHEMA,
        "version": VERSION,
        "label": "simulation, not measurement",
        "point": {
            "model": base.model.preset,
            "checkpoint": base.model.checkpoint,
            "engine": base.engine,
            "precision": base.precision,
            "parallelism": today["parallelism"],
            "concurrency": base.concurrency,
            "scenario": today["scenario"],
            "spec": today["spec"],
            "knobs": base.knobs,
            "flags": base.extra,
            "kernel_calibration": cal_path,
            "infeasible_as_modelled": tolerated or None,
        },
        "metrics": list(a.metric),
        "rank_metric": a.metric[0],
        "kernel_levers": "ceiling" + ("+peak" if a.peak_bounds else ""),
        "peak_bounds": bool(a.peak_bounds),
        "reach_efficiency": a.reach_efficiency if a.peak_bounds else None,
        "min_gain_pct": a.min_gain_pct,
        "min_room_pct": a.min_room_pct,
        "baseline": {
            **{m: today.get(m) for m in a.metric},
            **{
                k: today.get(k)
                for k in (
                    "interactivity",
                    "total_tput_per_gpu",
                    "tpot_p50_ms",
                    "ttft_p50_ms",
                    "queue_wait_ms",
                    "prefix_hit_rate",
                    "spec_tokens_per_step",
                    "spec_al_source",
                )
            },
        },
        "step": {
            "steps": summary["steps"],
            "kernels_ms": round(summary["kernels_ms"], 4),
            "gap_us": (
                {
                    "decode": float(cal_steps.get("decode_gap_us") or 0.0),
                    "mixed": float(cal_steps.get("mixed_gap_us") or 0.0),
                }
                if calibrated
                else None
            ),
            "areas": [
                {k: (round(v, 4) if isinstance(v, float) else v) for k, v in area.items()}
                for area in areas
            ],
        },
        **result,
        "skipped": skipped,
        "notes": notes,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    with open(os.path.join(a.out_dir, "points.json"), "w") as fh:
        json.dump(done, fh, indent=1)
    with open(os.path.join(a.out_dir, "directions.json"), "w") as fh:
        json.dump(doc, fh, indent=1)
    every = doc["directions"] + doc["no_gain"]
    page = dict(
        doc,
        _kernel=sorted(
            (e for e in every if e["group"] == "kernel"), key=lambda e: -(e.get("share_pct") or 0.0)
        ),
        _config=[e for e in every if e["group"] == "config"],
    )
    with open(os.path.join(a.out_dir, "directions.md"), "w") as fh:
        fh.write(render_md(page))
    print(
        f"[inferasim:directions] {len(doc['directions'])} direction(s) from "
        f"{len(tasks) + len(first)} projections in {doc['elapsed_s']:.1f} s",
        flush=True,
    )
    for e in doc["directions"][:12]:
        print(
            f"  {e['rank']:>2}. {_pct(e['gain_pct'].get(a.metric[0])):>8}  [{e['tier']}, "
            f"{BASIS[e['basis']]}] {e['what']}"
        )
    if listed is not None:
        print(
            f"[inferasim:directions] techniques: {len(doc['techniques'])} ranked, "
            f"{len(doc['techniques_no_gain'])} estimated under {a.min_gain_pct:g}%, "
            f"{len(doc['techniques_not_priced'])} with nothing to estimate on this point "
            f"(of {doc['technique_list']['count']} in the list)",
            flush=True,
        )
        for e in doc["techniques"][:12]:
            print(
                f"  {e['rank']:>2}. {_pct(e['gain_pct'].get(a.metric[0])):>8}  [{e['tier']}, "
                f"{e['kind']}] {e['title']}"
            )
    for name in ("directions.md", "directions.json", "kernels.json", "points.json"):
        print(f"  {os.path.join(a.out_dir, name)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
