###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""A list of techniques you name, and an estimate of each on a point.

:mod:`directions` asks the model where a deployment's next gain is, by area of
the step and by setting. This is the other half: the techniques you would
apply, each priced on the same point by the same replay, so that they can be
tried one by one in the order of what each is worth.

InferaSim ships no list. You write the techniques you want priced in a YAML file
of your own, at any path, and name it: ``directions --techniques FILE [FILE ...]``
(or ``INFERASIM_TECHNIQUES``, the files separated like a ``PATH``). An example
to start from is ``infera/projection/examples/techniques.example.yaml``.

A list file is a mapping with ``techniques`` (and ``families`` where techniques
share kernels), or just the list of techniques::

    families:                       # optional: kernels by name, for acts_on
      expert_gemm: {title: expert GEMMs, match: [{kinds: [gemm], ops: ["moe_*"]}]}
    techniques:
      - id: expert_tiles            # (or name:) unique over the files given
        title: "expert GEMMs: tiles sized to the rows each expert receives"
        acts_on: [expert_gemm]      # families, and / or
        kernels: ["engine:attn_*"]  # kernels named outright
        effect: {scale: 0.8}        # how it is modelled: one of the effects below
      - {id: cap_doubled, setting: running_cap.x2}   # an effect can be written flat

A technique's kernels are rows of the point's kernel report (``kernels.json`` of
a directions run lists them). A family's ``match`` is a list of matchers, a row
being the family's when one holds: ``pools``, ``kinds``, ``ops`` (``fnmatch``
patterns; all that are given have to match), ``not_ops``, and ``where: {FIELD:
VALUE}`` to hold it to the calls whose field has that value (``!VALUE``: has
not). ``kernels`` names rows without a family: ``OP`` or ``POOL:OP`` patterns,
``OP@FIELD=VALUE`` for a field. The other keys of a technique: ``tier`` (kernel,
config, framework, feature), ``bound: true`` (a setting at its limit: the most it
can give, not what to expect), ``needs`` (speculation, context_parallel: the
point has to have it), ``check`` (what to verify on a deployment first),
``evidence`` (where the effect was measured), ``how`` (the ways it is done) and
``used`` (where it was built and what it gave). Keys the tool does not know are
left alone.

Every technique is modelled, by its ``effect``:

  * ``scale: F``      -- its kernels at ``F`` of what they take on this point,
    never under their floor: an effect measured elsewhere, applied here;
  * ``to: body``      -- its kernels' bodies at the simulators' estimate of them,
    a call still paying its launch: a kernel tuned;
  * ``to: estimate``  -- the same, the launch as light as the body: several
    kernels made one;
  * ``fuse: true``    -- its kernels folded into their neighbours: they cost nothing;
  * ``overlap: true`` -- its kernels hidden behind the step's compute: a
    collective, or a compute kernel on a stream of its own;
  * ``bytes: F``      -- its kernels moving ``F`` of their bytes;
  * ``setting: KEY``  -- the directions tool's change of that setting, simulated
    (a pattern takes the best of the changes it names).

A technique with no effect is refused (``check``): the list holds only what an
estimate can be made for. ``directions --techniques`` prices it on its point and
writes it, ranked, into ``directions.json`` (``techniques``) and
``directions.md``. Every number is a simulation of the point, not a measurement.

A technique that was built can be recorded in its list file: ``techniques
record`` adds a way it was done (``how``) and the bench (``used``), or the
technique itself where the file does not have it. The benches are not read by a
pricing unless asked for (``directions --technique-outcomes``).

Usage::

    python -m ...inference_projection.directions <point flags> --techniques my_list.yaml
    python -m ...inference_projection.techniques check --files my_list.yaml
    python -m ...techniques list --how --files my_list.yaml
    python -m ...techniques record expert_tiles --file my_list.yaml \\
        --how "sort the tokens by expert before the GEMM" \\
        --cell my_model/c8 --measured-pct 3.0 --by "run 2"
    python -m ...techniques record lm_head_tuned --file my_list.yaml --title "..." \\
        --acts-on dense_gemm --to body
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import sys
from collections.abc import Sequence
from typing import Any

SCHEMA = "inferasim.techniques"
VERSION = 2

#: The list files to read where none is named, separated like a ``PATH``.
ENV = "INFERASIM_TECHNIQUES"

TIERS = ("kernel", "config", "framework", "feature")
TARGETS = ("estimate", "body")
NEEDS = ("speculation", "context_parallel")
#: The mechanisms a technique is modelled by: an effect names exactly one.
EFFECTS = ("scale", "to", "fuse", "overlap", "bytes", "setting")
#: How a technique's number came about, most plannable first.
KINDS = {
    "measured_effect": "its effect measured elsewhere, applied to this point's kernels",
    "setting": "the setting changed, simulated",
    "estimate": "its kernels at the simulators' estimate of them",
    "bytes": "its kernels moving fewer bytes, the rest of each call as today",
    "restructure": "its kernels folded into their neighbours or hidden behind compute, at its best",
    "bound": "an upper bound: the setting at its limit, simulated",
}
_KIND_ORDER = tuple(KINDS)
_USED_KEYS = ("cell", "simulated_pct", "measured_pct", "kept", "by")


# -- the list ------------------------------------------------------------------


def files(paths: Sequence[str] | None = None) -> list[str]:
    """The list files to read: the ones named, else the ones ``INFERASIM_TECHNIQUES`` names."""
    named = [str(p) for p in paths or [] if str(p).strip()]
    if not named:
        named = [p for p in os.environ.get(ENV, "").split(os.pathsep) if p.strip()]
    if not named:
        raise ValueError(
            "no list of techniques: name a YAML file of the techniques to price "
            f"(or set {ENV}); infera/projection/examples/techniques.example.yaml is one to "
            "start from"
        )
    return named


def _yaml(path: str) -> dict:
    """A list file as a mapping: its ``families`` and ``techniques``, or just the techniques."""
    import yaml

    with open(path) as fh:
        try:
            doc = yaml.safe_load(fh)
        except yaml.YAMLError as exc:
            raise ValueError(f"{path}: not YAML: {exc}") from None
    if isinstance(doc, list):
        doc = {"techniques": doc}
    if not isinstance(doc, dict):
        raise ValueError(
            f"{path}: expected a mapping with techniques (and families), or a list of techniques"
        )
    for key in ("families", "techniques"):
        want = dict if key == "families" else list
        if doc.get(key) is not None and not isinstance(doc[key], want):
            raise ValueError(f"{path}: {key} is a {'mapping' if want is dict else 'list'}")
    return doc


def _list(v) -> list[str]:
    if v is None:
        return []
    return [str(x).strip() for x in (v if isinstance(v, (list, tuple)) else [v]) if str(x).strip()]


_MATCH_KEYS = ("pools", "kinds", "ops", "not_ops")


def _matcher(raw, where: str) -> dict:
    """A matcher as the tool reads one: lists of patterns, and at most one field (``where``)."""
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: a matcher is a mapping ({', '.join(_MATCH_KEYS)}, where)")
    m: dict[str, Any] = {}
    for key in _MATCH_KEYS:
        pats = _list(raw.get(key)) + _list(raw.get(key[:-1]) if key != "not_ops" else None)
        if pats:
            m[key] = pats
    cond = raw.get("where")
    if cond is not None:
        if not isinstance(cond, dict):
            raise ValueError(f"{where}: where is a mapping of one field to its value")
        m["where"] = {str(k): str(v) for k, v in cond.items()}
    return m


def _family(name: str, raw, where: str) -> dict:
    """A family as the tool reads one: ``match`` a list of matchers, however it was written."""
    if isinstance(raw, list):
        raw = {"match": raw}
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: family {name}: a mapping with its matchers (match)")
    flat = (*_MATCH_KEYS, "pool", "kind", "op", "where")
    match = raw.get("match")
    if match is None and any(k in raw for k in flat):
        match = [raw]  # one matcher, written flat
    if isinstance(match, dict):
        match = [match]
    if not isinstance(match, list):
        match = []
    fam = {k: v for k, v in raw.items() if k not in flat}
    fam["match"] = [_matcher(m, f"{where}: family {name}") for m in match]
    return fam


def _named(pattern: str) -> dict:
    """A kernel named outright (``OP``, ``POOL:OP``, ``OP@FIELD=VALUE``) as a matcher."""
    name, _, cond = pattern.partition("@")
    pool, sep, op = name.rpartition(":")
    m: dict[str, Any] = {"ops": [op or "*"]}
    if sep and pool:
        m["pools"] = [pool]
    if cond:
        field, _, value = cond.partition("=")
        m["where"] = {field.strip(): value.strip()}
    return m


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _technique(raw: dict, where: str) -> tuple[dict, dict | None]:
    """A technique as the tool reads one, and the family of the kernels it names outright
    (``kernels``), if it names any."""
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: a technique is a mapping: {raw!r}")
    tid = str(raw.get("id") or raw.get("name") or "").strip() or _slug(str(raw.get("title") or ""))
    if not tid:
        raise ValueError(f"{where}: a technique needs an id: {raw!r}")
    effect = raw.get("effect")
    if effect is None:  # written flat: scale: 0.8 beside the id
        effect = {k: raw[k] for k in EFFECTS if k in raw}
    if not isinstance(effect, dict):
        raise ValueError(f"{where}: {tid}: effect is a mapping ({', '.join(EFFECTS)})")
    used = raw.get("used") or []
    if not isinstance(used, list) or not all(isinstance(u, dict) for u in used):
        raise ValueError(f"{where}: {tid}: used is a list of benches")
    acts_on, own = _list(raw.get("acts_on")), None
    kernels = raw.get("kernels")
    items = kernels if isinstance(kernels, (list, tuple)) else [kernels]
    items = [k for k in items if isinstance(k, dict) or str(k or "").strip()]
    if items:
        match = [
            _matcher(k, f"{where}: {tid}: kernels")
            if isinstance(k, dict)
            else _named(str(k).strip())
            for k in items
        ]
        said = ", ".join(str(k).strip() for k in items if not isinstance(k, dict))
        own = {"title": said or f"the kernels of {tid}", "match": match}
        acts_on.append(f"{tid}_kernels")
    return {
        "id": tid,
        "title": str(raw.get("title") or tid).strip(),
        "tier": str(raw.get("tier") or "kernel").strip(),
        "acts_on": acts_on,
        "effect": dict(effect),
        "bound": bool(raw.get("bound")),
        "needs": _list(raw.get("needs")),
        "check": str(raw.get("check") or "").strip(),
        "evidence": str(raw.get("evidence") or "").strip(),
        "how": _list(raw.get("how")),
        "used": [dict(u) for u in used],
    }, own


def load(paths: Sequence[str] | None = None) -> dict:
    """The list of the files named, or of the ones ``INFERASIM_TECHNIQUES`` names (later
    files add techniques and families). Raises ``ValueError`` where no file is named and
    on a list that does not hold together."""
    named = files(paths)
    reg: dict[str, Any] = {"files": named, "families": {}, "techniques": []}
    for path in named:
        doc = _yaml(path)
        for name, fam in (doc.get("families") or {}).items():
            reg["families"].setdefault(str(name), _family(str(name), fam, path))
        for raw in doc.get("techniques") or []:
            t, own = _technique(raw, path)
            if own is not None:
                reg["families"].setdefault(f"{t['id']}_kernels", own)
            reg["techniques"].append(t)
    if not reg["techniques"]:
        raise ValueError(f"techniques: {', '.join(named)}: no technique is listed")
    errors = validate(reg)
    if errors:
        raise ValueError("techniques: " + "; ".join(errors))
    return reg


def validate(reg: dict) -> list[str]:
    """What is wrong with the list, as sentences; none when it holds together."""
    errors = []
    for name, fam in reg["families"].items():
        match = fam.get("match") if isinstance(fam, dict) else None
        if not isinstance(match, list) or not match:
            errors.append(f"family {name}: needs a list of matchers")
            continue
        for m in match:
            if len(m.get("where") or {}) > 1:
                errors.append(f"family {name}: a matcher holds to one field at most (where)")
    seen: set[str] = set()
    for t in reg["techniques"]:
        tid = t["id"]
        if tid in seen:
            errors.append(f"{tid}: listed twice")
        seen.add(tid)
        if t["tier"] not in TIERS:
            errors.append(f"{tid}: tier {t['tier']!r} is none of {', '.join(TIERS)}")
        unknown = [f for f in t["acts_on"] if f not in reg["families"]]
        if unknown:
            errors.append(f"{tid}: acts on {', '.join(unknown)}, which no family names")
        bad = [n for n in t["needs"] if n not in NEEDS]
        if bad:
            errors.append(f"{tid}: needs {', '.join(bad)}: choose from {', '.join(NEEDS)}")
        for u in t["used"]:
            if not u.get("cell") or u.get("measured_pct") is None:
                errors.append(f"{tid}: a bench (used) needs the cell and the gain measured there")
        eff = t["effect"]
        keys = [k for k in EFFECTS if k in eff]
        if not keys:
            errors.append(
                f"{tid}: is not modelled: give it an effect ({', '.join(EFFECTS)}), "
                "or it cannot be given an estimate"
            )
            continue
        if len(keys) > 1 or set(eff) - set(EFFECTS):
            errors.append(f"{tid}: effect is one of {', '.join(EFFECTS)}")
            continue
        key = keys[0]
        if key in ("scale", "bytes") and not _fraction(eff[key]):
            errors.append(f"{tid}: {key} {eff[key]!r} is not a fraction in [0, 1]")
        if key == "to" and eff["to"] not in TARGETS:
            errors.append(f"{tid}: to {eff['to']!r} is none of {', '.join(TARGETS)}")
        if key in ("fuse", "overlap") and eff[key] is not True:
            errors.append(f"{tid}: {key} is true or left out")
        if key == "setting" and not str(eff["setting"] or "").strip():
            errors.append(f"{tid}: setting names a setting change of the directions tool")
        if key != "setting" and not t["acts_on"]:
            errors.append(f"{tid}: acts on no kernel family and changes no setting")
        if t["bound"] and key != "setting":
            errors.append(f"{tid}: bound is for a setting at its limit")
    return errors


def _fraction(v) -> bool:
    try:
        return 0.0 <= float(v) <= 1.0 and not isinstance(v, bool)
    except (TypeError, ValueError):
        return False


# -- a technique on a point's kernels -------------------------------------------


def _held(row: dict, cond: str) -> bool:
    from . import step_mix

    return step_mix._holds(row, cond)


def _matches(row: dict, m: dict) -> bool:
    for key, plural in (("pool", "pools"), ("kind", "kinds"), ("op", "ops")):
        pats = m.get(plural)
        if pats and not any(fnmatch.fnmatchcase(str(row.get(key) or ""), p) for p in pats):
            return False
    op = str(row.get("op") or "")
    if any(fnmatch.fnmatchcase(op, p) for p in m.get("not_ops") or []):
        return False
    return all(_held(row, f"{k}={v}") for k, v in (m.get("where") or {}).items())


def on_report(family: dict, report: dict) -> dict:
    """A family on a kernel report: the kernels it names as a scoped lever takes them
    (``POOL:OP``, with ``@KEY=VALUE`` where the family holds to a field), their time a step
    today (ms) and their share of the step's kernel time."""
    steps = max(1, int(report.get("steps") or 1))
    names: set[str] = set()
    mine = total = 0.0
    for row in report.get("kernels") or []:
        n = float(row.get("calls") or 0.0)
        us = row.get("est_us")
        if not n or us is None:
            continue
        ms = float(us) * n / 1000.0
        total += ms
        if row.get("kind") == "engine":
            continue  # the engine's own kernels: no technique of the model's acts on them
        for m in family["match"]:
            if _matches(row, m):
                cond = "".join(f"@{k}={v}" for k, v in (m.get("where") or {}).items())
                names.add(f"{row['pool']}:{row['op']}{cond}")
                mine += ms
                break
    return {
        "ops": tuple(sorted(names)),
        "today_ms": mine / steps,
        "share_pct": 100.0 * mine / total if total else 0.0,
    }


def _said(effect: dict, bound: bool = False) -> tuple[str, str, str]:
    """``(kind, lever, what is done to the kernels)`` of an effect."""
    if "scale" in effect:
        s = float(effect["scale"])
        return "measured_effect", f"x{s:g}", f"at {s:g} of what they take today"
    if "to" in effect:
        tail = (
            ", a call still paying its launch"
            if effect["to"] == "body"
            else ", the launch as light as the body"
        )
        return "estimate", str(effect["to"]), f"at the simulators' estimate of them{tail}"
    if "fuse" in effect:
        return "restructure", "fuse", "folded into the kernels beside them"
    if "overlap" in effect:
        return "restructure", "overlap", "hidden behind the step's compute"
    if "bytes" in effect:
        b = float(effect["bytes"])
        return "bytes", f"bytes{b:g}", f"moving {b:g} of their bytes"
    return ("bound" if bound else "setting"), "setting", f"setting {effect.get('setting')}"


def kind_of(t: dict) -> str:
    """How a technique is priced: a key of :data:`KINDS`."""
    return _said(t["effect"], t["bound"])[0]


def _flags(effect: dict, ops: str) -> tuple:
    """The projection flags that apply ``effect`` to the kernels ``ops`` names."""
    from . import directions as D

    if "scale" in effect or "bytes" in effect:
        target = "scale" if "scale" in effect else "bytes"
        return D._ceiling(
            "kernel",
            "--ceiling-kernel-ops",
            ops,
            "--ceiling-kernel-target",
            target,
            "--ceiling-kernel-scale",
            f"{float(effect[target]):g}",
        )
    if "to" in effect:
        return D._ceiling(
            "kernel", "--ceiling-kernel-ops", ops, "--ceiling-kernel-target", str(effect["to"])
        )
    if "fuse" in effect:
        return D._ceiling("fusion", "--ceiling-fused-ops", ops)
    return D._ceiling("overlap", "--ceiling-overlap-ops", ops)


def plan(
    reg: dict,
    report: dict,
    *,
    calibrated: bool,
    peak: bool = False,
    min_room_pct: float = 0.5,
    settings: dict[str, str] | None = None,
    has: Sequence[str] = (),
    reach_efficiency: float = 0.85,
) -> tuple[list, list[dict], list[dict]]:
    """What to project for the list on a point, and how each technique reads it.

    ``settings`` is the directions tool's setting changes on this point, by key
    (``Variant.key`` -> its id); None when settings are not priced. ``has`` is what
    the point has of :data:`NEEDS`. A technique on kernels is one projection: the
    kernels of every family it acts on that the point runs, changed as its effect
    says, the rest of the step as it runs today. Techniques that do the same to the
    same kernels share that projection. With ``peak`` a technique that makes
    kernels faster (``to``, ``scale``) also gets a reference beside its estimate:
    those kernels at ``reach_efficiency`` of datasheet peak. It says what is left
    where the stack runs them at the simulators' estimate already, and flags an
    effect measured elsewhere that asks for more than that here. Returns the variants to project,
    the techniques priced -- each with the projections its number is read from --
    and the ones that are not, with why."""
    from . import directions as D

    variants: dict[str, Any] = {}
    priced, left = [], []
    fams = {name: on_report(f, report) for name, f in reg["families"].items()}
    for t in reg["techniques"]:
        base = {k: t[k] for k in ("id", "title", "tier")}
        for key in ("check", "evidence", "how"):
            if t[key]:
                base[key] = t[key]
        missing = [n for n in t["needs"] if n not in has]
        if missing:
            left.append(
                {**base, "why": f"the point has no {' or '.join(missing).replace('_', ' ')}"}
            )
            continue
        kind, lever, said = _said(t["effect"], t["bound"])
        entry = {**base, "kind": kind, "effect": said}
        if "setting" in t["effect"]:
            key = str(t["effect"]["setting"])
            keys = sorted(k for k in settings or {} if fnmatch.fnmatchcase(k, key))
            if not keys:
                left.append(
                    {
                        **base,
                        "why": "the point has no such setting to change, or that group of "
                        "changes was left out (--only)",
                    }
                )
                continue
            entry["on"] = [{"setting": k, "variant": settings[k]} for k in keys]
            priced.append(entry)
            continue
        there = [n for n in t["acts_on"] if fams[n]["ops"]]
        titles = [reg["families"][n].get("title") or n for n in t["acts_on"]]
        if not there:
            left.append(
                {
                    **base,
                    "why": f"the point runs none of the kernels it acts on ({', '.join(titles)})",
                }
            )
            continue
        ops = tuple(sorted({op for n in there for op in fams[n]["ops"]}))
        # Families may hold the same kernels: the share is of the kernels, counted once.
        share = on_report(
            {"match": [m for n in there for m in reg["families"][n]["match"]]}, report
        )
        title = ", ".join(reg["families"][n].get("title") or n for n in there)
        if share["share_pct"] < min_room_pct:
            left.append(
                {
                    **base,
                    "why": "too little of the step to move it: "
                    f"{title} ({share['share_pct']:.2f}% of the step's kernel time)",
                }
            )
            continue
        if "to" in t["effect"] and not calibrated:
            left.append(
                {
                    **base,
                    "why": "no --kernel-calibration: its kernels are priced at the simulators' "
                    "estimate already",
                }
            )
            continue
        vid = f"tech.{'+'.join(there)}.{lever}"
        if vid not in variants:
            variants[vid] = D.Variant(
                vid,
                "technique",
                "+".join(there),
                lever,
                "bound" if kind == "bound" else kind if kind in D.BASIS else "estimate",
                f"{title}: {said}",
                extra=_flags(t["effect"], ",".join(ops)),
            )
        cell = {
            "families": there,
            "title": title,
            "share_pct": round(share["share_pct"], 2),
            "ops": list(ops),
            "variant": vid,
        }
        if peak and ("to" in t["effect"] or "scale" in t["effect"]):
            bid = f"tech.{'+'.join(there)}.reach"
            said = f"at {reach_efficiency:.0%} of datasheet peak, plus a launch"
            if bid not in variants:
                variants[bid] = D.Variant(
                    bid,
                    "technique",
                    "+".join(there),
                    "reach",
                    "bound",
                    f"{title}: {said}",
                    extra=D._ceiling(
                        "kernel",
                        "--ceiling-kernel-ops",
                        ",".join(ops),
                        "--ceiling-kernel-efficiency",
                        f"{reach_efficiency:g}",
                    ),
                )
            cell["peak_variant"], cell["peak_said"] = bid, said
        entry["on"] = [cell]
        priced.append(entry)
    return list(variants.values()), priced, left


def assemble(
    priced: list[dict],
    points: dict[str, dict],
    *,
    metrics: Sequence[str],
    baseline: dict,
    unprojected: dict[str, str] | None = None,
    tolerated: str = "",
    min_gain_pct: float = 1.0,
    scatter_pct: float = 0.0,
) -> dict:
    """The list as the projections read: each technique's gain, and the ranking. A
    setting pattern that names several changes takes the best of them. A technique
    under ``min_gain_pct`` is listed as priced with no gain worth ranking; one whose
    gain is inside the replay's scatter ranks last. The ranking is by the estimate;
    what its kernels give at a fraction of datasheet peak (``at_peak_pct``) is
    carried beside it and ranks nothing; an estimate over it by ``min_gain_pct``
    or more is flagged (``above_peak``)."""
    from . import directions as D

    rank = metrics[0]
    unprojected = unprojected or {}

    def read(cell: dict) -> dict:
        c = dict(cell)
        p = points.get(c["variant"])
        c["gain_pct"] = D._gains(metrics, baseline, p, tolerated)
        if c.get("peak_variant"):
            c["at_peak_pct"] = D._gains(metrics, baseline, points.get(c["peak_variant"]), tolerated)
        if p is None:
            c["not_projected"] = unprojected.get(c["variant"], "not projected")
        elif not D.usable(p, tolerated):
            c["infeasible"] = p.get("reason") or "infeasible"
        return c

    def g(gains: dict | None) -> float:
        v = (gains or {}).get(rank)
        return float("-inf") if v is None else float(v)

    ranked, flat = [], []
    for t in priced:
        cells = sorted((read(c) for c in t["on"]), key=lambda c: -g(c.get("gain_pct")))
        best = cells[0]
        entry = {k: v for k, v in t.items() if k != "on"}
        entry["basis"] = KINDS[t["kind"]]
        entry["gain_pct"] = best.get("gain_pct") or {m: None for m in metrics}
        entry["where"] = best.get("title") or best.get("setting")
        if g(best.get("at_peak_pct")) > float("-inf"):
            # Its kernels at a fraction of datasheet peak: a reference, not what to expect.
            entry["at_peak_pct"], entry["at_peak"] = best["at_peak_pct"], best["peak_said"]
            if g(entry["gain_pct"]) >= g(best["at_peak_pct"]) + min_gain_pct:
                entry["above_peak"] = True
        entry["on"] = cells
        gain = g(entry["gain_pct"])
        if gain >= min_gain_pct and gain <= scatter_pct:
            entry["within_scatter"] = True
        (ranked if gain >= min_gain_pct else flat).append(entry)
    ranked.sort(
        key=lambda e: (
            bool(e.get("within_scatter")),
            -g(e["gain_pct"]),
            _KIND_ORDER.index(e["kind"]),
            e["id"],
        )
    )
    for i, e in enumerate(ranked, 1):
        e["rank"] = i
    flat.sort(key=lambda e: (-g(e["gain_pct"]), e["id"]))
    return {"techniques": ranked, "techniques_no_gain": flat}


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v:+.1f}%"


def render_md(doc: dict) -> list[str]:
    """The list's section of a directions page."""
    metrics = doc["metrics"]
    rank = metrics[0]
    src = doc.get("technique_list") or {}
    out = [
        "",
        f"## Techniques, each estimated on this point (gain on {rank})",
        "",
        f"The techniques of the list given ({src.get('count', 0)}), each simulated on this point with the "
        "rest of the step as it runs today: its kernels at an effect measured elsewhere, at "
        "the simulators' estimate of them, folded into their neighbours, hidden behind "
        "compute or moving fewer bytes, or its setting changed. The order is the order to "
        "try them in. The gains are each technique's alone: two that act on the same "
        "kernels do not add.",
        "",
    ]
    rows = doc.get("techniques") or []
    if rows:
        out += [
            "| # | technique | tier | acts on | gain | rests on | notes |",
            "|---|---|---|---|---|---|---|",
        ]
        for e in rows:
            notes = []
            if e.get("outcomes"):
                o = e["outcomes"]
                notes.append(
                    f"built {o['benches']} time(s), kept {o['kept']}: measured over simulated "
                    f"{o['reach']:g}, so expect {_pct(o.get('expected_pct'))}"
                )
            if e.get("within_scatter"):
                notes.append("inside the replay's scatter")
            if e.get("above_peak"):
                notes.append(
                    f"more than its kernels give {e['at_peak']} "
                    f"({_pct(e['at_peak_pct'].get(rank))}): check the effect on this stack first"
                )
            elif ((e.get("at_peak_pct") or {}).get(rank) or 0.0) > (e["gain_pct"].get(rank) or 0.0):
                notes.append(f"{e['at_peak']}: {_pct(e['at_peak_pct'].get(rank))}")
            if len(e["on"]) > 1:
                notes.append(
                    "the best of "
                    + ", ".join(
                        f"{c.get('setting')} {_pct((c.get('gain_pct') or {}).get(rank))}"
                        for c in e["on"][:4]
                    )
                )
            out.append(
                f"| {e['rank']} | {e['title']} (`{e['id']}`) | {e['tier']} | "
                f"{e['where']} | {_pct(e['gain_pct'].get(rank))} | {e['basis']} | "
                f"{'; '.join(notes)} |"
            )
        ways = [e for e in rows if e.get("how") or e.get("check")]
        if ways:
            out += ["", "How each is done, and what to check first:", ""]
            for e in ways:
                out.append(f"- `{e['id']}`" + (f" (check: {e['check']})" if e.get("check") else ""))
                out += [f"  - {w}" for w in e.get("how") or []]
    else:
        out.append(f"No technique moved the point by {doc['min_gain_pct']:g}% or more.")
    flat = doc.get("techniques_no_gain") or []
    if flat:
        out += [
            "",
            f"Estimated, under {doc['min_gain_pct']:g}%: "
            + "; ".join(
                f"`{e['id']}` {_pct(e['gain_pct'].get(rank))}"
                + (
                    f" ({e['at_peak']}: {_pct(e['at_peak_pct'].get(rank))})"
                    if ((e.get("at_peak_pct") or {}).get(rank) or 0.0)
                    > max(e["gain_pct"].get(rank) or 0.0, 0.0)
                    else ""
                )
                for e in flat
            )
            + ".",
        ]
    left = doc.get("techniques_not_priced") or []
    if left:
        why: dict[str, list[str]] = {}
        for e in left:
            why.setdefault(e["why"], []).append(e["id"])
        out += ["", "Nothing to estimate on this point:", ""]
        out += [f"- {w}: " + ", ".join(f"`{i}`" for i in ids) for w, ids in why.items()]
    return out


# -- what campaigns measured ------------------------------------------------------


def outcomes(reg: dict | None = None) -> dict[str, list[dict]]:
    """What campaigns measured after building a technique, by technique id: each
    bench of its ``used``, kept or not, with the gain simulated for it then. A
    pricing reads them only when asked, so a ranking can be made with or without
    what earlier runs found."""
    reg = reg or load()
    return {t["id"]: list(t["used"]) for t in reg["techniques"] if t["used"]}


def reach(runs: Sequence[dict]) -> float | None:
    """Measured over simulated, the median over a technique's benches, a loss counting as zero."""
    ratios = sorted(
        max(0.0, float(r["measured_pct"])) / float(r["simulated_pct"])
        for r in runs
        if r.get("simulated_pct") and r.get("measured_pct") is not None
    )
    if not ratios:
        return None
    mid = len(ratios) // 2
    return ratios[mid] if len(ratios) % 2 else (ratios[mid - 1] + ratios[mid]) / 2.0


# -- recording a technique that was used -------------------------------------------

_PLAIN = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.*/-]*$")
_WORDS = {"true", "false", "null", "yes", "no", "on", "off", "~"}


def _scalar(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return f"{v:g}"
    s = str(v)
    return s if _PLAIN.match(s) and s.lower() not in _WORDS else json.dumps(s)


def _flow(d: dict) -> str:
    return "{" + ", ".join(f"{k}: {_scalar(v)}" for k, v in d.items()) + "}"


def _item(key: str, v) -> str:
    """One item of an entry's ``how`` or ``used``, as the list file writes them."""
    return _flow(v) if key == "used" else json.dumps(str(v))


def _emit(e: dict, indent: str) -> str:
    """One entry as the list file writes its own: a block of ``key: value`` lines."""
    pad = indent + "  "
    lines = []
    for k, v in e.items():
        if k in ("how", "used"):
            lines.append(f"{pad}{k}:")
            lines += [f"{pad}  - {_item(k, x)}" for x in v]
            continue
        if isinstance(v, dict):
            val = _flow(v)
        elif isinstance(v, list):
            val = "[" + ", ".join(_scalar(x) for x in v) + "]"
        elif k in ("title", "check", "evidence"):
            val = json.dumps(str(v))
        else:
            val = _scalar(v)
        lines.append(f"{pad}{k}: {val}")
    lines[0] = f"{indent}- " + lines[0][len(pad) :]
    return "\n".join(lines)


def _indent(text: str, path: str) -> str:
    """The list file's own indent of an entry; the techniques have to be its last key."""
    keys = re.findall(r"^([A-Za-z_][\w-]*):", text, re.M)
    if not keys or keys[-1] != "techniques":
        raise ValueError(
            f"{path}: to add to a list file its techniques have to be under a techniques: "
            "key, the file's last"
        )
    first = re.search(r"^([ \t]*)- \S", text[text.rindex("\ntechniques:") + 12 :], re.M)
    return first.group(1) if first else "  "


def _write(path: str, text: str) -> None:
    """Replace the list file with ``text``, if what is written still holds together."""
    tmp = path + ".add"
    with open(tmp, "w") as fh:
        fh.write(text.rstrip("\n") + "\n")
    try:
        load([tmp])
    except ValueError:
        os.unlink(tmp)
        raise
    os.replace(tmp, path)


def _add_items(text: str, indent: str, tid: str, items: dict[str, list]) -> str:
    """``text`` with items added to the lists (``how``, ``used``) of the entry ``tid``:
    after a list's last item where the entry has the list, else as a new list at the
    end of the entry. No other line of the file changes."""
    lines = text.rstrip("\n").split("\n")
    head = re.compile(rf"^{re.escape(indent)}- id:\s*{re.escape(tid)}\s*$")
    at = next((i for i, ln in enumerate(lines) if head.match(ln)), None)
    if at is None:
        raise ValueError(f"record: {tid} is not an entry of the list file written as `- id: {tid}`")
    pad = indent + "  "
    end = at + 1
    while end < len(lines) and lines[end].startswith(pad) and lines[end].strip():
        end += 1
    for key, new in items.items():
        if not new:
            continue
        add = [f"{pad}  - {_item(key, x)}" for x in new]
        start = next((i for i in range(at + 1, end) if lines[i].rstrip() == f"{pad}{key}:"), None)
        if start is None:
            lines[end:end] = [f"{pad}{key}:", *add]
        else:
            last = start + 1
            while last < end and lines[last].startswith(pad + "  "):
                last += 1
            lines[last:last] = add
        end += len(add) + (1 if start is None else 0)
    return "\n".join(lines) + "\n"


def record(
    entry: dict,
    path: str | None = None,
    outcome: dict | None = None,
    how: str | None = None,
) -> dict:
    """Make sure a technique that was used is in the list, with the way it was done
    and what it gave.

    ``entry`` is the technique as the list keeps one (``id`` at least). One the list
    has keeps every line it has; ``how`` (the way it was done this time) is added to
    its ways where it is not one of them yet. One the list does not have is added at
    the end, and has to be modelled: a title, an effect, and the kernel families it
    acts on unless its effect is a setting. ``outcome`` (``cell``, ``measured_pct``,
    and ``simulated_pct``, ``kept``, ``by`` where known) is added to the technique's
    benches (``used``). ``path`` is the list file to add to (the one
    ``INFERASIM_TECHNIQUES`` names where it is left out). Returns ``{"id", "added",
    "how", "outcome"}``."""
    named = files([path] if path else None)
    if len(named) != 1:
        raise ValueError("record: name the one list file to add to (--file)")
    path = named[0]
    reg = load([path])
    tid = str(entry.get("id") or "").strip()
    have = next((t for t in reg["techniques"] if tid == t["id"]), None)
    run = None
    if outcome:
        if not outcome.get("cell") or outcome.get("measured_pct") is None:
            raise ValueError("record: an outcome needs the cell and the gain measured there")
        run = {k: outcome[k] for k in _USED_KEYS if outcome.get(k) not in (None, "")}
        if run.get("kept", True):
            run.pop("kept", None)
    how = str(how or "").strip()
    with open(path) as fh:
        text = fh.read()
    indent = _indent(text, path)
    if have is None:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", tid):
            raise ValueError(f"record: an id is lower-case letters, digits and _ ({tid!r})")
        if not str(entry.get("title") or "").strip():
            raise ValueError(
                f"record: {tid} is not in the list: say what is changed (--title) and how "
                "it is modelled, or name the listed technique it is a way of"
            )
        new = {k: v for k, v in entry.items() if v not in (None, "", [], {}, False)}
        if how:
            new["how"] = [how]
        if run:
            new["used"] = [run]
        _write(path, text.rstrip("\n") + "\n" + _emit(new, indent) + "\n")
    else:
        items = {
            "how": [how] if how and how not in have["how"] else [],
            "used": [run] if run else [],
        }
        if any(items.values()):
            _write(path, _add_items(text, indent, tid, items))
    return {"id": tid, "added": have is None, "how": how or None, "outcome": run}


# -- the tool --------------------------------------------------------------------


def _count(reg: dict) -> str:
    by: dict[str, int] = {}
    for t in reg["techniques"]:
        by[kind_of(t)] = by.get(kind_of(t), 0) + 1
    names = {
        "measured_effect": "with a measured effect",
        "setting": "a setting",
        "estimate": "to the kernels' estimate",
        "bytes": "fewer bytes",
        "restructure": "fused or overlapped",
        "bound": "a setting at its limit",
    }
    return f"{len(reg['techniques'])} technique(s), each modelled: " + ", ".join(
        f"{by[k]} {names[k]}" for k in _KIND_ORDER if k in by
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="inferasim techniques", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list", help="print the list")
    ls.add_argument("--tier", choices=TIERS, help="only this tier's techniques")
    ls.add_argument("--how", action="store_true", help="also the ways each is done")
    ls.add_argument("--json", action="store_true")
    ck = sub.add_parser(
        "check", help="check that the list holds together and all of it is modelled"
    )
    rc = sub.add_parser(
        "record",
        help="record a technique that was used: the way it was done and what it gave, "
        "and the technique itself where the list does not have it",
    )
    rc.add_argument("id", help="the technique's name in the list (lower case, digits, _)")
    rc.add_argument("--how", help="the way it was done this time, in a sentence")
    rc.add_argument("--title", help="what is changed, in a sentence (needed for a new technique)")
    rc.add_argument("--tier", choices=TIERS, default="kernel")
    rc.add_argument("--acts-on", nargs="+", default=[], metavar="FAMILY", help="kernel families")
    eff = rc.add_mutually_exclusive_group()
    eff.add_argument("--setting", metavar="KEY", help="a setting change of the directions tool")
    eff.add_argument("--scale", type=float, help="its kernels at this fraction of today's time")
    eff.add_argument("--to", choices=TARGETS, help="its kernels at the simulators' estimate")
    eff.add_argument("--fuse", action="store_true", help="its kernels folded into their neighbours")
    eff.add_argument("--overlap", action="store_true", help="its kernels hidden behind compute")
    eff.add_argument("--bytes", type=float, help="its kernels moving this fraction of their bytes")
    rc.add_argument(
        "--bound", action="store_true", help="a setting at its limit: the most it gives"
    )
    rc.add_argument("--needs", nargs="+", default=[], choices=NEEDS)
    rc.add_argument("--check", help="what to verify on a deployment before building it")
    rc.add_argument("--evidence", help="where the effect size was measured")
    rc.add_argument("--cell", help="the deployment it was used on")
    rc.add_argument("--measured-pct", type=float, help="the gain measured there")
    rc.add_argument("--simulated-pct", type=float, help="the gain simulated for it there then")
    rc.add_argument("--reverted", action="store_true", help="benched and not kept")
    rc.add_argument("--by", help="the run and iteration, in a few words")
    rc.add_argument("--file", help=f"the list file to add to (default: the one {ENV} names)")
    for p in (ls, ck):
        p.add_argument(
            "--files",
            nargs="+",
            metavar="FILE",
            help=f"the list files (default: the ones {ENV} names)",
        )
    a = ap.parse_args(argv)
    try:
        if a.cmd == "record":
            effect: dict[str, Any] = {}
            for key in ("setting", "scale", "to", "bytes"):
                if getattr(a, key) is not None:
                    effect = {key: getattr(a, key)}
            for key in ("fuse", "overlap"):
                if getattr(a, key):
                    effect = {key: True}
            entry = {
                "id": a.id,
                "title": a.title,
                "tier": a.tier,
                "acts_on": a.acts_on,
                "effect": effect,
                "bound": a.bound,
                "needs": a.needs,
                "check": a.check,
                "evidence": a.evidence,
            }
            outcome = None
            if a.cell or a.measured_pct is not None:
                outcome = {
                    "cell": a.cell,
                    "simulated_pct": a.simulated_pct,
                    "measured_pct": a.measured_pct,
                    "kept": not a.reverted,
                    "by": a.by or "",
                }
            said = record(entry, a.file, outcome, a.how)
            print(
                f"[inferasim:techniques] {said['id']}: "
                + ("added to the list" if said["added"] else "in the list already")
                + (f"; noted {json.dumps(said['outcome'])}" if said["outcome"] else "")
            )
            print(f"[inferasim:techniques] {_count(load([a.file] if a.file else None))}")
            return 0
        reg = load(a.files)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"[inferasim:techniques] {exc}") from None
    if a.cmd == "check":
        print(f"[inferasim:techniques] {_count(reg)}")
        return 0
    rows = [t for t in reg["techniques"] if not a.tier or t["tier"] == a.tier]
    if a.json:
        json.dump({"schema": SCHEMA, "version": VERSION, "techniques": rows}, sys.stdout, indent=1)
        print()
        return 0
    for t in rows:
        said = _said(t["effect"], t["bound"])[2]
        on = ", ".join(t["acts_on"]) or "-"
        print(f"{t['id']:34s} {t['tier']:9s} {on:22s} {said}")
        print(f"    {t['title']}")
        if a.how:
            for w in t["how"]:
                print(f"      - {w}")
    print(f"{len(rows)} technique(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
