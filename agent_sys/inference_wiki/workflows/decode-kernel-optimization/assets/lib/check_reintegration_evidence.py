#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""check_reintegration_evidence: the headline e2e numbers of a kernel_reintegration_result are backed by its own
table, the A/B is same-node, the headline arms are not accuracy-invalid, and a `kept` verdict carries a delta beyond
the stated noise band plus a MoE routing-distribution guard measured on the integrated kernel set.

Contract (agent_sys validator body): reads inputs.json (handoff ids), args.json, materials.json (id -> staged content
dir); ALWAYS writes verdict.json {id: bool} and validator_report.txt ("what is wrong — how to fix it").

args (values may arrive as strings):
  max_routing_l1   float, default 0.3   per-layer L1 distance of normalized expert counts, new arm vs its reference
  tpot_tol_ms      float, default 0.011 summary vs table agreement
  accept_tol       float, default 0.02  kept only: |accept_mean base - new| (same native acceptance regime)
  table            str,   default items/result/e2e_ab.csv
"""

import csv
import json
import math
from pathlib import Path

STATUSES = {"kept", "rejected", "neutral", "void", "open"}
COLS = [
    "run_tag",
    "arm",
    "node",
    "image",
    "kernel_set",
    "accuracy",
    "tpot_p50_ms",
    "d_step_1_20_ms",
    "d_step_21_40_ms",
]


def _num(x):
    try:
        if x is None or isinstance(x, bool):
            return None
        value = float(x)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _get(d, dotted):
    cur = d
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def check(root: Path, args: dict):
    P, notes = [], []
    max_l1 = _num(args.get("max_routing_l1", 0.3))
    tol = _num(args.get("tpot_tol_ms", 0.011))
    acc_tol = _num(args.get("accept_tol", 0.02))
    table = args.get("table", "items/result/e2e_ab.csv")
    sp = root / "items/result/summary.json"
    try:
        s = json.loads(sp.read_text())
    except (OSError, ValueError) as e:
        return [
            f"items/result/summary.json unreadable ({e}) — follow reintegrate_decode_kernels.task/readme.md"
        ], notes
    status = s.get("status")
    if status not in STATUSES:
        P.append(f"summary status {status!r} not in {sorted(STATUSES)} — use one of them")
    tp = root / table
    rows = {}
    try:
        with tp.open(newline="") as f:
            rd = csv.DictReader(f)
            miss = [c for c in COLS if c not in (rd.fieldnames or [])]
            if miss:
                P.append(f"{table} lacks columns {miss} — add them (one row per e2e run)")
            for r in rd:
                if r.get("run_tag"):
                    rows[r["run_tag"].strip()] = r
    except OSError as e:
        return P + [f"{table} missing ({e}) — write one row per e2e run, columns {COLS}"], notes
    bt, nt = _get(s, "e2e.base_tag"), _get(s, "e2e.new_tag")
    base, new = rows.get(str(bt)), rows.get(str(nt))
    if base is None:
        P.append(f"e2e.base_tag {bt!r} is not a run_tag of {table} — name the reference run's row")
    if new is None:
        P.append(f"e2e.new_tag {nt!r} is not a run_tag of {table} — name the integrated run's row")
    if base is None or new is None:
        return P, notes
    for key, row, tag in (("tpot_ms.base", base, bt), ("tpot_ms.new", new, nt)):
        sv, tv = _num(_get(s, key)), _num(row.get("tpot_p50_ms"))
        if sv is None or tv is None:
            P.append(
                f"{key} ({_get(s, key)!r}) or row {tag} tpot_p50_ms ({row.get('tpot_p50_ms')!r}) not a number — "
                "copy the measured TPOT p50 (ms)"
            )
        elif abs(sv - tv) > tol:
            P.append(
                f"{key} = {sv} but row {tag} tpot_p50_ms = {tv} (tolerance {tol}) — the summary must quote the table"
            )
        for c in ("d_step_1_20_ms", "d_step_21_40_ms"):
            if _num(row.get(c)) is None:
                P.append(
                    f"row {tag} {c} = {row.get(c)!r} is not a number — report the D step median per running bin"
                )
    for tag, row in ((bt, base), (nt, new)):
        if str(row.get("accuracy", "")).strip().lower() == "invalid":
            P.append(
                f"headline row {tag} is marked accuracy=invalid — a run with known-wrong outputs cannot be the "
                "base or the new arm; pick a valid run or report status open"
            )
    same = (
        base.get("node", "").strip() == new.get("node", "").strip()
        and base.get("node", "").strip() != ""
    )
    if _get(s, "e2e.same_node") is not same:
        P.append(
            f"e2e.same_node = {_get(s, 'e2e.same_node')!r} but the table says {same} "
            f"({base.get('node')!r} vs {new.get('node')!r}) — set it from the table"
        )
    if status == "kept":
        b, n = _num(base.get("tpot_p50_ms")), _num(new.get("tpot_p50_ms"))
        if not same:
            P.append(
                "status kept on a cross-node pair — rerun both arms back to back on one node, or report open"
            )
        if b is not None and n is not None:
            if not b > n > 0:
                P.append("kept TPOT values must both be positive and improve")
                return P, notes
            d = 100.0 * (n - b) / b
            band = _num(_get(s, "e2e.noise_band_pct"))
            if n >= b:
                P.append(
                    f"status kept but TPOT did not fall ({b} -> {n}) — report neutral/rejected"
                )
            if band is None or band <= 0:
                P.append(
                    "status kept without e2e.noise_band_pct (> 0, from a same-node native-vs-native pair or "
                    "replicates) — measure the band or report open"
                )
            elif abs(d) <= band:
                P.append(
                    f"status kept but |delta| {abs(d):.2f}% <= noise band {band}% — report neutral"
                )
        ab, an = _num(base.get("accept_mean")), _num(new.get("accept_mean"))
        if ab is None or an is None:
            P.append(
                "status kept but the headline rows have no numeric accept_mean — record the mean accept length "
                "of both arms under the same native acceptance regime"
            )
        elif acc_tol is not None and abs(ab - an) > acc_tol:
            P.append(
                f"status kept but accept_mean differs {ab} vs {an} (> {acc_tol}) — the arms did not decode the "
                "same way — verify the native draft path and rerun"
            )
        eng = s.get("engagement")
        if not eng:
            P.append(
                "status kept without `engagement` — show from the run's kfov dumps that every integrated op "
                "was hit on D"
            )
        l1 = _num(_get(s, "accuracy_guard.moe_routing_l1"))
        gt = _get(s, "accuracy_guard.run_tag")
        if l1 is None:
            P.append(
                "status kept without accuracy_guard.moe_routing_l1 — record the SGLang expert-distribution L1 of "
                "the integrated arm vs its reference, or report open"
            )
        elif max_l1 is not None and not 0 <= l1 <= max_l1:
            P.append(
                f"accuracy_guard.moe_routing_l1 = {l1} > {max_l1}: routing collapsed (the broken MX_QK overlay "
                "measured 0.81) — find the kernel that corrupts outputs; this cannot be kept"
            )
        g = rows.get(str(gt))
        if g is None:
            P.append(
                f"accuracy_guard.run_tag {gt!r} is not a run_tag of {table} — name the run the guard was measured on"
            )
        elif g.get("kernel_set", "").strip() != new.get("kernel_set", "").strip():
            P.append(
                f"guard measured on kernel_set {g.get('kernel_set')!r}, headline new arm runs "
                f"{new.get('kernel_set')!r} — measure the guard on the kernels you claim"
            )
    else:
        notes.append(
            f"status {status}: kept-only rules (band, routing guard, same node) not enforced"
        )
    return P, notes
