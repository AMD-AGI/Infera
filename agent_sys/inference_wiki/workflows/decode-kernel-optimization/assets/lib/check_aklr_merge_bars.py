#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validator body: an aklr_pr_record's merge-bar claims agree with its own measurements.

Contract (agent_sys validator/phase.py): cwd holds inputs.json, args.json, materials.json; this body always writes
verdict.json {id: bool} and validator_report.txt ("what is wrong — how to fix it"). Standard library only.

Rules, each stated in advance (args: kernel_bar = 1.05, e2e_min_gain_pct = 2.0):
  1. items/result/summary.json has a non-empty `prs` list; each PR has number, state (OPEN|MERGED|CLOSED), head;
     a MERGED PR has merged_at.
  2. items/result/speedup_table.csv has columns pr, op, schema, workloads, measured, min, max, n_ge_1p05; every
     row's pr is a summary PR, and every PR whose kernel_bar claim is not `not_measured` has >= 1 row.
  3. Every row is self-consistent: 0 <= n_ge_1p05 <= measured <= workloads; max < kernel_bar => n_ge_1p05 == 0;
     min >= kernel_bar => n_ge_1p05 == measured.
  4. kernel_bar.claim in {met, not_met, not_measured}; `met` only if every row of that PR has measured > 0 and
     n_ge_1p05 >= 1 (AKLR: each kernel file needs >= 1 workload >= 1.05); stated min/max equal the rows' (abs 1e-3).
  5. e2e_bar.claim in {met, not_met, not_measured, not_required}; `met` needs numeric off_ms > on_ms > 0, a
     non-empty off_disable (the AKLR_DISABLE ids of the off arm), same_node == true, and
     (off_ms - on_ms) / off_ms * 100 >= e2e_min_gain_pct, with any stated gain_pct within 0.05 of that.
  6. No patch/diff under items/ adds a schema line with "accuracy", "speedup" or "microseconds" (AKLR: measured
     fields are written by CI only; a hand-written one is `perf_edited`).
"""

import csv
import json
import math
import re
from pathlib import Path

MEASURED_LINE = re.compile(r'^\+\s*"(accuracy|speedup|microseconds)"\s*:')
STATES = {"OPEN", "MERGED", "CLOSED"}


def _f(x):
    if isinstance(x, bool):
        return None
    try:
        value = float(x)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError, OverflowError):
        return None


def check(content: Path, args: dict) -> list[str]:
    P = []
    bar = float(args.get("kernel_bar", 1.05))
    e2e_min = float(args.get("e2e_min_gain_pct", 2.0))
    res = content / "items" / "result"
    try:
        summary = json.loads((res / "summary.json").read_text())
    except Exception as e:  # noqa: BLE001
        return [
            f"items/result/summary.json unreadable ({e}) — follow qualify_aklr_contribution.task/readme.md"
        ]
    prs = summary.get("prs")
    if not isinstance(prs, list) or not prs:
        return ["summary.prs is missing or empty — list every PR you opened, one object each"]
    try:
        with (res / "speedup_table.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
    except Exception as e:  # noqa: BLE001
        return [
            f"items/result/speedup_table.csv unreadable ({e}) — export measured schemas using the columns "
            "in qualify_aklr_contribution.task/readme.md"
        ]
    need = {"pr", "op", "schema", "workloads", "measured", "min", "max", "n_ge_1p05"}
    if not rows or not need <= set(rows[0]):
        return [f"speedup_table.csv needs columns {sorted(need)} and >= 1 row from aklr validate"]
    by_pr = {}
    numbers = set()
    for pr in prs:
        n = pr.get("number")
        if type(n) is not int or n <= 0 or str(n) in numbers:
            P.append(f"PR {n}: use distinct positive integer PR numbers")
        numbers.add(str(n))
        if pr.get("state") not in STATES or not pr.get("head"):
            P.append(
                f"PR {n}: state must be one of {sorted(STATES)} and head set — copy them from `gh pr view`"
            )
        if pr.get("state") == "MERGED" and not pr.get("merged_at"):
            P.append(f"PR {n}: MERGED without merged_at — copy mergedAt from `gh pr view`")
    for i, r in enumerate(rows, 2):
        if r["pr"] not in numbers:
            P.append(
                f"speedup_table.csv line {i}: pr {r['pr']!r} is not in summary.prs — map each op to its PR"
            )
            continue
        try:
            w, m, k = (int(r[c]) for c in ("workloads", "measured", "n_ge_1p05"))
        except (TypeError, ValueError):
            P.append(f"speedup_table.csv line {i}: counts must be integers")
            continue
        lo, hi = _f(r["min"]), _f(r["max"])
        if m and (lo is None or hi is None or not 0 < lo <= hi):
            P.append(f"speedup_table.csv line {i}: measured rows require finite 0 < min <= max")
        if not (0 <= k <= m <= w):
            P.append(
                f"speedup_table.csv line {i} ({r['schema']}): needs 0 <= n_ge_1p05 <= measured <= workloads, "
                f"got {k}/{m}/{w} — regenerate from the measured schemas, do not edit by hand"
            )
        if m and hi is not None and hi < bar and k != 0:
            P.append(
                f"line {i} ({r['schema']}): max {hi} < {bar} but n_ge_1p05 = {k} — the row contradicts itself"
            )
        if m and lo is not None and lo >= bar and k != m:
            P.append(
                f"line {i} ({r['schema']}): min {lo} >= {bar} but n_ge_1p05 = {k} != measured {m}"
            )
        by_pr.setdefault(r["pr"], []).append((m, k, lo, hi))
    for pr in prs:
        n = str(pr.get("number"))
        kb = pr.get("kernel_bar") or {}
        claim = kb.get("claim")
        if claim not in ("met", "not_met", "not_measured"):
            P.append(f"PR {n}: kernel_bar.claim must be met|not_met|not_measured, got {claim!r}")
            continue
        rs = by_pr.get(n, [])
        if claim != "not_measured" and not rs:
            P.append(
                f"PR {n}: kernel_bar claims {claim!r} but speedup_table.csv has no row for it — add its schemas' "
                "measured rows or claim not_measured"
            )
            continue
        if claim == "met" and not all(m > 0 and k >= 1 for m, k, _, _ in rs):
            P.append(
                f"PR {n}: kernel_bar claims met but a kernel file has no workload >= {bar} (or none measured) — "
                "AKLR needs >= 1 per file; claim not_met or improve that kernel"
            )
        if kb.get("min") is not None or kb.get("max") is not None:
            lows = [lo for m, _, lo, _ in rs if m and lo is not None]
            highs = [hi for m, _, _, hi in rs if m and hi is not None]
            lo, hi = _f(kb.get("min")), _f(kb.get("max"))
            if not lows or not highs:
                P.append(
                    f"PR {n}: no measured min/max in speedup_table.csv — omit both "
                    "kernel_bar bounds or add measured rows"
                )
            elif lo is None or hi is None:
                P.append(f"PR {n}: kernel_bar min/max must be finite numbers")
            elif abs(lo - min(lows)) > 1e-3 or abs(hi - max(highs)) > 1e-3:
                P.append(
                    f"PR {n}: kernel_bar min/max {kb.get('min')}/{kb.get('max')} differ from the table "
                    f"{min(lows)}/{max(highs)} — recompute from speedup_table.csv"
                )
        eb = pr.get("e2e_bar") or {}
        ec = eb.get("claim")
        if ec not in ("met", "not_met", "not_measured", "not_required"):
            P.append(
                f"PR {n}: e2e_bar.claim must be met|not_met|not_measured|not_required, got {ec!r}"
            )
        elif ec == "met":
            off, on = _f(eb.get("off_ms")), _f(eb.get("on_ms"))
            if off is None or on is None or not (off > on > 0):
                P.append(
                    f"PR {n}: e2e_bar met needs off_ms > on_ms > 0 (latency) — give both arms' numbers"
                )
                continue
            gain = (off - on) / off * 100
            if not eb.get("off_disable") or eb.get("same_node") is not True:
                P.append(
                    f"PR {n}: e2e_bar met needs off_disable (the AKLR_DISABLE ids) and same_node: true — the "
                    "off arm must be this PR's ops off on the same server setup"
                )
            if gain < e2e_min:
                P.append(
                    f"PR {n}: e2e gain {gain:.2f}% < {e2e_min}% — claim not_met, AKLR's bar is {e2e_min}%"
                )
            if eb.get("gain_pct") is not None:
                claim_pct = _f(eb["gain_pct"])
                if claim_pct is None or abs(claim_pct - gain) > 0.05:
                    P.append(f"PR {n}: stated gain_pct {eb['gain_pct']} != recomputed {gain:.2f}")
    for f in sorted(content.joinpath("items").rglob("*")):
        if f.is_file() and f.suffix in (".patch", ".diff"):
            for j, line in enumerate(f.read_text(errors="replace").splitlines(), 1):
                if MEASURED_LINE.match(line):
                    P.append(
                        f"{f.relative_to(content)} line {j} adds a measured field ({line.strip()[:60]}) — "
                        "AKLR reports it as perf_edited; commit unmeasured schemas, deploy measured ones via "
                        "AKLR_MEASURED_DIR"
                    )
                    break
    return P
