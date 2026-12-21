#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validator body: the calibprof_server_profile evidence is complete and agrees with its summary.

Contract (agent_sys validator/phase.py): cwd holds inputs.json, args.json, materials.json; this body always writes
verdict.json {id: bool} and validator_report.txt ("what is wrong — how to fix it"). Standard library only.

Checks, each decided by a rule stated here in advance:
  1. items/result/table.json parses as a list of per-rank records (calib_table.py output).
  2. The supported physical scheduler topology and the table and summary agree on distinct processes.
     When TP labels are recorded, every TP index appears once per independent DP replica.
     Legacy windows without TP labels establish process coverage.
  3. Each process has a matching sidecar identity and one SHA-256 entry in items/result/traces.sha256.
     Its sidecar records valid in-window events. The derived duration and VERIFY count agree with
     the sidecar count, table and summary.
  4. items/result/smoke/validate-window.json has verdict PASS and summary.smoke_window_pass == 1.
  5. Recomputed from the table: per-rank (unattributed_ms + other_ms) / VERIFY kernel ms, its worst value, the
     causality total and the minimum VERIFY step count equal the summary's (abs 1e-6), and none breaks the
     gates: worst <= args.max_unassigned_frac (0.05), causality == 0, every rank >= configured CALIB_STEPS.
     All window dispatches have kernel symbols and the summary is final.
"""

import json
import math
import re
import sys
import traceback
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calibprof_profile.task/kit/analysis"))
from calib_topology import read_topology  # noqa: E402


def _load(name, default):
    try:
        return json.loads(Path(name).read_text())
    except Exception:  # noqa: BLE001
        return default


def capture_window(sidecar: dict) -> tuple[float, int]:
    start = sidecar.get("window_start_ns")
    end = sidecar.get("window_end_ns")
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ValueError("has no closed capture window")
    if sidecar.get("clock") != "CLOCK_BOOTTIME":
        raise ValueError("capture timestamps must use CLOCK_BOOTTIME")
    steps = sidecar.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("contains no recorded forward events")

    intervals = set()
    verify_count = 0
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ValueError(f"forward event {index} is not an object")
        t0, t1 = step.get("t0"), step.get("t1")
        if type(t0) is not int or type(t1) is not int or not start <= t0 < t1 <= end:
            raise ValueError(f"forward event {index} must lie inside the capture window")
        if (t0, t1) in intervals:
            raise ValueError(f"forward event {index} repeats a recorded interval")
        intervals.add((t0, t1))
        mode, draft = step.get("mode"), step.get("draft")
        if not isinstance(mode, str) or not mode or not isinstance(draft, bool):
            raise ValueError(f"forward event {index} requires its mode and draft flag")
        stage = "DRAFT" if draft else ("VERIFY" if mode == "TARGET_VERIFY" else mode)
        if step.get("stage") != stage:
            raise ValueError(f"forward event {index} has a stage inconsistent with its mode")
        verify_count += stage == "VERIFY"

    if type(sidecar.get("n_verify")) is not int or sidecar["n_verify"] != verify_count:
        raise ValueError("VERIFY count does not match the recorded forward events")
    return (end - start) / 1e6, verify_count


def same_window(duration, expected: float) -> bool:
    return type(duration) in (int, float) and math.isclose(
        duration, expected, rel_tol=0, abs_tol=1e-6
    )


def check(content: Path, args: dict) -> list[str]:
    P = []
    res = content / "items" / "result"
    try:
        summary = json.loads((res / "summary.json").read_text())
    except Exception as e:  # noqa: BLE001
        return [
            f"items/result/summary.json unreadable ({e}) — write it with kit/analysis/calib_summary.py"
        ]
    try:
        table = json.loads((res / "table.json").read_text())
        if not isinstance(table, list) or not all(isinstance(row, dict) for row in table):
            raise ValueError("expected a list of per-process records")
    except Exception as e:  # noqa: BLE001
        return [
            f"items/result/table.json missing or not a list ({e}) — copy calib_table.py's <out>.json"
        ]
    cfg_name = summary.get("config")
    if not isinstance(cfg_name, str) or not cfg_name or Path(cfg_name).name != cfg_name:
        return ["summary.config must name a server config file under items/kit/config/"]
    cfg_path = content / "items" / "kit" / "config" / cfg_name
    try:
        cfg = json.loads(cfg_path.read_text())
    except Exception as e:  # noqa: BLE001
        return [
            f"server config {cfg_path.relative_to(content)} unreadable ({e}) — put the config the window ran "
            "with into items/kit/config/ and name it in summary.config (calib_summary.py --config)"
        ]
    try:
        topology = read_topology(cfg)
    except ValueError as exc:
        return [f"unsupported calibrated capture topology: {exc}"]
    tp_size, dp_size = topology
    expected = topology.worker_count
    want_steps = int(cfg.get("env", {}).get("CALIB_STEPS", 20))
    pids = [r.get("pid") for r in table]
    if any(type(pid) is not int or pid <= 0 for pid in pids):
        return ["table.json requires a positive integer PID for each measured process"]
    if len(set(pids)) != len(pids):
        return [
            "table.json repeats a PID. Record a distinct process window for each expected worker"
        ]
    tp_ranks = [r.get("tp_rank") for r in table]
    if any(rank is not None for rank in tp_ranks):
        rank_counts = Counter(rank for rank in tp_ranks if type(rank) is int)
        if (
            sum(rank_counts.values()) != len(tp_ranks)
            or len(rank_counts) != tp_size
            or any(
                not 0 <= rank < tp_size or count != dp_size for rank, count in rank_counts.items()
            )
        ):
            P.append("table.json TP ranks must cover each configured TP index once per DP replica")
    if len(table) != expected:
        P.append(
            f"table has {len(table)} ranks, the config ({cfg_name}) runs {expected} — a rank did not close its "
            "window or its trace is missing; re-run the window, do not drop ranks"
        )
    summary_pids = summary.get("rank_pids")
    if (
        summary.get("expected_ranks") != expected
        or summary.get("ranks") != len(table)
        or not isinstance(summary_pids, list)
        or any(type(pid) is not int for pid in summary_pids)
        or sorted(summary_pids) != sorted(pids)
    ):
        P.append(
            "summary.expected_ranks/ranks/rank_pids disagree with table.json and the config — regenerate "
            "summary.json from this table with calib_summary.py"
        )
    summary_ranks = summary.get("per_rank")
    summary_by_pid = {}
    if (
        not isinstance(summary_ranks, list)
        or len(summary_ranks) != len(pids)
        or any(
            not isinstance(row, dict)
            or type(row.get("pid")) is not int
            or (row.get("tp_rank") is not None and type(row["tp_rank"]) is not int)
            for row in summary_ranks
        )
        or {row["pid"]: row.get("tp_rank") for row in summary_ranks} != dict(zip(pids, tp_ranks))
    ):
        P.append("summary.per_rank identities disagree with table.json")
    else:
        summary_by_pid = {row["pid"]: row for row in summary_ranks}
    manifest = res / "traces.sha256"
    shas = manifest.read_text() if manifest.is_file() else ""
    trace_pids = Counter(
        map(
            int,
            re.findall(r"^[0-9a-f]{64}[ \t]+\*?(?:[^\n]*/)?trace-([1-9][0-9]*)\.json$", shas, re.M),
        )
    )
    for row in table:
        pid = row["pid"]
        sp = res / "steps" / f"steps-{pid}.json"
        try:
            sd = json.loads(sp.read_text())
            if not isinstance(sd, dict):
                raise ValueError("expected a steps object")
            sidecar_tp_rank = sd.get("tp_rank")
            if (
                type(sd.get("pid")) is not int
                or sd["pid"] != pid
                or (sidecar_tp_rank is not None and type(sidecar_tp_rank) is not int)
                or sidecar_tp_rank != row.get("tp_rank")
            ):
                raise ValueError("process or TP rank does not match table.json")
            duration, verify_count = capture_window(sd)
            table_count = row.get("stages", {}).get("VERIFY", {}).get("steps")
            if type(table_count) is not int or table_count != verify_count:
                P.append(
                    f"{sp.relative_to(content)} recorded VERIFY count does not match table.json"
                )
            if not same_window(row.get("window_ms"), duration):
                P.append(
                    f"{sp.relative_to(content)} recorded window duration does not match table.json"
                )
            if pid in summary_by_pid:
                entry = summary_by_pid[pid]
                if (
                    type(entry.get("verify_steps")) is not int
                    or entry["verify_steps"] != verify_count
                    or not same_window(entry.get("window_ms"), duration)
                ):
                    P.append(
                        f"{sp.relative_to(content)} recorded window or VERIFY count does not match summary.per_rank"
                    )
        except (OSError, ValueError) as exc:
            P.append(f"{sp.relative_to(content)}: {exc}")
        if trace_pids[pid] != 1:
            P.append(f"items/result/traces.sha256 requires one SHA-256 entry for trace-{pid}.json")
    try:
        smoke = json.loads((res / "smoke" / "validate-window.json").read_text())
        if smoke.get("verdict") != "PASS":
            P.append(
                "smoke/validate-window.json verdict is not PASS — RUNPLAN S1: fix before profiling the server"
            )
    except Exception:  # noqa: BLE001
        P.append(
            "items/result/smoke/validate-window.json missing — copy the smoke output (validate_probe.py)"
        )
    if summary.get("smoke_window_pass") != 1:
        P.append("summary.smoke_window_pass is not 1")
    symbol_counts = [row.get("missing_symbol_in_window") for row in table]
    if any(type(count) is not int or count < 0 for count in symbol_counts):
        P.append("table requires non-negative per-process missing-symbol counts")
    else:
        missing_symbols = sum(symbol_counts)
        reported_symbols = summary.get("missing_symbol_total")
        if type(reported_symbols) is not int or reported_symbols != missing_symbols:
            P.append("summary.missing_symbol_total disagrees with table.json")
        if missing_symbols:
            P.append(f"table has {missing_symbols} window dispatches without kernel symbols")
    if summary.get("provisional") is not False:
        P.append("summary.provisional must be false")
    worst, viol, min_steps = 0.0, 0, None
    for r in table:
        v = r.get("stages", {}).get("VERIFY", {})
        verify_ms = v.get("kernel_ms_per_step", 0.0) * v.get("steps", 0)
        if "unattributed_ms" not in r:
            P.append(
                f"rank {r.get('pid')} has no unattributed_ms — regenerate the table with the current calib_table.py"
            )
            continue
        frac = (
            (r["unattributed_ms"] + r.get("other_ms", 0.0)) / verify_ms
            if verify_ms > 0
            else float("inf")
        )
        worst = max(worst, frac)
        viol += int(r.get("causality_violations", 0))
        min_steps = v.get("steps", 0) if min_steps is None else min(min_steps, v.get("steps", 0))
    lim = float(args.get("max_unassigned_frac", 0.05))
    if abs(worst - float(summary.get("worst_unattributed_or_other_frac", -1))) > 1e-6:
        P.append(
            f"summary worst_unattributed_or_other_frac {summary.get('worst_unattributed_or_other_frac')} != "
            f"{worst:.6f} recomputed from table.json (durations) — regenerate summary.json"
        )
    if worst > lim:
        P.append(
            f"unattributed + outside-forward time is {worst:.3f} of VERIFY kernel time on the worst rank "
            f"(> {lim}, RUNPLAN S3) — the per-phase table is provisional; find the unassigned dispatches"
        )
    if viol != summary.get("causality_violations_total") or viol > 0:
        P.append(
            f"causality violations recomputed {viol} (summary {summary.get('causality_violations_total')}) — "
            "must be 0 and agree; GPU start before its launch call means the timestamps are not usable"
        )
    if (min_steps or 0) < want_steps or summary.get("min_verify_steps") != min_steps:
        P.append(
            f"min VERIFY steps {min_steps} (summary {summary.get('min_verify_steps')}) vs configured "
            f"CALIB_STEPS {want_steps} — a window closed early (time cap?); re-run"
        )
    return P


def main():
    ids = _load("inputs.json", [])
    args = _load("args.json", {})
    materials = _load("materials.json", {})
    verdict, report = {}, []
    for hid in ids:
        try:
            staged = materials.get(hid)
            if not staged or not Path(staged).is_dir():
                verdict[hid] = False
                report.append(f"{hid}: REFUSED\n  PROBLEM: no staged content")
                continue
            problems = check(Path(staged), args)
            verdict[hid] = not problems
            report.append(f"{hid}: {'passed' if not problems else 'REFUSED'}")
            if not problems:
                report.append(
                    "  Evidence: distinct process coverage verified. TP label coverage is verified when recorded."
                )
            report += [f"  PROBLEM: {p}" for p in problems]
        except Exception:  # noqa: BLE001 — a verdict must always be written
            verdict[hid] = False
            report.append(f"{hid}: DID NOT RUN (validator crashed)\n" + traceback.format_exc())
    Path("validator_report.txt").write_text("\n".join(report) + "\n")
    Path("verdict.json").write_text(json.dumps(verdict, indent=2))
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
