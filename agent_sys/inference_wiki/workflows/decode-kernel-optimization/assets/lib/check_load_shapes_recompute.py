#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validator body: the decode load-shape numbers are recomputed from the shipped log extracts and agree.

Contract (agent_sys validator/phase.py): cwd holds inputs.json, args.json, materials.json; this body always writes
verdict.json {id: bool} and validator_report.txt ("what is wrong — how to fix it"). Standard library only. It does NOT
run the producer's script: it re-derives the decisive numbers with its own code from the two extracts whose formats
the task readme fixes.

Inputs it reads (content-relative):
  items/result/inputs/d_decode_lines.log.gz   D engine "Decode batch" lines verbatim (+ "Capture ... CUDA graph" lines)
  items/result/inputs/client_requests.csv.gz  header start_ns,end_ns,ttft_ms,isl,osl,phase[,...]; one row per request
  items/result/summary.json, items/result/workset_params.json

Checks, each decided by a rule stated here in advance:
  1. Both extracts exist and parse; >= args.min_profiling_requests profiling rows; >= args.min_steady_lines D lines in
     the steady window.
  2. ISL and OSL caps: nearest-rank quantile q = summary.caps.quantile over profiling rows equals summary.caps.isl_cap /
     osl_cap within relative args.cap_rel_tol (0.01), and q == args.cap_quantile (0.9, the user's "capped at P90").
  3. Steady per-bin share of #running-req: profiling window = [min start, max end] of profiling rows (UTC seconds),
     steady window = summary.steady_window_s, bins = summary.bins (closed right: lo < B <= hi, plus "> last"). Each
     recomputed share equals summary.running_per_rank.steady.share[bin] within abs args.share_tol (0.02).
     3b. The steady window must exclude ramp-up and drain: steady_window_s[0] >= args.min_ramp_exclude_s (60) and
     steady_window_s[1] <= D - args.min_drain_exclude_s (1), where D = max end - min start of the profiling rows,
     recomputed here (not read from the summary). This catches "steady" = the whole profiling phase; WHERE the ramp
     ends inside the run is the producer's judgement based on running_windows.csv.
  4. Graph: the bs list of the last "Capture target verify CUDA graph end. bs=[...]" line equals
     summary.graph.captured_bs, and num_tokens_per_req of the target/draft "begin" lines equal
     summary.graph.verify_num_tokens_per_req / draft_num_tokens_per_req.
  5. workset_params.json: verify/draft tokens per req equal the graph's; every bin's graph_bs is in the captured list and
     covers each captured bucket inside the bin; verify_rows[i] == verify_tokens_per_req * graph_bs[i] (draft likewise);
     L_cap == round(caps.isl_cap).
"""

import csv
import datetime as dt
import gzip
import io
import json
import math
import re
from pathlib import Path

DEC = re.compile(
    r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) DP\d+[^\]]*\] Decode batch, #running-req: (\d+)"
)
CAPEND = re.compile(r"Capture target verify CUDA graph end\. bs=\[([\d, ]+)\]")
CAPBEG = re.compile(r"Capture (target|draft) verify CUDA graph begin\..*?num_tokens_per_req=(\d+)")
DEFAULTS = {
    "cap_quantile": 0.9,
    "cap_rel_tol": 0.01,
    "share_tol": 0.02,
    "min_profiling_requests": 100,
    "min_steady_lines": 100,
    "min_ramp_exclude_s": 60.0,
    "min_drain_exclude_s": 1.0,
}
FLOAT_ARGS = (
    "cap_quantile",
    "cap_rel_tol",
    "share_tol",
    "min_ramp_exclude_s",
    "min_drain_exclude_s",
)


def nq(a, p):
    a = sorted(a)
    return a[min(len(a) - 1, int(p * len(a)))]


def get(d, dotted):
    for k in dotted.split("."):
        d = d[k]
    return d


def check(content: Path, args: dict) -> list:
    P = []
    a = dict(DEFAULTS)
    for k, v in (args or {}).items():
        a[k] = float(v) if k in FLOAT_ARGS else int(float(v))
    res = content / "items" / "result"
    try:
        s = json.loads((res / "summary.json").read_text())
        wp = json.loads((res / "workset_params.json").read_text())
    except Exception as e:  # noqa: BLE001
        return [
            f"items/result/summary.json or workset_params.json unreadable ({e}) — write both with load_shapes.py "
            "analyze and copy analysis.json to summary.json (derive_decode_load_shapes.task/readme.md)"
        ]
    # 1. extracts
    reqs = []
    try:
        with io.TextIOWrapper(gzip.open(res / "inputs" / "client_requests.csv.gz", "rb")) as f:
            for r in csv.DictReader(f):
                if r.get("phase") == "profiling":
                    reqs.append(
                        (
                            int(r["start_ns"]) / 1e9,
                            int(r["end_ns"]) / 1e9,
                            float(r["isl"]),
                            float(r["osl"]),
                        )
                    )
    except Exception as e:  # noqa: BLE001
        return [
            f"items/result/inputs/client_requests.csv.gz missing or malformed ({e}) — ship the extract written by "
            "`load_shapes.py extract` (header start_ns,end_ns,ttft_ms,isl,osl,phase)"
        ]
    lines, beg, bs = [], {}, None
    try:
        with io.TextIOWrapper(
            gzip.open(res / "inputs" / "d_decode_lines.log.gz", "rb"), errors="replace"
        ) as f:
            for line in f:
                m = DEC.match(line)
                if m:
                    lines.append(
                        (dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"), int(m.group(2)))
                    )
                    continue
                c = CAPEND.search(line)
                if c:
                    bs = [int(v) for v in c.group(1).split(",")]
                c = CAPBEG.search(line)
                if c:
                    beg[c.group(1)] = int(c.group(2))
    except Exception as e:  # noqa: BLE001
        return [
            f"items/result/inputs/d_decode_lines.log.gz missing or unreadable ({e}) — ship the D-log extract written "
            "by `load_shapes.py extract` (verbatim Decode-batch and graph-capture lines)"
        ]
    if len(reqs) < a["min_profiling_requests"]:
        P.append(
            f"only {len(reqs)} profiling requests in the client extract (< {a['min_profiling_requests']}) — extract "
            "from the full aiperf profile_export.jsonl of the run"
        )
        return P
    if any(not all(math.isfinite(value) for value in row) or min(row[2:]) < 0 for row in reqs):
        return ["client extract contains invalid numeric observations"]
    # 2. caps
    try:
        qv = float(get(s, "caps.quantile"))
        if abs(qv - a["cap_quantile"]) > 1e-9:
            P.append(
                f"summary caps.quantile is {qv}, the task bar is P{a['cap_quantile'] * 100:.0f} — re-run analyze with "
                f"--isl-cap-q {a['cap_quantile']}"
            )
        for name, idx in (("isl_cap", 2), ("osl_cap", 3)):
            want = nq([r[idx] for r in reqs], qv)
            got = float(get(s, "caps." + name))
            if abs(got - want) > a["cap_rel_tol"] * max(1.0, abs(want)):
                P.append(
                    f"caps.{name} = {got} but the nearest-rank q{qv} over {len(reqs)} profiling rows is {want} — "
                    "regenerate summary.json from the shipped extract"
                )
    except Exception as e:  # noqa: BLE001
        P.append(f"summary.caps incomplete ({e}) — needs caps.quantile, caps.isl_cap, caps.osl_cap")
    # 3. steady bin shares
    try:
        t0 = min(r[0] for r in reqs)
        wa = dt.datetime.fromtimestamp(t0, dt.timezone.utc).replace(tzinfo=None)
        lo_s, hi_s = (float(v) for v in s["steady_window_s"])
        dur = max(r[1] for r in reqs) - t0
        if lo_s < a["min_ramp_exclude_s"] or hi_s > dur - a["min_drain_exclude_s"]:
            P.append(
                f"steady_window_s {lo_s}-{hi_s} s does not exclude ramp-up and drain of the {dur:.1f} s profiling "
                f"phase (needs start >= {a['min_ramp_exclude_s']:.0f} s and end <= {dur - a['min_drain_exclude_s']:.1f} s)"
                " — choose --steady-from-s and --steady-to-s from running_windows.csv and re-run analyze"
            )
        sa, sb = wa + dt.timedelta(seconds=lo_s), wa + dt.timedelta(seconds=hi_s)
        S = [b for t, b in lines if sa <= t < sb]
        if len(S) < a["min_steady_lines"]:
            P.append(
                f"{len(S)} D lines in the steady window {lo_s}-{hi_s} s (< {a['min_steady_lines']}) — check the window "
                "(UTC log timestamps vs client epoch) or the D-log extract"
            )
        else:
            edges = [int(v) for v in s["bins"]]
            share = get(s, "running_per_rank.steady.share")
            want = {
                f"{lo}-{hi}": sum(1 for b in S if lo < b <= hi) / len(S)
                for lo, hi in zip(edges[:-1], edges[1:])
            }
            want[f">{edges[-1]}"] = sum(1 for b in S if b > edges[-1]) / len(S)
            for k, v in want.items():
                if k not in share or abs(float(share[k]) - v) > a["share_tol"]:
                    P.append(
                        f"steady share of bin {k}: summary {share.get(k)} vs recomputed {v:.3f} from {len(S)} D lines "
                        f"(tol {a['share_tol']}) — regenerate from the shipped D-log extract"
                    )
    except Exception as e:  # noqa: BLE001
        P.append(
            f"steady bin shares not checkable ({e}) — summary needs steady_window_s, bins, "
            "running_per_rank.steady.share"
        )
    # 4. graph
    try:
        g = s["graph"]
        if bs is None:
            P.append(
                "no 'Capture target verify CUDA graph end. bs=[...]' line in the D-log extract — extract it too"
            )
        elif list(map(int, g["captured_bs"])) != bs:
            P.append(
                "summary graph.captured_bs differs from the bs list in the D log — copy it from the log"
            )
        if beg.get("target") != int(g["verify_num_tokens_per_req"]) or beg.get("draft") != int(
            g["draft_num_tokens_per_req"]
        ):
            P.append(
                f"graph tokens per req {g.get('verify_num_tokens_per_req')}/{g.get('draft_num_tokens_per_req')} vs log "
                f"{beg.get('target')}/{beg.get('draft')} — read num_tokens_per_req from the capture lines"
            )
    except Exception as e:  # noqa: BLE001
        P.append(
            f"summary.graph incomplete ({e}) — needs captured_bs, verify_num_tokens_per_req, draft_num_tokens_per_req"
        )
    # 5. workset params
    try:
        vw, dw = int(wp["verify_tokens_per_req"]), int(wp["draft_tokens_per_req"])
        if bs is not None and (vw != beg.get("target") or dw != beg.get("draft")):
            P.append(
                "workset_params tokens per req differ from the D log capture lines — fix workset_params.json"
            )
        for b in wp["bins"]:
            lo, hi = int(b["B_range"][0]), int(b["B_range"][1])
            gb = [int(v) for v in b["graph_bs"]]
            if bs is not None:
                missing = [x for x in bs if lo <= x <= hi and x not in gb]
                foreign = [x for x in gb if x not in bs]
                if missing or foreign:
                    P.append(
                        f"bin {b['name']}: graph_bs misses captured buckets {missing} / holds uncaptured {foreign} — "
                        "list every captured bucket inside the bin (plus the pad bucket above it)"
                    )
            if [int(v) for v in b["verify_rows"]] != [vw * x for x in gb] or [
                int(v) for v in b["draft_rows"]
            ] != [dw * x for x in gb]:
                P.append(
                    f"bin {b['name']}: verify/draft rows are not tokens_per_req x graph_bs — recompute them"
                )
        if int(wp["L_cap"]) != round(float(get(s, "caps.isl_cap"))):
            P.append(
                f"workset_params L_cap {wp['L_cap']} != summary caps.isl_cap {get(s, 'caps.isl_cap')} — one cap, one value"
            )
    except Exception as e:  # noqa: BLE001
        P.append(
            f"workset_params.json incomplete ({e}) — needs verify/draft_tokens_per_req, bins[name,B_range,graph_bs,"
            "verify_rows,draft_rows], L_cap"
        )
    return P
