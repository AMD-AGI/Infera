"""Rules of the operator-workset cross-check (bench vs served profile). Shared by make_cross_check.py and the
validator check_workset_cross_check; every bound comes from cross_check.json's `tolerance` (defaults below) and is
stated before the comparison. Stdlib only.

A. Coverage: the compared families hold >= 90 % of the served kernel ms per step (sum of families / stated total).
B. Step total: |bench - served| / served kernel ms per step <= tolerance.step_rel (0.05). No explanation admitted:
   totals that disagree mean the bench point is not the served point.
C. Per family with share >= min_share (0.05) in EITHER source:
   C1 op set: the other source's share >= min_share - share_hysteresis (0.01), and
   C2 time: |bench - served| / served <= family_rel (0.10);
   a family that fails C1 or C2 passes only with `explained` naming the mechanism AND the measurement (>= 40 chars).
   Secondary rows (e.g. tool2 per-op rows) are held to C2 the same way.
D. Rows (exact-size dispatch): for every workset op, rows == {factor x b : b in served graph buckets that some
   per-rank batch B in a bin snaps up to}; factor == rows_per_request x dp_ranks for DP-max ops (MoE, collectives:
   global rows = DP ranks x max-over-ranks rows) and == rows_per_request otherwise. Missing rows fall back to the
   original kernel; extra rows are workloads the server never runs.
E. Shapes: every workset GEMM "NxK" appears in the served shapes and its M values are a subset of the served M values.
F. Bin coverage: the comparison above holds at ONE matched graph bucket (`matched_graph_bucket`). Every target bin in
   rows.bins must appear in `bin_coverage`: the bin whose snapped buckets contain the matched bucket is `matched`;
   every other bin is `open` with a `reason` (>= 40 chars: what was not measured there and what the bench tools say).
   Verdict: `fail` if any problem; else `pass` if every bin is matched, `partial` if some bins are open (the gate
   then vouches only for the matched bins; say so wherever the verdict is quoted).
Numbers are taken from cross_check.json as written by make_cross_check.py; the rules do not re-open the cited tables.
"""

DEFAULT_TOL = {"family_rel": 0.10, "min_share": 0.05, "share_hysteresis": 0.01, "step_rel": 0.05}


def _snap(b, buckets):
    for x in sorted(buckets):
        if x >= b:
            return x
    return None


def evaluate(cc):
    P, table = [], []
    tol = dict(DEFAULT_TOL)
    tol.update(cc.get("tolerance", {}))
    fams = cc.get("families") or []
    if not fams:
        return ["no families compared — list per-family ms of both sources (make_cross_check.py)"], table
    s_tot = sum(float(f.get("served_ms", 0)) for f in fams)
    b_tot = sum(float(f.get("bench_ms", 0)) for f in fams)
    stated = float(cc.get("served", {}).get("kernel_ms_per_step", 0) or 0)
    if stated <= 0 or s_tot <= 0:
        return ["served.kernel_ms_per_step missing or zero — state the served kernel ms per step"], table
    if s_tot / stated < 0.9:
        P.append(f"A: compared families hold {s_tot / stated:.2f} of the served step (< 0.90) — add the missing families")
    rel_step = (b_tot - s_tot) / s_tot  # signed for display; the bar is on |rel_step|
    table.append(f"| step total | {s_tot:.3f} | {b_tot:.3f} | 1.000 | 1.000 | {rel_step:+.3f} | B <= {tol['step_rel']} | "
                 f"{'ok' if abs(rel_step) <= tol['step_rel'] else 'FAIL'} |")
    if abs(rel_step) > tol["step_rel"]:
        P.append(f"B: step total bench {b_tot:.3f} vs served {s_tot:.3f} ms ({rel_step:+.1%}) beyond {tol['step_rel']:.0%} "
                 "— the bench point is not the served point; match graph bucket, context and routing, then re-run")

    def explained(f):
        return len(str(f.get("explained", "")).strip()) >= 40

    for f in fams:
        sm, bm = float(f.get("served_ms", 0)), float(f.get("bench_ms", 0))
        ss, bs = sm / s_tot, (bm / b_tot if b_tot else 0.0)
        checked = ss >= tol["min_share"] or bs >= tol["min_share"]
        rel = (bm - sm) / sm if sm > 0 else float("inf")
        res = "-"
        if checked:
            bad = []
            if min(ss, bs) < tol["min_share"] - tol["share_hysteresis"]:
                bad.append("C1 op set")
            if abs(rel) > tol["family_rel"]:
                bad.append("C2 time")
            if bad and not explained(f):
                P.append(f"{'/'.join(bad)}: family {f.get('family')} served {sm:.3f} ms ({ss:.1%}) vs bench {bm:.3f} ms "
                         f"({bs:.1%}), rel {rel:+.1%} beyond the bar — explain it with the mechanism and the measurement "
                         "that shows it, or fix the bench inputs (routing, bucket, context) and re-run")
                res = "FAIL"
            else:
                res = "explained" if bad else "ok"
        table.append(f"| {f.get('family')} | {sm:.3f} | {bm:.3f} | {ss:.3f} | {bs:.3f} | {rel:+.3f} | "
                     f"{'C1+C2' if checked else 'share < min'} | {res} |")
    for s in cc.get("secondary") or []:
        sm, bm = float(s.get("served_ms", 0)), float(s.get("bench_ms", 0))
        rel = (bm - sm) / sm if sm > 0 else float("inf")
        ok = abs(rel) <= tol["family_rel"]
        res = "ok" if ok else ("explained" if explained(s) else "FAIL")
        if res == "FAIL":
            P.append(f"C2 secondary: {s.get('label')} {bm:.3f} ms vs served {s.get('family')} {sm:.3f} ms ({rel:+.1%}) — "
                     "explain or fix the bench inputs")
        table.append(f"| {s.get('label')} | {sm:.3f} | {bm:.3f} | - | - | {rel:+.3f} | C2 | {res} |")

    rows = cc.get("rows") or {}
    wr = rows.get("workset_rows") or {}
    if not wr:
        P.append("D: rows.workset_rows missing — list each op's exact row counts (exact-size dispatch)")
    else:
        buckets = rows.get("served_graph_buckets") or []
        bins = rows.get("bins") or {}
        rpr, dp = int(rows.get("rows_per_request", 0)), int(rows.get("dp_ranks", 1))
        if not buckets or not bins or rpr <= 0 or not str(rows.get("dp_rule", "")).strip():
            P.append("D: rows needs served_graph_buckets, bins, rows_per_request, dp_ranks and dp_rule (from code)")
        else:
            want_b = set()
            for lo, hi in bins.values():
                for b in range(int(lo), int(hi) + 1):
                    x = _snap(b, buckets)
                    if x is None:
                        P.append(f"D: per-rank batch {b} exceeds every served graph bucket — eager path, not covered")
                        break
                    want_b.add(x)
            for op, d in wr.items():
                fac = int(d.get("factor", 0))
                exp_fac = rpr * dp if d.get("dp_max") else rpr
                if fac != exp_fac:
                    P.append(f"D: {op} factor {fac} != {exp_fac} ({'DP-max: rows_per_request x dp_ranks' if d.get('dp_max') else 'per-rank: rows_per_request'})")
                want = {fac * b for b in want_b}
                have = set(int(x) for x in d.get("rows", []))
                miss, extra = sorted(want - have), sorted(have - want)
                if miss:
                    P.append(f"D: {op} lacks served row counts {miss} — exact-size dispatch falls back there; add them")
                if extra:
                    P.append(f"D: {op} has row counts {extra} the server never runs in the bins — remove or justify")
                table.append(f"| rows {op} (x{fac}) | {len(want)} served | {len(have)} workset | - | - | - | D | "
                             f"{'ok' if not miss and not extra and fac == exp_fac else 'FAIL'} |")
    sh = cc.get("shapes") or {}
    served, ws = sh.get("served") or {}, sh.get("workset") or {}
    for nk, ms in ws.items():
        if nk not in served:
            P.append(f"E: workset GEMM {nk} not among the served shapes — wrong weight shape or a path the server does not run")
            res = "FAIL"
        else:
            miss = sorted(set(int(m) for m in ms) - set(int(m) for m in served[nk]))
            res = "ok" if not miss else "FAIL"
            if miss:
                P.append(f"E: workset GEMM {nk} M values {miss} never served")
        table.append(f"| shape {nk} | {len(served.get(nk, []))} M served | {len(ms)} M workset | - | - | - | E | {res} |")
    _bin_coverage(cc, P, table)
    return P, table


def _bin_coverage(cc, P, table):
    rows = cc.get("rows") or {}
    bins, buckets = rows.get("bins") or {}, rows.get("served_graph_buckets") or []
    cov = cc.get("bin_coverage") or {}
    mb = cc.get("matched_graph_bucket")
    if not bins or not buckets:
        return  # D already reports the missing row rule
    if not isinstance(mb, int) or mb not in buckets:
        P.append(f"F: matched_graph_bucket {mb!r} is not a served graph bucket — state the bucket both sides ran at")
        return
    for name, (lo, hi) in bins.items():
        snapped = {_snap(b, buckets) for b in range(int(lo), int(hi) + 1)}
        want = "matched" if mb in snapped else "open"
        c = cov.get(name) or {}
        st = c.get("status")
        if st != want:
            P.append(f"F: bin {name} ({lo}-{hi}) bin_coverage.status {st!r}, expected {want!r} for matched bucket {mb} — "
                     + ("a bin is matched only by a served/bench pair at one of its buckets; add one or mark it open"
                        if want == "open" else "record it as matched"))
        elif want == "open" and len(str(c.get("reason", "")).strip()) < 40:
            P.append(f"F: bin {name} is open without a reason — say what was not measured there and what the tools show")
        table.append(f"| bin {name} ({lo}-{hi}) | - | - | - | - | - | F | {st or 'missing'} |")


def verdict_of(cc, problems):
    """fail if any problem; pass if every target bin is matched; partial if some are open (stated reasons)."""
    if problems:
        return "fail"
    cov = cc.get("bin_coverage") or {}
    return "pass" if cov and all(c.get("status") == "matched" for c in cov.values()) else "partial"
