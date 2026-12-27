#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""check_agentx_baseline_evidence: the numbers in summary.json are recomputed from the evidence the handoff ships.

Validator contract (agent_sys): cwd is a fresh zone with inputs.json (handoff ids), args.json, materials.json
(id -> content dir). Always writes verdict.json {id: bool}; reasons go to validator_report.txt as
"what is wrong -- how to fix it".

For every handoff:
  1. items/result/summary.json parses and names `headline_run` and a `runs` list; each run has `id` and `dir`
     (relative to the content dir) holding an InferenceX `inferencex_result.json`.
  2. Per run: tok/s/GPU (request_metrics.throughput.per_gpu.total_tput_tps) and TPOT p50 (request_metrics.latency.tpot.p50,
     in ms) recomputed from that file match the run's `tok_s_gpu` / `tpot_ms_p50` within `tolerance_pct` (default 0.5 %).
     The headline run must also match summary `headline.tok_s_gpu` / `headline.tpot_ms_p50`.
  3. Headline run: from `<dir>/d0_decode_batch.log.gz` (the D "Decode batch" lines) in the AgentX profiling window
     (from `<dir>/timeline.csv.gz` if present, else from `<dir>/client.log`), D #running-req per DP rank p50 and p90
     recomputed equal summary `d_running_per_rank.p50` / `.p90` within `running_abs_tol` (default 1 request), and the
     recomputed p90 is below `max_d_running_p90` (default 40: the user's medium-concurrency rule, D running/rank < 40).
  4. Headline run: the median decode step of the 21-40 running bin (step = running * accept_len / gen_throughput * 1000)
     recomputed in the client-log window or the timeline window matches summary `decode_step_ms.bin_21_40_median` within
     `step_tolerance_pct` (default 1 %); the 1-20 bin median `decode_step_ms.bin_1_20_median` likewise; and both bins
     (1-20 and 21-40) hold at least `min_bin_lines` (default 500) D lines in that window.
  5. Noise: `noise.runs` lists at least `noise.replicates` run ids, each present in `runs`, each with the headline run's
     image (summary `image`), the first being the headline run; `noise.tok_s_gpu_delta_pct` and
     `noise.tpot_p50_delta_pct` (second listed run vs the first) equal the values recomputed from the two
     inferencex_result.json files within `delta_abs_tol_pp` percentage points (default 0.05).
Standard library only.
"""

import csv
import datetime as dt
import gzip
import json
import re
import statistics as st

BATCH = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (DP\d+)?.*?\] (Prefill|Decode) batch,(.*)")
CLIENT_START = re.compile(
    r"(\d\d:\d\d:\d\d\.\d+) NOTICE\s+Phase profiling \(profiling\) started.*?target: ([\d.]+)s"
)


def opener(p):
    return (
        gzip.open(p, "rt", errors="replace")
        if str(p).endswith(".gz")
        else open(p, errors="replace")
    )


def q(a, p):
    a = sorted(a)
    return a[min(len(a) - 1, int(p * len(a)))] if a else float("nan")


def get(d, key):
    for part in key.split("."):
        if not isinstance(d, dict) or part not in d:
            return None
        d = d[part]
    return d


def decode_lines(path):
    out = []
    with opener(path) as f:
        for line in f:
            m = BATCH.match(line)
            if not m or m.group(3) != "Decode":
                continue
            kv = {}
            for part in m.group(4).split(","):
                if ":" in part:
                    a, b = part.rsplit(":", 1)
                    try:
                        kv[a.strip()] = float(b)
                    except ValueError:
                        pass
            out.append((dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"), kv))
    return out


def windows(run_dir, day):
    w = {}
    tl = run_dir / "timeline.csv.gz"
    if tl.exists():
        s, e = [], []
        with opener(tl) as f:
            for r in csv.DictReader(f):
                if r.get("phase") == "profiling":
                    s.append(int(r["request_start_ns"]))
                    e.append(int(r["request_end_ns"]))
        if s:
            w["timeline"] = (
                dt.datetime.fromtimestamp(min(s) / 1e9, dt.timezone.utc).replace(tzinfo=None),
                dt.datetime.fromtimestamp(max(e) / 1e9, dt.timezone.utc).replace(tzinfo=None),
            )
    cl = run_dir / "client.log"
    if cl.exists():
        m = CLIENT_START.search(cl.read_text(errors="replace"))
        if m:
            a = dt.datetime.combine(day, dt.datetime.strptime(m.group(1)[:8], "%H:%M:%S").time())
            w["client"] = (a, a + dt.timedelta(seconds=float(m.group(2))))
    return w


def step_bin_median(D, lo, hi):
    v = [
        1000.0 * k["#running-req"] * k.get("accept len", 0) / k["gen throughput (token/s)"]
        for _, k in D
        if lo <= k.get("#running-req", 0) <= hi and k.get("gen throughput (token/s)", 0) > 0
    ]
    return st.median(v) if v else None


def close(a, b, pct):
    return a is not None and b is not None and b != 0 and abs(a / b - 1) * 100 <= pct


def judge(content, args, problems, notes):
    tol = float(args.get("tolerance_pct", 0.5))
    rtol = float(args.get("running_abs_tol", 1))
    stol = float(args.get("step_tolerance_pct", 1.0))
    pmax = float(args.get("max_d_running_p90", 40))
    minbin = int(args.get("min_bin_lines", 500))
    dtol = float(args.get("delta_abs_tol_pp", 0.05))
    recomputed = {}
    sp = content / "items/result/summary.json"
    try:
        s = json.loads(sp.read_text())
    except Exception as e:  # noqa: BLE001
        problems.append(
            f"items/result/summary.json does not parse ({e}) -- supply the baseline JSON described in run_agentx_baseline.task/readme.md"
        )
        return
    runs = s.get("runs")
    head = s.get("headline_run")
    if not isinstance(runs, list) or not runs or not head:
        problems.append(
            "summary.json lacks `headline_run` or a non-empty `runs` list -- list every run with id and dir"
        )
        return
    byid = {r.get("id"): r for r in runs if isinstance(r, dict)}
    if head not in byid:
        problems.append(
            f"headline_run '{head}' is not an id in `runs` -- add it to `runs` with its dir"
        )
        return
    for r in runs:
        rid, rdir = r.get("id"), r.get("dir")
        if not rid or not rdir:
            problems.append(
                f"run entry {r} lacks id or dir -- give each run its id and items/result/<run> dir"
            )
            continue
        res = content / rdir / "inferencex_result.json"
        try:
            m = json.loads(res.read_text())["request_metrics"]
            tok = float(m["throughput"]["per_gpu"]["total_tput_tps"])
            tpot = float(m["latency"]["tpot"]["p50"]) * 1e3
        except Exception as e:  # noqa: BLE001
            problems.append(
                f"run {rid}: {rdir}/inferencex_result.json unreadable ({e}) -- copy the client's result verbatim"
            )
            continue
        recomputed[rid] = (tok, tpot)
        for key, val in (("tok_s_gpu", tok), ("tpot_ms_p50", tpot)):
            claimed = r.get(key)
            if not isinstance(claimed, (int, float)) or not close(float(claimed), val, tol):
                problems.append(
                    f"run {rid}: {key} {claimed} vs {val:.3f} recomputed from inferencex_result.json "
                    f"(tolerance {tol}%) -- copy the number from the result file"
                )
        if rid == head:
            for key, val in (("headline.tok_s_gpu", tok), ("headline.tpot_ms_p50", tpot)):
                claimed = get(s, key)
                if not isinstance(claimed, (int, float)) or not close(float(claimed), val, tol):
                    problems.append(
                        f"{key} {claimed} vs {val:.3f} recomputed (tolerance {tol}%) -- fix summary.json"
                    )
    check_noise(s, byid, head, recomputed, dtol, problems, notes)
    rd = content / byid[head]["dir"]
    dl = rd / "d0_decode_batch.log.gz"
    if not dl.exists():
        problems.append(
            f"{byid[head]['dir']}/d0_decode_batch.log.gz missing -- ship the D 'Decode batch' lines of the headline run"
        )
        return
    B = decode_lines(dl)
    if not B:
        problems.append(
            "no 'Decode batch' lines in the headline run's d0_decode_batch.log.gz -- extract them from the D server.log"
        )
        return
    W = windows(rd, B[0][0].date())
    if not W:
        problems.append(
            "headline run has neither timeline.csv.gz nor a client.log with 'Phase profiling ... started' -- ship one"
        )
        return
    wname = "timeline" if "timeline" in W else "client"
    a, b = W[wname]
    r = [k.get("#running-req", 0) for t, k in B if a <= t <= b]
    if not r:
        problems.append(
            f"no Decode lines inside the {wname} window {a}..{b} -- check the extract covers the bench"
        )
        return
    p50, p90 = q(r, 0.5), q(r, 0.9)
    notes.append(
        f"recomputed D running/rank ({wname} window, {len(r)} lines): p50 {p50:.0f} p90 {p90:.0f}"
    )
    for key, val in (("d_running_per_rank.p50", p50), ("d_running_per_rank.p90", p90)):
        claimed = get(s, key)
        if not isinstance(claimed, (int, float)) or abs(float(claimed) - val) > rtol:
            problems.append(
                f"{key} {claimed} vs {val:.0f} recomputed in the {wname} window -- report the measured value"
            )
    if not p90 < pmax:
        problems.append(
            f"D running/rank p90 {p90:.0f} is not below {pmax:.0f}: this is not the medium-concurrency operating "
            "point the task asks for -- lower the concurrency and re-run"
        )
    counts = {
        n: (
            bin_count([(t, k) for t, k in B if w[0] <= t <= w[1]], 1, 20),
            bin_count([(t, k) for t, k in B if w[0] <= t <= w[1]], 21, 40),
        )
        for n, w in W.items()
    }
    notes.append(
        "D lines per bin (1-20, 21-40): "
        + ", ".join(f"{n} {c[0]}/{c[1]}" for n, c in counts.items())
    )
    if not any(min(c) >= minbin for c in counts.values()):
        problems.append(
            f"bins 1-20 and 21-40 do not both hold >= {minbin} D lines in any window {counts} -- the point "
            "does not cover the user's medium bins; pick a concurrency that populates both, or run longer"
        )
    for lo, hi, key in (
        (1, 20, "decode_step_ms.bin_1_20_median"),
        (21, 40, "decode_step_ms.bin_21_40_median"),
    ):
        claimed = get(s, key)
        got = {
            n: step_bin_median([(t, k) for t, k in B if w[0] <= t <= w[1]], lo, hi)
            for n, w in W.items()
        }
        notes.append(
            f"recomputed decode step {lo}-{hi} median: "
            + ", ".join(f"{n} {v:.2f}" for n, v in got.items() if v)
        )
        if not isinstance(claimed, (int, float)) or not any(
            close(float(claimed), v, stol) for v in got.values() if v
        ):
            problems.append(
                f"{key} {claimed} matches no recomputed value {got} within {stol}% -- "
                "recompute it with step = running * accept_len / gen_throughput in the stated window"
            )


def bin_count(D, lo, hi):
    return sum(1 for _, k in D if lo <= k.get("#running-req", 0) <= hi)


def check_noise(s, byid, head, recomputed, dtol, problems, notes):
    n = s.get("noise") if isinstance(s.get("noise"), dict) else {}
    want, nr = n.get("replicates"), n.get("runs")
    if type(want) is not int or want < 2 or not isinstance(nr, list) or len(set(nr)) != len(nr):
        problems.append(
            "noise requires at least two replicates and a list of distinct measured run IDs"
        )
        return
    img = s.get("image")
    good = [rid for rid in nr if rid in byid and img and byid[rid].get("image") == img]
    notes.append(
        f"noise: {len(good)} of {len(nr)} listed runs are in `runs` with the headline image; replicates claimed {want}"
    )
    if len(good) < want or len(good) != len(nr):
        problems.append(
            f"noise.replicates {want} but only {good} of noise.runs {nr} are runs[] entries with the headline "
            f"image {img} -- count only real repeats of the headline config"
        )
    if not nr or nr[0] != head:
        problems.append(
            f"noise.runs {nr} does not start with the headline run {head} -- list the headline first"
        )
    if len(nr) < 2 or nr[0] not in recomputed or nr[1] not in recomputed:
        return
    (t0, p0), (t1, p1) = recomputed[nr[0]], recomputed[nr[1]]
    for key, val in (
        ("noise.tok_s_gpu_delta_pct", (t1 / t0 - 1) * 100),
        ("noise.tpot_p50_delta_pct", (p1 / p0 - 1) * 100),
    ):
        claimed = get(s, key)
        notes.append(f"recomputed {key} {val:+.3f}")
        if not isinstance(claimed, (int, float)) or abs(float(claimed) - val) > dtol:
            problems.append(
                f"{key} {claimed} vs {val:+.3f} recomputed ({nr[1]} vs {nr[0]}, tolerance {dtol} pp) -- "
                "report the measured spread"
            )
