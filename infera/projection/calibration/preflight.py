"""preflight.py: InferaSim's read of a cell before any campaign starts. Run it as a CPU job (minutes to an hour of
CPU), never on a login node.

From the cell's baseline record, one rank's profiler trace of the served step, and the server's log:

1. the operating point (sequences per step from the trace, query tokens per sequence from the registry, mean KV
   span from the log) and the step's measured gaps (step wall time less its kernels' time);
2. InferaSim's kernel report of the cell, and from it the room tool's cell config (cell_config.py): each area's
   estimate and physical floor at the operating point;
3. the room tool (Arbor's packs/agentx/tools/inferasim_room.py --simulate): the calibration, each area's measured
   time against its estimate and floor, and the simulated throughput of today and each area at its estimate;
4. trust checks: simulated against measured throughput and prefix hit rate, and every floor under its measurement.
   A failed check marks the gains untrusted, and the page says to rank by measured room alone;
5. the ceiling (every lever at its bound);
6. every technique of techniques.yaml priced on the cell: its simulated and expected gain, and its ceiling (its area
   alone at the physical floor; for admission, the metric with the queue waits removed, from the bench's requests);
7. facts from the server log: untuned GEMM shapes, graph capture sizes against the step's rows, pool sizes and use;
8. preflight.json and a knowledge page (preflight.md) for the campaign.

    python3 preflight.py --record R.json --trace T.trace.json.gz --server-log server.log --model muse_spark \\
        --out DIR [--bench bench_output.json] [--parallel 8]
"""

from __future__ import annotations

import argparse
import collections
import copy
import gzip
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cell_config  # noqa: E402

INFERASIM = os.environ.get("INFERASIM_ROOT", str(HERE.parents[2]))
PYTHON = os.environ.get("INFERASIM_PYTHON", sys.executable)
ROCM_LIBS = os.environ.get("INFERASIM_ROCM_LIBS", "")
ROOM_TOOL = os.environ.get("ROOM_TOOL", str(HERE / "room.py"))
STEP = re.compile(r"step\[(\w+) bs=(\d+)(?: toks=(\d+))?\]")
STEP_KV = re.compile(r"\bg_sk=(\d+)")
DECODE_LINE = re.compile(r"Decode batch, #running-req: (\d+), #(?:full )?token: (\d+)")
FULL_USAGE = re.compile(r"(?:full )?token usage: ([\d.]+)")
UNTUNED = re.compile(r"M:(\d+), N:(\d+), K:(\d+).*not found tuned")
CAPTURE = re.compile(r"Capture (?:target verify |decode )?CUDA graph.*bs=\[([\d, ]+)\]")
TRUST_TPUT, TRUST_HIT = 0.05, 0.02


def flag(flags: str, name: str, default=None):
    m = re.search(rf"{re.escape(name)}[ =]+(\S+)", flags or "")
    return m.group(1) if m else default


def cpu_steps(ev: list, step: str) -> list:
    """``step`` steps annotated on the CPU only (an SGLang build whose verify step has no GPU range). A replayed
    graph's kernels carry the capture's correlation id, not the launch's, so the step's span on the GPU is found by
    time: from the first kernel after its first launch to the start of the next range annotated on the GPU (the
    step after it) or the next such CPU step, whichever is first."""
    import bisect

    ranges = sorted(
        (e["ts"], e["ts"] + e["dur"], int(m.group(2)))
        for e in ev
        if e.get("cat") == "user_annotation"
        and "dur" in e
        and (m := STEP.match(e.get("name", "")))
        and m.group(1) == step
    )
    if not ranges:
        return []
    launches = sorted(
        e["ts"]
        for e in ev
        if e.get("cat") in ("cuda_runtime", "hip_runtime") and "Launch" in e.get("name", "")
    )
    kstarts = sorted(e["ts"] for e in ev if e.get("cat") == "kernel")
    gpu_ann = sorted(e["ts"] for e in ev if e.get("cat") == "gpu_user_annotation")
    out = []
    for n, (c0, c1, bs) in enumerate(ranges):
        j = bisect.bisect_left(launches, c0)
        if j >= len(launches) or launches[j] > c1:
            continue
        k = bisect.bisect_left(kstarts, launches[j])
        if k >= len(kstarts):
            continue
        s = kstarts[k]
        a = bisect.bisect_right(gpu_ann, s)
        nxt = min(
            gpu_ann[a] if a < len(gpu_ann) else math.inf,
            ranges[n + 1][0] if n + 1 < len(ranges) else math.inf,
        )
        if nxt < math.inf:
            out.append((step, bs, s, nxt))
    return out


def trace_steps(trace: str, step: str) -> dict:
    """Median sequences, wall ms and GPU-busy ms (the union of its kernels' intervals) of the ``step`` steps, and of
    the prefill (EXTEND/MIXED) steps."""
    sys.path.insert(0, str(Path(ROOM_TOOL).parent))
    import room as inferasim_room  # its step_of reads SGLang's step ranges and vLLM's

    ev = json.load(gzip.open(trace))["traceEvents"]
    steps, kv = [], []
    for e in ev:
        m = inferasim_room.step_of(e.get("name", ""))
        if m and "dur" in e and e.get("cat") == "gpu_user_annotation":
            steps.append((m[0], m[1], e["ts"], e["ts"] + e["dur"]))
            if m[0] == step and m[1] and (g := STEP_KV.search(e["name"])):
                kv.append(int(g.group(1)) / m[1])
    if not any(k == step for k, *_ in steps):
        steps += cpu_steps(ev, step)
    kern = sorted((e["ts"], e["dur"]) for e in ev if e.get("cat") == "kernel")
    del ev
    starts = [k[0] for k in kern]
    import bisect

    per = collections.defaultdict(list)
    for kind, bs, t0, t1 in steps:
        i, busy, reach = bisect.bisect_left(starts, t0), 0.0, t0
        while i < len(kern) and kern[i][0] < t1:  # the union of kernel intervals: streams overlap
            s, e = max(kern[i][0], reach), min(kern[i][0] + kern[i][1], t1)
            if e > s:
                busy += e - s
                reach = e
            i += 1
        per["decode" if kind == step else "mixed" if kind in ("EXTEND", "MIXED") else kind].append(
            (bs, (t1 - t0) / 1000, busy / 1000)
        )
    out = {}
    for k, v in per.items():
        out[k] = {
            "steps": len(v),
            "seqs": statistics.median(b for b, _, _ in v),
            "wall_ms": statistics.median(w for _, w, _ in v),
            "kernel_ms": statistics.median(x for _, _, x in v),
        }
    if "decode" not in out:
        raise SystemExit(f"no step[{step} ...] annotations in {trace}")
    # Start to start of consecutive served steps, within one request's decode: what the engine spends a step
    # outside its range (a draft step of its own, kernels between steps, the scheduler) is period less wall.
    t0s = sorted(t0 for kind, _, t0, _ in steps if kind == step)
    periods = [(b - a) / 1000 for a, b in zip(t0s, t0s[1:]) if b - a < PERIOD_MAX_US]
    out["decode"]["period_ms"] = statistics.median(periods) if periods else None
    # SGLang's step range names the KV tokens it attends (g_sk): the context the profiled steps ran at.
    out["decode"]["mean_kv"] = int(statistics.median(kv)) if kv else None
    return out


PERIOD_MAX_US = (
    200_000  # consecutive served steps further apart than this are a gap between requests
)


def log_facts(server_log: str, rows: int) -> dict:
    text = Path(server_log).read_text(errors="replace")
    spans, usage = [], []
    for line in text.splitlines():
        m = DECODE_LINE.search(line)
        if m and int(m.group(1)) > 0:
            spans.append(int(m.group(2)) / int(m.group(1)))
            u = FULL_USAGE.search(line)
            if u:
                usage.append(float(u.group(1)))
    untuned = collections.Counter((int(n), int(k)) for _, n, k in UNTUNED.findall(text))
    untuned_m = collections.defaultdict(set)
    for m_, n, k in UNTUNED.findall(text):
        untuned_m[(int(n), int(k))].add(int(m_))
    cap = [list(map(int, re.findall(r"\d+", c))) for c in CAPTURE.findall(text)]
    return {
        "mean_kv_span": int(statistics.median(spans)) if spans else None,
        "full_usage_max": max(usage) if usage else None,
        "untuned_shapes": [
            {"n": n, "k": k, "lines": c, "m": sorted(untuned_m[(n, k)])[:40]}
            for (n, k), c in untuned.most_common(8)
        ],
        "graph_capture_max": max((max(c) for c in cap if c), default=None),
        "step_rows": rows,
        "retractions": len(re.findall(r"retract", text, re.I)),
    }


def sim_command(
    entry: dict, record: dict, out_tmpl: str, extra: str = "{extra}", cal: str = "{calibration}"
) -> str:
    h, lau = record["host"], record["launch"]
    flags = h.get("server_flags") or ""
    tp = int(h["tp"])
    ep = int(flag(flags, "--ep-size", 1) or 1)
    dcp = int(flag(flags, "--dcp-size") or flag(flags, "--decode-context-parallel-size") or 1)
    layout = (f"tp{tp}ep{ep}" if ep > 1 else f"tp{tp}") + (f"dcp{dcp}" if dcp > 1 else "")
    conc = int(lau["concurrency"])
    chunk = int(flag(flags, "--chunked-prefill-size", 16384))
    libs = {"LD_LIBRARY_PATH": ROCM_LIBS} if ROCM_LIBS else {}
    env = " ".join(
        f"{k}={shlex.quote(str(v))}" for k, v in (libs | (entry.get("env") or {})).items()
    )
    # A fixed-length workload (ISL/OSL) replays its own scenario; an AgentX cell replays its served hour of the corpus.
    if lau.get("isl") and lau.get("osl"):
        workload = ["--scenario", f"{int(lau['isl'])}/{int(lau['osl'])}"]
    else:
        workload = ["--scenario", f"trace:{entry['corpus']}", "--trace-duration-s", "3600"]
    args = [
        "--model",
        entry["preset"],
        "--mode",
        "simulate",
        "--gpu-arch",
        h.get("gpu_arch") or "mi355x",
        "--hbm-capacity-gb",
        str(h.get("hbm_gb") or 288),
        "--max-gpus",
        str(tp),
        "--kv-config",
        entry.get("kv_config") or "hbm",
        *workload,
        "--engine",
        entry["engine"],
        "--parallelism",
        layout,
        "--concurrency",
        str(conc),
        "--step-budget",
        str(chunk),
        "--jobs",
        "1",
    ]
    # The registry's precision wins; else the launch's own (pareto's default, fp8, is wrong for a bf16 checkpoint).
    precision = entry.get("precision") or h.get("precision")
    if precision:
        args += ["--precision", precision]
    if entry.get("spec"):
        args += ["--spec", entry["spec"]]
    tail = list(entry.get("sim_args") or [])
    cap = running_cap(flags)
    if cap:
        tail += ["--max-num-seqs", str(cap)]
    pythonpath = os.pathsep.join(p for p in (INFERASIM, os.environ.get("PYTHONPATH")) if p)
    return (
        f"cd {shlex.quote(INFERASIM)} && {env} PYTHONPATH={shlex.quote(pythonpath)} nice -n 19 {PYTHON} -m "
        f"infera.projection.core.projection.inference_projection.pareto {' '.join(map(shlex.quote, args))} "
        f"--out-dir {out_tmpl} -- {' '.join(map(shlex.quote, tail))} --kernel-calibration {cal} {extra} "
        f"> {out_tmpl}/run.log 2>&1"
    )


def running_cap(flags: str) -> int:
    """The server's running-request cap (SGLang ``--max-running-requests``, vLLM ``--max-num-seqs``), 0 when unset.
    At low concurrency an agentic session's subagents queue behind it: GLM-5.2 c1 at cap 1 waits 9.5 s at p90."""
    v = flag(flags, "--max-running-requests") or flag(flags, "--max-num-seqs")
    return int(v) if v and v.isdigit() else 0


def bench_requests(bench: str | None) -> dict | None:
    """The aggregate aiperf file's request metrics, beside ``bench_output.json``."""
    if not bench:
        return None
    try:
        b = json.loads(Path(bench).read_text())
        agg = Path(bench).parent / Path(b.get("agg_json_path") or "agg.json").name
        return json.loads(agg.read_text())["request_metrics"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def bench_ctx(bench: str | None) -> int | None:
    """Mean KV span at decode from the bench's request lengths (mean input plus half the mean output), for an
    engine whose log prints no span (vLLM)."""
    try:
        tok = bench_requests(bench)["tokens"]
        return int(tok["input"]["mean"] + 0.5 * ((tok.get("output") or {}).get("mean") or 0))
    except (KeyError, TypeError):
        return None


def host_per_token(bench: str | None, sim_ttft_p50_ms: float | None) -> float | None:
    """Host time per prompt token on the TTFT path (tokenizing the prompt sent as text, which no trace kernel
    shows): the measured TTFT p50 less the simulated, over the mean prompt. At a high prefix hit rate the median
    request's TTFT is mostly that time (0.8 s at 215k to 323k tokens against a simulated 0.1 to 0.2 s)."""
    try:
        m = bench_requests(bench)
        gap_ms = 1000.0 * float(m["latency"]["ttft"]["p50"]) - float(sim_ttft_p50_ms)
        mean_in = float(m["tokens"]["input"]["mean"])
    except (KeyError, TypeError, ValueError):
        return None
    return round(1000.0 * gap_ms / mean_in, 3) if gap_ms > 0 and mean_in > 0 else None


PREFILL_SCALE_RANGE = (0.1, 4.0)
PREFILL_FIT_STEPS = 6
PREFILL_FIT_TOLERANCE = 0.03


def fit_prefill_scale(
    entry: dict, record: dict, cal: dict, pool: str, out: Path, sim_ttft_p50_ms: float | None
) -> float | None:
    """The ``prefill_scale`` at which a fixed-length cell's simulated TTFT p50 meets the measured one.

    A decode-step profile fits the decode kernels' factors only; the prefill steps of a fixed-length run are a
    handful of large batches the factors misprice (Qwen3-8B: 16 prompts of 1024 tokens in 190 ms of kernels, priced at
    about twice that). TTFT p50 rises with the scale, so a bisection in log space converges in a few simulations.
    ``None`` for an AgentX cell (its TTFT is mostly host time, host_per_token), or without a measured TTFT."""
    target = (record.get("metrics") or {}).get("ttft_p50_ms")
    if not (record.get("launch") or {}).get("isl") or not target or not sim_ttft_p50_ms:
        return None
    if abs(sim_ttft_p50_ms / target - 1) <= PREFILL_FIT_TOLERANCE:
        return None

    def ttft(scale: float) -> float | None:
        d = out / f"prefill_fit_{scale:.3f}"
        d.mkdir(exist_ok=True)
        c = copy.deepcopy(cal)
        c.setdefault("steps", {})["prefill_scale"] = scale
        (d / "calibration.json").write_text(json.dumps(c, indent=1))
        run(
            sim_command(
                entry,
                record,
                str(d),
                extra=f"--bound expected {pool}",
                cal=str(d / "calibration.json"),
            )
        )
        return point(d).get("ttft_p50_ms")

    lo, hi = PREFILL_SCALE_RANGE
    best, best_err = None, math.inf
    for _ in range(PREFILL_FIT_STEPS):
        mid = math.sqrt(lo * hi)
        got = ttft(mid)
        if not got:
            return None
        err = got / target - 1
        if abs(err) < best_err:
            best, best_err = mid, abs(err)
        if abs(err) <= PREFILL_FIT_TOLERANCE:
            break
        lo, hi = (lo, mid) if err > 0 else (mid, hi)
    print(
        f"[preflight] prefill scale {best:.3f}: simulated TTFT p50 within {100 * best_err:.1f}% of the measured "
        f"{target:.0f} ms (was {sim_ttft_p50_ms:.0f} ms)"
    )
    return round(best, 3)


EXPORT = (
    Path("agentic_run") / "aiperf_artifacts" / "profile_export.jsonl"
)  # beside the bench's bench_output.json
# The simulated fields with a queue term, as the bench names them, and their percentile.
QUEUE_FIELDS = {
    "e2e_intvty_p90": ("e2e_norm_intvty_p90", 90),
    "e2e_intvty_p50": ("e2e_norm_intvty_p50", 50),
}
QUEUE_CHECK = (
    0.02  # the export's own metric against the bench's: past this no bound is taken from the export
)


def percentile(data: list[float], p: float) -> float:
    """The benchmark's percentile: linear between ranks (InferenceX results/agentic/common.py)."""
    s = sorted(data)
    k = (len(s) - 1) * (p / 100)
    f = int(k)
    return s[f] if f + 1 >= len(s) else s[f] + (k - f) * (s[f + 1] - s[f])


def queue_free(export, cap: int, field: str, bench: dict | None) -> dict | None:
    """The bound of raising the running-request cap: the cell's metric with every request's wait for a running slot
    taken out, from the baseline's per-request export. Computed from measured requests, not simulated, and
    optimistic: requests that run side by side share the GPUs, which this does not charge.

    A request waits while ``cap`` requests sent before it are unfinished (first come, first served): from its send
    time to the moment fewer than ``cap`` of them are. The metric is the benchmark's: output tokens over end-to-end
    time, as the percentile of seconds a token, inverted. None when the cell's metric has no queue term (throughput,
    inter-token latency), or there is no cap or no export; ``{"why": ...}`` when the export does not give the bench's
    own number within QUEUE_CHECK."""
    if field not in QUEUE_FIELDS or not cap or not export or not Path(export).is_file():
        return None
    name, p = QUEUE_FIELDS[field]
    reqs = []
    with open(export, errors="replace") as fh:
        for line in fh:
            try:
                o = json.loads(line)
            except ValueError:
                continue
            md, mt = o.get("metadata") or {}, o.get("metrics") or {}
            s, e = md.get("request_start_ns"), md.get("request_end_ns")
            if not (isinstance(s, int) and isinstance(e, int) and e > s):
                continue
            lat, osl = (
                (mt.get(k) or {}).get("value")
                for k in ("request_latency", "output_sequence_length")
            )
            scored = (
                not o.get("error")
                and md.get("benchmark_phase") in (None, "profiling")
                and isinstance(lat, (int, float))
                and isinstance(osl, (int, float))
                and lat > 0
                and osl > 0
            )
            reqs.append((s, e, float(lat) if scored else None, float(osl) if scored else None))
    reqs.sort(key=lambda r: r[0])
    as_is, free, waited, wait_ms = [], [], 0, 0.0
    for i, (s, _, lat, osl) in enumerate(reqs):
        if lat is None:  # a warmup or failed request holds a slot, and is not scored
            continue
        ahead = sorted(e2 for _, e2, _, _ in reqs[:i] if e2 > s)
        w = (ahead[len(ahead) - cap] - s) / 1e6 if len(ahead) >= cap else 0.0
        if not 0.0 < w < lat:  # a wait as long as the request is not this queue
            w = 0.0
        waited += w > 0
        wait_ms += w
        as_is.append(lat / 1000.0 / osl)
        free.append((lat - w) / 1000.0 / osl)
    if not as_is:
        return None
    base, stated = 1.0 / percentile(as_is, p), (bench or {}).get(name)
    if (
        not isinstance(stated, (int, float))
        or isinstance(stated, bool)
        or abs(base / stated - 1) > QUEUE_CHECK
    ):
        return {
            "why": f"the export gives {base:.1f} for the cell's metric and the bench {stated}: no bound from it"
        }
    no_queue = 1.0 / percentile(free, p)
    return {
        "cap": cap,
        "requests": len(as_is),
        "waited": int(waited),
        "wait_s": round(wait_ms / 1000.0, 1),
        "as_measured": round(base, 2),
        "no_queue": round(no_queue, 2),
        "gain_pct": round(100 * (no_queue / base - 1), 1),
    }


GRAPH_COMPLETE = 0.9  # kernel time over wall per step past which a graph trace shows its kernels
GAP_MIN_US = 100.0  # a measured cycle gap past the in-step one by less than this changes no step


def cycle_gap_us(decode: dict, sim_draft_ms: float | None) -> float | None:
    """The per-step gap a served step costs outside its own range: its period less its wall less the draft the
    simulation already charges, plus the in-step gap (wall less kernels). GLM-5.2 c1: a 24.6 ms cycle around a 16.6 ms
    verify, of which 3.5 ms is its draft step and 1.7 ms kernels between steps."""
    period = decode.get("period_ms")
    if not period:
        return None
    inside = max(0.0, decode["wall_ms"] - decode["kernel_ms"])
    return round(
        1000.0 * (max(0.0, period - decode["wall_ms"] - (sim_draft_ms or 0.0)) + inside), 1
    )


def point(d: Path) -> dict:
    try:
        p = json.loads((d / "pareto_points.json").read_text())["points"][0]
    except (OSError, ValueError, KeyError, IndexError):
        return {"error": f"no result; see {d}/run.log"}
    inv = lambda k: 1000.0 / p[k] if p.get(k) else None  # noqa: E731
    return {
        "tput_per_gpu": p.get("total_tput_per_gpu"),
        "prefix_hit_rate": p.get("prefix_hit_rate"),
        "p90_interactivity": inv("tpot_p90_ms"),
        "intvty_p50": inv("tpot_p50_ms"),
        "e2e_intvty_p90": inv("e2e_per_token_p90_ms"),
        "e2e_intvty_p50": inv("e2e_per_token_p50_ms"),
        "ttft_p50_ms": p.get("ttft_p50_ms"),
        "spec_draft_ms": p.get("spec_draft_ms"),
    }


# The record's primary metric (target.primary_metric_path): the simulated field it compares with, and its unit.
METRICS = {
    "metrics.tput_per_gpu": ("tput_per_gpu", "tok/s/GPU"),
    "metrics.total_tput_tps": ("tput_per_gpu", "tok/s/GPU"),  # compared per GPU: the sim's unit
    "metrics.intvty.p90": ("p90_interactivity", "tok/s a request, p90"),
    "metrics.intvty.p50": ("intvty_p50", "tok/s a request, p50"),
    "metrics.e2e_norm_intvty.p90": ("e2e_intvty_p90", "output tok/s over end-to-end time, p90"),
    "metrics.e2e_norm_intvty.p50": ("e2e_intvty_p50", "output tok/s over end-to-end time, p50"),
}


def primary(record: dict) -> tuple[str, str, str, float | None]:
    """``(path, simulated field, unit, measured value)`` of the cell's primary metric; throughput without one."""
    path = (record.get("target") or {}).get("primary_metric_path") or "metrics.tput_per_gpu"
    if path not in METRICS:
        path = "metrics.tput_per_gpu"
    v = record
    for k in ("metrics.tput_per_gpu" if METRICS[path][0] == "tput_per_gpu" else path).split("."):
        v = v.get(k) if isinstance(v, dict) else None
    return (path, *METRICS[path], float(v) if v is not None else None)


def run(cmd: str) -> None:
    subprocess.run(["bash", "-c", cmd], check=False)


def priced(cal: dict, cls: dict, tech: dict, measured_ms: float) -> dict:
    """``cal`` with ``tech`` applied to ``cls``'s factors, never under the floor."""
    out = copy.deepcopy(cal)
    floor_f = (cls.get("floor_ms") or 0) / cls["estimate_ms"] if cls["estimate_ms"] else 0
    for f in out["factors"]:
        if any(all(f.get(k) == v for k, v in t.items()) for t in cls["factors"]):
            if f.get("min_us"):  # launch-bound: the technique moves the per-call time
                f["min_us"] = (
                    0.0
                    if tech.get("to") == "estimate"
                    else round(f["min_us"] * float(tech["scale"]), 3)
                )
                continue
            new = (
                min(1.0, f["factor"])
                if tech.get("to") == "estimate"
                else f["factor"] * float(tech["scale"])
            )
            f["factor"] = round(max(new, floor_f), 3)
    return out


def at_floor(cal: dict, cls: dict) -> dict | None:
    """``cal`` with ``cls`` at its physical floor (its factors at floor over estimate, no per-call launch time) and
    every other area as calibrated: the most any technique on that area alone can give. None without a floor, or
    when the calibration has none of the area's factors."""
    if not cls.get("floor_ms") or not cls.get("estimate_ms"):
        return None
    out, floor_f, hit = copy.deepcopy(cal), cls["floor_ms"] / cls["estimate_ms"], False
    for f in out["factors"]:
        if any(all(f.get(k) == v for k, v in t.items()) for t in cls["factors"]):
            f["factor"], hit = round(min(f["factor"], floor_f), 4), True
            if f.get("min_us"):
                f["min_us"] = 0.0
    return out if hit else None


def lift_floors(results: dict, techs: list[dict], areas: list[str], key: str) -> None:
    """Each area's floor result (``results["floor_<area>"]``) on ``key``, no lower than any technique on that area
    simulates. The floor bounds them all, but the simulation is not monotonic to a few tenths of a percent (a faster
    step shifts which requests share a batch): Muse c16's small MoE ops simulated +1.5% at the floor and +1.8% at
    the estimate."""
    for area in areas:
        floor = results.get(f"floor_{area}") or {}
        if floor.get(key):
            floor[key] = max(
                [floor[key]]
                + [
                    r[key]
                    for t in techs
                    if t.get("area") == area and (r := results.get(t["id"]) or {}).get(key)
                ]
            )


# How each kind of technique is bounded, as the page and a direction's ``ceiling`` say it.
CEILING_FROM = {
    "floor": "area at its floor, simulated",
    "queue": "queue wait removed, computed",
    "accept": "every draft accepted, simulated",
    "bound": "its simulation is the bound",
    "lru": "LRU order, simulated",
}


def with_ceiling(t: dict, results: dict, today: float | None, key: str, queue: dict | None) -> dict:
    """``t`` (a ranked technique) with ``ceiling_gain_pct`` and ``ceiling_kind`` (a CEILING_FROM key): the most its
    lever can give on the cell's metric. Admission: the queue-free metric (queue_free). A technique whose
    simulation already is the bound (``bound: true``): that gain. Acceptance: every draft accepted. A kernel
    technique: its area alone at its floor. Neither key when the bound was not computed, or when it comes out under
    the technique's expected gain: campaigns measured more than the simulation gives (a reach above 1), so the
    simulation under-prices the lever here and is no bound on it."""

    def gain(job: str) -> float | None:
        v = (results.get(job) or {}).get(key)
        return round(100 * (v / today - 1), 1) if v and today else None

    if t.get("running_cap_scale"):
        g, kind = (queue or {}).get("gain_pct"), "queue"
    elif t.get("bound"):
        g, kind = t.get("simulated_gain_pct"), "bound"
    elif t.get("acceptance_scale"):
        g, kind = gain("ceil_acceptance"), "accept"
    else:
        g, kind = gain(f"floor_{t.get('area')}"), "floor"
    if g is None or g < (t.get("expected_gain_pct") or 0):
        return t
    return {**t, "ceiling_gain_pct": g, "ceiling_kind": kind}


LAUNCH_BOUND = (
    8.0  # measured over estimated: past this the area's calls cost their launch, not their bytes
)


def launch_bound(cal: dict, classes: list, measured: dict) -> tuple[dict, dict]:
    """``cal`` with each launch-bound area's factors at 1 and a per-call floor of its measured time per call, so
    the profile's small steps do not multiply a prefill's large calls; and those areas' per-call us."""
    out, bound = copy.deepcopy(cal), {}
    for cls in classes:
        m, est = measured.get(cls["name"], 0.0), cls["estimate_ms"]
        calls = sum(o.get("calls_per_step") or 0 for o in cls["ops"])
        if est <= 0 or calls <= 0 or m / est <= LAUNCH_BOUND:
            continue
        us = round(1000.0 * m / calls, 3)
        bound[cls["name"]] = us
        for f in out["factors"]:
            if any(all(f.get(k) == v for k, v in t.items()) for t in cls["factors"]):
                f["factor"], f["min_us"] = 1.0, us
    return out, bound


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--record", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--server-log", required=True)
    ap.add_argument(
        "--model", help="registry.yaml key; a model it does not name needs --preset and --engine"
    )
    ap.add_argument(
        "--preset", help="InferaSim model preset, for a model registry.yaml does not name"
    )
    ap.add_argument(
        "--engine", help="serving engine (sglang, vllm), for a model registry.yaml does not name"
    )
    ap.add_argument(
        "--bench", help="the baseline's bench_output.json, for the measured prefix hit rate"
    )
    ap.add_argument(
        "--requests",
        help="the bench's per-request export (profile_export.jsonl), for the admission "
        f"bound; default: {EXPORT} beside --bench",
    )
    ap.add_argument(
        "--graph-trace",
        help="the served (graph) launch's trace when --trace is an eager one: each step "
        "kind's wall time comes from it, its kernels from --trace",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--parallel", type=int, default=8)
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    record = json.loads(Path(a.record).read_text())
    import entry as registry_entry  # fills what the registry leaves out (spec, KV dtype) from the record

    entry = registry_entry.entry_for(
        a.model, record, yaml.safe_load((HERE / "registry.yaml").read_text()), a.preset, a.engine
    )
    a.model = a.model or a.preset
    if entry.get("status") == "generated":
        print(
            f"[preflight] {a.model} is not in registry.yaml: generated its entry from the preset and the launch"
        )
    elif entry.get("status") != "verified":
        print(
            f"[preflight] {a.model} is {entry.get('status')} in registry.yaml: the results are a first read"
        )
    measured = float(record["metrics"]["tput_per_gpu"])
    path, key, unit, measured_primary = primary(record)
    hit, b = None, None
    if a.bench:
        b = json.loads(Path(a.bench).read_text())
        hit = b.get("kv_cache_hit_rate") or (b.get("metrics") or {}).get("kv_cache_hit_rate")
    export = a.requests or (Path(a.bench).parent / EXPORT if a.bench else None)
    queue = queue_free(export, running_cap(record["host"].get("server_flags") or ""), key, b)
    if queue:
        print(f"[preflight] admission bound from {export}: {queue}")

    # 1. operating point and gaps
    if a.graph_trace:
        # A graph trace whose steps show their kernels calibrates as served: an eager launch runs a fused layer
        # kernel several times slower (Kimi K3's k3_mono 5x) and its collectives wait on the slowest rank.
        g = trace_steps(a.graph_trace, entry.get("step", "DECODE"))["decode"]
        if g["kernel_ms"] >= GRAPH_COMPLETE * g["wall_ms"]:
            print(
                f"[preflight] the graph trace shows its kernels ({g['kernel_ms']:.2f} of {g['wall_ms']:.2f} ms a "
                f"step): calibrating from it, not the eager trace"
            )
            a.trace, a.graph_trace = a.graph_trace, None
    if a.graph_trace:
        import collectives  # an eager capture's collectives wait for the slowest rank: the fastest rank's call

        fixed = out / "eager_fastest_collectives.trace.json.gz"
        if not fixed.exists():
            print(
                f"[preflight] collectives at the fastest rank's duration: "
                f"{collectives.fastest_rank_trace(a.trace, str(fixed))}"
            )
        a.trace = str(fixed)
    steps = trace_steps(a.trace, entry.get("step", "DECODE"))
    if a.graph_trace:
        served = trace_steps(a.graph_trace, entry.get("step", "DECODE"))
        for k in steps:
            if k in served:
                steps[k] = {
                    **steps[k],
                    "wall_ms": served[k]["wall_ms"],
                    "seqs": served[k]["seqs"],
                    "period_ms": served[k].get("period_ms"),
                }
    q = int(entry.get("q_per_seq", 1))
    seqs = int(round(steps["decode"]["seqs"]))
    facts = log_facts(a.server_log, seqs * q)
    ctx = facts["mean_kv_span"] or bench_ctx(a.bench) or 8192
    fixed_length = bool((record.get("launch") or {}).get("isl"))
    if fixed_length and steps["decode"].get("mean_kv"):
        # A fixed-length run's profile window sits in one part of each decode wave, so the log's whole-run median
        # is not the context the profiled kernels ran at; the factors must be fitted at the steps' own context.
        print(
            f"[preflight] context of the profiled steps: {steps['decode']['mean_kv']} (the log's median: {ctx})"
        )
        ctx = steps["decode"]["mean_kv"]
    gaps = {
        "decode_gap_us": round(
            max(0.0, steps["decode"]["wall_ms"] - steps["decode"]["kernel_ms"]) * 1000, 1
        )
    }
    if "mixed" in steps:
        gaps["mixed_gap_us"] = round(
            max(0.0, steps["mixed"]["wall_ms"] - steps["mixed"]["kernel_ms"]) * 1000, 1
        )
    print(
        f"[preflight] operating point: {seqs} sequences x {q} tokens, mean KV span {ctx}; gaps {gaps}"
    )

    # 2. kernel report -> cell config
    from_room = (
        subprocess.run([sys.executable, ROOM_TOOL, "--help"], capture_output=True).returncode == 0
    )
    if not from_room:
        raise SystemExit(f"room tool not runnable: {ROOM_TOOL}")
    ks = out / "kernel_report"
    ks.mkdir(exist_ok=True)
    empty = out / "calibration_empty.json"
    empty.write_text(
        json.dumps(
            {
                "schema": "inferasim.kernel_calibration",
                "version": 1,
                "factors": [],
                "extras": [],
                "steps": {},
            }
        )
    )
    pool = " ".join(_pool_args(a.server_log))
    if not (ks / "kernels.json").exists():
        run(
            sim_command(
                entry,
                record,
                str(ks),
                extra=f"--bound expected {pool} --des-kernel-shapes {ks}/kernels.json",
                cal=str(empty),
            )
        )
    areas = cell_config.build(json.loads((ks / "kernels.json").read_text()), seqs, q, ctx)
    cfg = cell_config.config(
        areas,
        entry.get("patterns", "sglang-rocm"),
        f"{a.model} {record['target']['key']}",
        entry.get("step", "DECODE"),
        f"{seqs} sequences x {q} tokens, mean KV span {ctx}",
        entry.get("pattern_overrides"),
        entry.get("fused"),
    )
    base = {
        "schema": "inferasim.kernel_calibration",
        "version": 1,
        "source": {
            "model": record["host"].get("model_path"),
            "trace": a.trace,
            "method": "preflight.py",
        },
        "factors": [],
        "extras": [{"op": "engine_fill", "share": 0.0, "kernels": ["unmodelled kernels"]}],
        "steps": gaps,
    }
    (out / "base_calibration.json").write_text(json.dumps(base, indent=1))
    cfg["base_calibration"] = "base_calibration.json"
    # The room tool fills {out}, {calibration} and {extra} with str.format: the corpus's {c} must survive it.
    cmd = sim_command(entry, record, "{out}", extra="--bound expected {extra}").replace(
        "{c}", "{{c}}"
    )
    cfg["simulate"] = {"parallel": a.parallel, "command": cmd}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))

    # 2b. the prefix cache against LRU at the server's pool
    pool_match = match_pool(entry, record, a, out, hit, key)

    # 3. room tool
    run(
        f"{shlex.quote(sys.executable)} {ROOM_TOOL} --config {out}/config.json --trace {shlex.quote(a.trace)} "
        f"--server-log {shlex.quote(a.server_log)} --out {out}/room --simulate > {out}/room.log 2>&1"
    )
    room = json.loads((out / "room" / "room.json").read_text())
    cal = json.loads((out / "room" / "calibration.json").read_text())
    sims = room.get("simulated") or {}
    cal, bound = launch_bound(
        cal, cfg["classes"], {r["name"]: r["measured_ms"] for r in room["areas"]}
    )
    if bound:
        print(f"[preflight] launch-bound at the operating point, priced per call: {bound}")
        d = out / "sim_today"
        d.mkdir(exist_ok=True)
        (d / "calibration.json").write_text(json.dumps(cal, indent=1))
        run(
            sim_command(
                entry,
                record,
                str(d),
                extra=f"--bound expected {pool}",
                cal=str(d / "calibration.json"),
            )
        )
        sims = {**sims, "today": point(d)}
    today_ttft = (sims.get("today") or {}).get("ttft_p50_ms") or point(
        out / "room" / "sim_today"
    ).get("ttft_p50_ms")
    scale = fit_prefill_scale(entry, record, cal, pool, out, today_ttft)
    if scale:
        cal = copy.deepcopy(cal)
        cal.setdefault("steps", {})["prefill_scale"] = scale
    host_us = host_per_token(a.bench, (sims.get("today") or {}).get("ttft_p50_ms"))
    if host_us:
        # Every later simulation carries it: the pool string goes into each one's command.
        pool = f"{pool} --tokenize-overhead-us {host_us}"
        print(
            f"[preflight] host time on the TTFT path: {host_us} us a prompt token (measured TTFT p50 less "
            f"simulated, over the mean prompt)"
        )
    gap_us = cycle_gap_us(steps["decode"], (sims.get("today") or {}).get("spec_draft_ms"))
    if not (gap_us and gap_us > (cal.get("steps") or {}).get("decode_gap_us", 0.0) + GAP_MIN_US):
        gap_us = None
    else:
        cal = copy.deepcopy(cal)
        cal.setdefault("steps", {})["decode_gap_us"] = gap_us
        print(
            f"[preflight] decode step period {steps['decode']['period_ms']:.2f} ms against its "
            f"{steps['decode']['wall_ms']:.2f} ms range: {gap_us} us a step outside it (a draft step of its own, "
            f"kernels between steps, the scheduler), less the simulated draft"
        )
    if host_us or gap_us or scale:
        d = out / "sim_today_host"
        d.mkdir(exist_ok=True)
        (d / "calibration.json").write_text(json.dumps(cal, indent=1))
        run(
            sim_command(
                entry,
                record,
                str(d),
                extra=f"--bound expected {pool}",
                cal=str(d / "calibration.json"),
            )
        )
        sims = {**sims, "today": point(d)}
    (out / "calibration.json").write_text(json.dumps(cal, indent=1))
    today_tput = (sims.get("today") or {}).get("tput_per_gpu")
    today = (sims.get("today") or {}).get(key)

    # 4. trust: the cell's primary metric gates; throughput is reported beside a latency metric
    checks = []
    if today and measured_primary:
        err = today / measured_primary - 1
        checks.append(
            {
                "check": f"simulated vs measured {path}",
                "simulated": round(today, 1),
                "measured": measured_primary,
                "error_pct": round(100 * err, 1),
                "ok": abs(err) <= TRUST_TPUT,
            }
        )
    else:
        checks.append(
            {"check": f"simulated vs measured {path}", "ok": False, "why": "no simulated result"}
        )
    if key != "tput_per_gpu" and today_tput:
        checks.append(
            {
                "check": "simulated vs measured throughput (not the cell's metric)",
                "simulated": round(today_tput),
                "measured": measured,
                "error_pct": round(100 * (today_tput / measured - 1), 1),
                "ok": True,
                "info": True,
            }
        )
    sim_hit = (sims.get("today") or {}).get("prefix_hit_rate")
    if hit is not None and sim_hit is not None:
        # An LRU that hits more than the server is the server's eviction (a direction, match_pool), not the model's
        # error; one that hits less is.
        checks.append(
            {
                "check": "simulated vs measured prefix hit rate",
                "simulated": round(sim_hit, 4),
                "measured": hit,
                "ok": sim_hit - hit >= -TRUST_HIT,
                **(
                    {"note": "LRU hits more than the server: priced as m-prefix-eviction"}
                    if sim_hit - hit > TRUST_HIT
                    else {}
                ),
            }
        )
    under = [
        r["label"] for r in room["areas"] if r.get("floor_ms") and r["measured_ms"] < r["floor_ms"]
    ]
    checks.append({"check": "every floor under its measured time", "ok": not under, "below": under})
    unclassified = room["measured"]["other"] / max(room["measured"]["total"], 1e-9)
    checks.append(
        {
            "check": "kernel time the areas classify",
            "unclassified_pct": round(100 * unclassified, 1),
            "ok": unclassified <= 0.15,
        }
    )
    trusted = all(c["ok"] for c in checks)

    # 5-6. ceiling and techniques
    jobs = {
        "ceiling": (cal, "--bound ceiling")
    }  # name: (calibration, bound, args after the pool's)
    techs = yaml.safe_load((HERE / "techniques.yaml").read_text())
    by_area = {c["name"]: c for c in cfg["classes"]}
    meas = {r["name"]: r["measured_ms"] for r in room["areas"]}
    sim_args = [str(x) for x in entry.get("sim_args") or []]
    for t in techs:
        if t.get("pool_match"):
            continue
        if t.get("running_cap_scale"):
            cap = running_cap(record["host"].get("server_flags") or "")
            if cap:
                jobs[t["id"]] = (
                    cal,
                    "--bound expected",
                    f"--max-num-seqs {int(cap * float(t['running_cap_scale']))}",
                )
        elif t.get("args"):
            jobs[t["id"]] = (cal, "--bound expected", " ".join(map(shlex.quote, t["args"])))
        elif t.get("acceptance_scale"):
            if "--speculative-acceptance-length" in sim_args:
                al = float(sim_args[sim_args.index("--speculative-acceptance-length") + 1]) * float(
                    t["acceptance_scale"]
                )
                jobs[t["id"]] = (
                    cal,
                    "--bound expected",
                    f"--speculative-acceptance-length {al:.3f}",
                )
                # Its bound: every draft accepted. The simulation holds the length to the draft depth plus one.
                jobs["ceil_acceptance"] = (
                    cal,
                    "--bound expected",
                    f"--speculative-acceptance-length {ACCEPT_ALL}",
                )
        elif by_area.get(t["area"]) and meas.get(t["area"], 0) > 0:
            jobs[t["id"]] = (
                priced(cal, by_area[t["area"]], t, meas[t["area"]]),
                "--bound expected",
            )
    for cls in cfg[
        "classes"
    ]:  # every measured area's own ceiling, with a technique in the catalogue or without
        floor = at_floor(cal, cls) if meas.get(cls["name"], 0) > 0 else None
        if floor:
            jobs[f"floor_{cls['name']}"] = (floor, "--bound expected")

    def one(name):
        d = out / f"sim_{name}"
        d.mkdir(exist_ok=True)
        (d / "calibration.json").write_text(json.dumps(jobs[name][0], indent=1))
        after = jobs[name][2] if len(jobs[name]) > 2 else ""
        run(
            sim_command(
                entry,
                record,
                str(d),
                extra=f"{jobs[name][1]} {pool} {after}",
                cal=str(d / "calibration.json"),
            )
        )
        return name, point(d)

    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        results = dict(ex.map(one, jobs))
    lift_floors(results, techs, [c["name"] for c in cfg["classes"]], key)
    prior = prior_reach(techs)
    ranked = []
    for t in techs:
        r = results.get(t["id"])
        if r and r.get(key) and today:
            ranked.append(
                with_ceiling(
                    expected(
                        {**t, "simulated_gain_pct": round(100 * (r[key] / today - 1), 1)}, prior
                    ),
                    results,
                    today,
                    key,
                    queue,
                )
            )
    ranked.sort(key=lambda t: -t["expected_gain_pct"])
    if pool_match.get("lru_order_gain_pct") is not None:
        ev = next((t for t in techs if t.get("pool_match")), {"id": "prefix_eviction"})
        pool_match = {
            **pool_match,
            **{
                k: v
                for k, v in expected(
                    {**ev, "simulated_gain_pct": pool_match["lru_order_gain_pct"]}, prior
                ).items()
                if k in ("reach", "reach_from", "expected_gain_pct")
            },
        }
    # Each priced area alone at its floor, on the cell's metric: the ceiling of every technique on that area.
    area_ceilings = []
    for r_ in room["areas"]:
        v = (results.get(f"floor_{r_['name']}") or {}).get(key)
        if v and today:
            area_ceilings.append(
                {
                    "name": r_["name"],
                    "label": r_["label"],
                    "measured_ms": r_["measured_ms"],
                    "floor_ms": r_.get("floor_ms"),
                    "simulated": v,
                    "gain_pct": round(100 * (v / today - 1), 1),
                }
            )

    report = {
        "model": a.model,
        "cell": record["target"]["key"],
        "registry_status": entry.get("status"),
        "measured_tput_per_gpu": measured,
        "primary": {
            "path": path,
            "field": key,
            "unit": unit,
            "measured": measured_primary,
            "simulated": today,
        },
        "operating_point": {"seqs": seqs, "q": q, "mean_kv": ctx},
        "gaps": gaps,
        "trusted": trusted,
        "checks": checks,
        "room": room,
        "ceiling": results.get("ceiling"),
        "area_ceilings": area_ceilings,
        "queue_free": queue,
        "techniques": ranked,
        "log": facts,
        "pool_match": pool_match,
    }
    (out / "preflight.json").write_text(json.dumps(report, indent=1))
    (out / "directions.json").write_text(json.dumps(directions(report), indent=1))
    (out / "preflight.md").write_text(page(report, (out / "room" / "room.md").read_text()))
    sys.stdout.write((out / "preflight.md").read_text())
    return 0


MIN_GAIN_PCT = 1.0
ACCEPT_ALL = (
    64  # an acceptance length past any draft depth: the simulation holds it to the depth plus one
)
FOLD_PCT = (
    3.0  # expected gain past which a kernel plan's in-tree bench is S5's own: one A/B, not two
)
FOLD_TRUST_PCT = 10.0  # the cell's metric, simulated against measured, within which a fold may rest on the expected gain
POOL_SCALES = (1.0, 0.9)


def _reaches(t: dict) -> list[float]:
    return [
        o["measured_pct"] / o["simulated_pct"]
        for o in t.get("outcomes") or []
        if o.get("simulated_pct")
    ]


def prior_reach(techs: list[dict]) -> float:
    """The catalogue's median reach over every measured outcome; 1.0 when nothing is measured."""
    rs = [r for t in techs for r in _reaches(t)]
    return round(statistics.median(rs), 2) if rs else 1.0


def expected(t: dict, prior: float) -> dict:
    """``t`` with its reach (median measured over simulated, else ``prior``) and ``expected_gain_pct``."""
    rs = _reaches(t)
    reach = round(statistics.median(rs), 2) if rs else prior
    why = (
        f"measured over simulated, {len(rs)} keep{'s' if len(rs) > 1 else ''}"
        if rs
        else "never measured: the catalogue's median"
    )
    return {
        **t,
        "reach": reach,
        "reach_from": why,
        "expected_gain_pct": round(t["simulated_gain_pct"] * reach, 1),
    }


HIT_SLACK = 0.01


def match_pool(
    entry: dict, record: dict, a, out: Path, hit: float | None, key: str = "tput_per_gpu"
) -> dict:
    """What the server's prefix cache gives up against an LRU of its own pool. A server that hits less than that LRU
    evicts worse than LRU order; the gap is priced at the simulated throughput per point of hit rate next to the
    server's pool (the pool and 0.9 of it). Not by simulating a smaller pool that hits as the server does: a pool
    under the batch's KV holds fewer requests at once, and that costs far more than the hits. The cell is simulated
    at the server's own pool throughout. ``{}`` when there is no measured hit rate or no pool in the log."""
    base = _pool_args(a.server_log)
    if hit is None or "--kv-pool-tokens" not in base:
        return {}
    full = int(base[base.index("--kv-pool-tokens") + 1])
    ratio = (
        base[base.index("--swa-full-tokens-ratio") + 1]
        if "--swa-full-tokens-ratio" in base
        else None
    )
    run(
        f"{shlex.quote(sys.executable)} {ROOM_TOOL} --config {out}/config.json --trace {shlex.quote(a.trace)} "
        f"--server-log {shlex.quote(a.server_log)} --out {out}/room0 > {out}/room0.log 2>&1"
    )
    cal = out / "room0" / "calibration.json"

    def args(s: float) -> list[str]:
        return ["--kv-pool-tokens", str(int(full * s))] + (
            ["--swa-full-tokens-ratio", ratio] if ratio else []
        )

    def one(s: float):
        d = out / f"pool_{s:.2f}"
        d.mkdir(exist_ok=True)
        run(
            sim_command(
                entry, record, str(d), extra=f"--bound expected {' '.join(args(s))}", cal=str(cal)
            )
        )
        return s, point(d)

    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        pts = dict(ex.map(one, POOL_SCALES))
    rows = [
        {"scale": s, "kv_pool_tokens": int(full * s), **p}
        for s, p in pts.items()
        if p.get("prefix_hit_rate")
    ]
    if not rows or pts[1.0].get("prefix_hit_rate") is None:
        return {"rows": rows, "why": "no simulated hit rate at the server's pool"}
    lru, near = pts[1.0], pts.get(POOL_SCALES[1]) or {}
    out_ = {
        "rows": rows,
        "measured_hit": hit,
        "lru_hit": lru["prefix_hit_rate"],
        "server_pool_tokens": full,
    }
    if lru["prefix_hit_rate"] - hit <= HIT_SLACK:
        return out_
    dh = lru["prefix_hit_rate"] - (near.get("prefix_hit_rate") or lru["prefix_hit_rate"])
    if dh <= 0 or not near.get(key) or not lru.get(key):
        return {**out_, "why": "no hit-rate slope next to the server's pool"}
    per_point = 100 * (lru[key] - near[key]) / lru[key] / (100 * dh)
    return {
        **out_,
        "per_point_pct": round(per_point, 2),
        "lru_order_gain_pct": round(per_point * 100 * (lru["prefix_hit_rate"] - hit), 1),
    }


def directions(r: dict) -> list[dict]:
    """A map's open directions (Arbor's DIRECTIONS form, for ``directions.seed_lane``), best expected gain first
    (simulated times the technique's measured reach): each worth at least ``MIN_GAIN_PCT`` expected, the server's
    eviction gap against LRU, and the untuned GEMM shapes the step runs (as dense tuning). Each carries two sizes,
    both short enough for Arbor's 60 characters: ``expected`` (the gain a campaign should plan on) and, when the
    pre-flight bounded it, ``ceiling`` (the most its lever can give, with_ceiling)."""

    def sizes(x: dict) -> dict:
        out = {
            "expected": f"{x['expected_gain_pct']:+.1f}% ({x['simulated_gain_pct']:+.1f}% simulated x reach "
            f"{x['reach']:.2f})"
        }
        if x.get("ceiling_gain_pct") is not None:
            out["ceiling"] = f"<= {x['ceiling_gain_pct']:+.1f}% ({CEILING_FROM[x['ceiling_kind']]})"
        return out

    cands = []
    pm = r.get("pool_match") or {}
    if pm.get("lru_order_gain_pct") is not None:
        ev = {
            "simulated_gain_pct": pm["lru_order_gain_pct"],
            "reach": pm.get("reach", 1.0),
            "reach_from": pm.get("reach_from", "not measured"),
            "expected_gain_pct": pm.get("expected_gain_pct", pm["lru_order_gain_pct"]),
        }
        if (
            ev["expected_gain_pct"] <= pm["lru_order_gain_pct"]
        ):  # a reach above 1: the simulation is no bound
            ev.update(ceiling_gain_pct=pm["lru_order_gain_pct"], ceiling_kind="lru")
        cands.append(
            {
                "id": "m-prefix-eviction",
                "kind": "increment",
                "tier": "framework",
                "title": "Prefix cache: find where the server evicts against LRU order, and fix it",
                **sizes(ev),
                "why": f"the server hits {pm['measured_hit']:.3f} (measured), an LRU of its pool "
                f"{pm['lru_hit']:.3f} (simulated), at {pm['per_point_pct']:.2f}% a point of hit rate. "
                f"Reach: {ev['reach_from']}",
                "measured": True,
                "_x": ev["expected_gain_pct"],
            }
        )
    shapes = r["log"]["untuned_shapes"][:1]
    for t in r["techniques"]:
        if t["id"] == "dense_tuned" and shapes:
            s = shapes[0]
            cands.append(
                {
                    "id": "m-dense-tune",
                    "kind": "increment",
                    "tier": "config",
                    "title": f"Tune the untuned GEMM shapes, N {s['n']} x K {s['k']} first, at the step's M",
                    **sizes(t),
                    "why": f"{s['lines']} untuned-shape lines in the baseline's server log. "
                    f"Reach: {t['reach_from']}",
                    "measured": False,
                    "_x": t["expected_gain_pct"],
                }
            )
            continue
        cands.append(
            {
                "id": "m-" + t["id"].replace("_", "-"),
                "kind": "increment" if t.get("to") else "rewrite",
                "tier": "kernel",
                "title": t["title"],
                **sizes(t),
                "why": f"check first: {t['check']}. Measured elsewhere: {t['evidence']}. "
                f"Reach: {t['reach_from']}",
                "measured": False,
                "_x": t["expected_gain_pct"],
            }
        )
    cands = sorted((c for c in cands if c["_x"] >= MIN_GAIN_PCT), key=lambda c: -c["_x"])
    return [
        {**{k: v for k, v in c.items() if k != "_x"}, "rank": i} for i, c in enumerate(cands, 1)
    ]


def _pool_args(server_log: str) -> list[str]:
    sys.path.insert(0, str(Path(ROOM_TOOL).parent))
    import room as inferasim_room

    return inferasim_room.pool_args(server_log)


def folds(techniques: list[dict], error_pct) -> list[str]:
    """The techniques whose kernel plan folds S4 into S5: expected at FOLD_PCT or more, on a cell whose metric
    simulates within FOLD_TRUST_PCT of measured (``error_pct``, the primary check's); none otherwise."""
    if error_pct is None or abs(error_pct) > FOLD_TRUST_PCT:
        return []
    return [
        t["title"]
        for t in techniques
        if (t.get("expected_gain_pct") or 0) >= FOLD_PCT and t.get("area") not in NOT_KERNEL
    ]


NOT_KERNEL = (
    "admission",
    "cache",
    "speculative",
)  # technique areas a server flag or policy moves, no kernel plan


def page(r: dict, room_md: str) -> str:
    op = r["operating_point"]
    lines = [
        f"# InferaSim pre-flight: {r['model']} {r['cell']}",
        "",
        "Simulated throughputs and gains below are InferaSim's (calibrated to the baseline's profile), a "
        "ranking and a size, not measurements. Keep a change only on a measured gain against a control in the "
        "same job window.",
        "",
    ]
    if r["registry_status"] == "generated":
        lines += [
            "This model is not in the pre-flight registry: its entry was generated from its InferaSim preset "
            "and the launch, a first read.",
            "",
        ]
    elif r["registry_status"] != "verified":
        lines += [
            f"This model's projection is `{r['registry_status']}` in the pre-flight registry: a first read.",
            "",
        ]
    lines += ["## Can the numbers be trusted", ""]
    for c in r["checks"]:
        detail = ", ".join(f"{k} {v}" for k, v in c.items() if k not in ("check", "ok", "info"))
        lines.append(
            f"- {'INFO' if c.get('info') else 'PASS' if c['ok'] else 'FAIL'}: {c['check']} ({detail})"
        )
    lines += [
        "",
        (
            "All checks pass: rank directions by the simulated gains."
            if r["trusted"]
            else "A check failed: rank directions by measured room (share of the step times distance from the "
            "floor), and treat the simulated gains as unconfirmed."
        ),
        "",
    ]
    pm = r.get("pool_match") or {}
    if pm.get("rows"):
        lines += ["## The prefix cache against LRU", ""]
        if pm.get("lru_order_gain_pct") is not None:
            lines += [
                f"The server hits {pm['measured_hit']:.3f} (measured); an LRU cache of the server's own pool "
                f"({pm['server_pool_tokens']:,} tokens) hits {pm['lru_hit']:.3f} (simulated). Next to that pool "
                f"a point of hit rate is worth {pm['per_point_pct']:.2f}% throughput (simulated), so evicting "
                f"in LRU order would give about {pm['lru_order_gain_pct']:+.1f}% (simulated)"
                + (
                    f"; at its measured reach {pm['reach']:.2f}, **{pm['expected_gain_pct']:+.1f}%** expected"
                    if pm.get("expected_gain_pct") is not None
                    else ""
                )
                + ": look for what the server evicts early (sliding-window tails, a prefill's rebuilt pages "
                "entering at the cold end). The simulations below run at the server's own pool, with LRU's "
                "hits.",
                "",
            ]
        elif pm.get("why") and pm.get("lru_hit") is not None:
            lines += [
                f"The server hits {pm['measured_hit']:.3f} (measured); an LRU cache of the server's own pool "
                f"({pm['server_pool_tokens']:,} tokens) hits {pm['lru_hit']:.3f} (simulated), and "
                f"{pm['why']}: the pool holds the working set, so the gap is reuse the server does not find "
                "(page alignment, a prefix it does not match), not eviction order. Unpriced; the cell's "
                "metric pays for it in prefill on the turns that miss.",
                "",
            ]
        else:
            lines += [
                f"The server's hit rate matches an LRU of its own pool within {HIT_SLACK:.2f}: eviction order "
                "is not where the room is.",
                "",
            ]
        lines += [
            "| Pool scale | tokens | simulated hit | simulated tok/s/GPU |",
            "|---|---|---|---|",
        ]
        for x in pm["rows"]:
            lines.append(
                f"| {x['scale']:.2f} | {x['kv_pool_tokens']:,} | {x['prefix_hit_rate']:.3f} | "
                f"{x.get('tput_per_gpu') or 0:,.0f} |"
            )
        lines.append("")
    ceil = (r.get("ceiling") or {}).get("tput_per_gpu")
    lines += [
        "## Operating point and bound",
        "",
        f"Measured baseline {r['measured_tput_per_gpu']:,.0f} tok/s/GPU. The served step: {op['seqs']} "
        f"sequences x {op['q']} tokens at a mean KV span of {op['mean_kv']:,}; measured gap between kernels "
        f"{r['gaps'].get('decode_gap_us', 0):.0f} us a step, {r['gaps'].get('mixed_gap_us', 0):.0f} us a "
        "step with a prefill.",
        f"Ceiling (every lever at its physical bound, simulated): {ceil:,.0f} tok/s/GPU."
        if ceil
        else "Ceiling: not simulated.",
        "",
    ]
    pr = r.get("primary") or {}
    if pr.get("field") and pr["field"] != "tput_per_gpu":
        cp = (r.get("ceiling") or {}).get(pr["field"])
        lines += [
            f"The cell's metric is `{pr['path']}` ({pr['unit']}): measured {pr['measured']:,.1f}, simulated "
            f"{pr['simulated'] or 0:,.1f}"
            + (f", ceiling {cp:,.1f}" if cp else "")
            + ". Gains below are on "
            "this metric.",
            "",
        ]
    lines += [
        "## Techniques, priced on this cell",
        "",
        "Simulated gain: the technique at its full measured effect on the area. Reach: what campaigns got of "
        "the simulated gain when they kept it (median measured over simulated; a technique never kept takes "
        "the catalogue's median, which leaves the order among those unchanged). Expected: the two "
        "multiplied. The reach is a record, not a forecast: the same technique has measured from a quarter "
        'to all of its simulated gain depending on how it was built. Treat a low reach as "built before, '
        'gained little", and a technique not yet built at its simulated gain.',
        "",
        "Ceiling: the most the technique's lever can give on this cell, however it is built. A kernel "
        "technique: its area alone at its physical floor, the rest as served (simulated). Admission: the "
        "metric with every request's wait for a running slot removed, computed from the baseline's own "
        "requests, not simulated. A technique whose simulation already is the bound: that gain. Plan on the "
        "expected gain; stop working a lever when what is kept nears its ceiling. No ceiling is "
        'given ("not bounded") where it was not computed, or where campaigns measured more than the '
        "simulation gives (a reach above 1): the simulation under-prices that lever here.",
        "",
        "| Technique | Area | Simulated gain | Reach | Expected | Ceiling | Check first | Measured elsewhere |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for t in r["techniques"]:
        ceil_t = (
            f"<= {t['ceiling_gain_pct']:+.1f}% ({CEILING_FROM[t['ceiling_kind']]})"
            if t.get("ceiling_gain_pct") is not None
            else "not bounded"
        )
        lines.append(
            f"| {t['title']} | {t['area']} | {t['simulated_gain_pct']:+.1f}% | {t['reach']:.2f} "
            f"({t['reach_from']}) | **{t['expected_gain_pct']:+.1f}%** | {ceil_t} | {t['check']} | "
            f"{t['evidence']} |"
        )
    qf = r.get("queue_free") or {}
    if qf.get("gain_pct") is not None:
        lines += [
            "",
            f"Admission bound (computed from the baseline's {qf['requests']} measured requests, not "
            f"simulated): at a running-request cap of {qf['cap']}, {qf['waited']} requests waited for a slot, "
            f"{qf['wait_s']:,.0f} s in all. With those waits removed the cell's metric is {qf['no_queue']:,.1f} "
            f"against {qf['as_measured']:,.1f} in that run ({qf['gain_pct']:+.1f}%). It is optimistic: "
            "requests that run side by side share the GPUs.",
        ]
    elif qf.get("why"):
        lines += ["", f"Admission bound: not computed ({qf['why']})."]
    ac = r.get("area_ceilings") or []
    if ac:
        lines += [
            "",
            "Each area alone at its physical floor, the rest as served (simulated, on the cell's metric):",
            "",
            "| Area | Measured ms | Floor ms | Simulated | Ceiling gain |",
            "|---|---|---|---|---|",
        ]
        for x in sorted(ac, key=lambda x: -x["gain_pct"]):
            lines.append(
                f"| {x['label']} | {x['measured_ms']:.2f} | {x.get('floor_ms') or 0:.2f} | "
                f"{x['simulated']:,.1f} | <= {x['gain_pct']:+.1f}% |"
            )
        lines += [
            "",
            "These do not add up to the cell's ceiling above, which has every area at its floor at once "
            "and every other lever at its bound.",
        ]
    err = r["checks"][0].get("error_pct") if r["checks"] else None
    fold = folds(r["techniques"], err)
    if fold:
        lines += [
            "",
            f"A kernel plan for a technique expected at +{FOLD_PCT:.0f}% or more folds S4 into S5 "
            "(kernel-plan.md §5): its S5 comes after its S3, and one A/B lands the code with its switch on. "
            "These qualify: " + "; ".join(fold) + ".",
        ]
    elif r["techniques"] and err is not None and abs(err) <= FOLD_TRUST_PCT:
        lines += [
            "",
            f"No kernel plan folds S4 into S5 here: no kernel technique is expected at +{FOLD_PCT:.0f}% "
            f"or more (the cell's metric simulates {err:+.1f}% from measured). Plans keep S4.",
        ]
    elif r["techniques"]:
        lines += [
            "",
            "No kernel plan folds S4 into S5 here: the cell's metric simulates "
            + (f"{err:+.1f}% from measured" if err is not None else "with no result")
            + f", past the {FOLD_TRUST_PCT:.0f}% a fold needs. Plans keep S4.",
        ]
    lg = r["log"]
    lines += ["", "## From the server log", ""]
    for s in lg["untuned_shapes"]:
        lines.append(
            f"- Untuned GEMM N {s['n']} x K {s['k']}: {s['lines']} lines, at M {s['m'][:12]}"
            f"{' ...' if len(s['m']) > 12 else ''}"
        )
    if lg["graph_capture_max"] is not None:
        ok = lg["graph_capture_max"] >= op["seqs"]
        lines.append(
            f"- Graph capture up to batch {lg['graph_capture_max']}; the step runs {op['seqs']} sequences"
            f" ({'inside' if ok else 'OUTSIDE: the step runs eager'})."
        )
    if lg["full_usage_max"] is not None:
        lines.append(
            f"- KV pool use peaks at {lg['full_usage_max']:.2f} of the full pool"
            f"{': the pool does not limit the prefix cache' if lg['full_usage_max'] < 0.9 else ''}."
        )
    if lg["retractions"]:
        lines.append(f"- {lg['retractions']} retraction lines.")
    lines += ["", room_md.replace("# Room by area", "## Room by area", 1)]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
