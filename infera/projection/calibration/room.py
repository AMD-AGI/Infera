"""How much room each area has left, from the served stack's latest profile.

Reads one rank's SGLang torch-profiler trace, times each kernel class inside the
decode-side steps (median over steps, so a few eager steps don't skew it), and
compares it with InferaSim's estimate of the same class at the cell's operating
point (the cell's config: --config, or $INFERASIM_ROOM_CONFIG). The estimate does
not move between KEEPs, since the shapes don't; the measured side does. Writes:

  calibration.json  InferaSim kernel calibration for the stack as it is now
  room.json/.md     per class: measured ms, estimate ms, factor, room ms and share,
                    and the class's physical floor (the config's floor_ms)

With --simulate it also runs InferaSim calibrated to the new profile, today's stack
and each area brought to its estimate, and adds the simulated throughput of each.
Pass the server's log (--server-log) so the simulation's prefix cache gets the KV
pool the engine actually allocated; a predicted pool can be off by 2-3x.

Usage:
    python3 tools/inferasim_room.py [--config <cell>.json] \\
        --trace <prof>/<...>-TP-0-EP-0.trace.json.gz --server-log <server.log> --out <dir> [--simulate]

Run it with no benchmark in flight: --simulate uses the host's CPUs for minutes.
"""

from __future__ import annotations

import argparse
import bisect
import copy
import gzip
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STEP = re.compile(r"step\[(\w+) bs=(\d+)")
#: vLLM's step range: requests (tokens) of context (prefill) and of generation.
VLLM_STEP = re.compile(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")
POOL_SWA = re.compile(r"swa size: (\d+), full size: (\d+)")
# Some images print the dtype before the count: "KV Cache is allocated. dtype: torch.float8_e4m3fn, #tokens: N".
POOL_FULL = re.compile(r"KV Cache is allocated\.[^#\n]*#tokens: (\d+)")
#: A factor under this is the estimate beaten, not room.
BEATEN = 0.95


def step_of(name: str) -> tuple[str, int] | None:
    """``(kind, sequences)`` of a step range: SGLang's ``step[KIND bs=N]``, or vLLM's, whose kind is DECODE without
    context requests, EXTEND without generation ones and MIXED with both."""
    m = STEP.match(name)
    if m:
        return m.group(1), int(m.group(2))
    m = VLLM_STEP.match(name)
    if not m:
        return None
    ctx, gen = int(m.group(1)), int(m.group(3))
    return ("DECODE" if not ctx else "EXTEND" if not gen else "MIXED"), ctx + gen


def step_classes(trace: str, step: str, classes: list[dict]) -> dict:
    """Median ms per ``step`` step of each class's kernels, of the rest, and of all."""
    ev = json.load(gzip.open(trace))["traceEvents"]
    steps = []
    for e in ev:
        m = step_of(e.get("name", ""))
        if m and m[0] == step and "dur" in e and e.get("cat") == "gpu_user_annotation":
            steps.append((e["ts"], e["ts"] + e["dur"]))
    kern = sorted((e["ts"], e["dur"], e["name"]) for e in ev if e.get("cat") == "kernel")
    del ev
    if not steps:
        raise SystemExit(
            f"no step[{step} ...] annotations in {trace}; was it profiled with step markers?"
        )
    pats = [(c["name"], re.compile(c["pattern"])) for c in classes]
    starts = [k[0] for k in kern]
    per = {c["name"]: [] for c in classes} | {"other": [], "total": []}
    for t0, t1 in steps:
        acc = dict.fromkeys(per, 0.0)
        i = bisect.bisect_left(starts, t0)
        while i < len(kern) and kern[i][0] < t1:
            _, dur, name = kern[i]
            ms = dur / 1000.0
            acc[next((n for n, p in pats if p.search(name)), "other")] += ms
            acc["total"] += ms
            i += 1
        for k, v in acc.items():
            per[k].append(v)
    return {"steps": len(steps), **{k: statistics.median(v) for k, v in per.items()}}


def pool_args(server_log: str | None) -> list[str]:
    """The engine's own pool sizes, as InferaSim flags."""
    if not server_log:
        return []
    text = Path(server_log).read_text(errors="replace")
    m = POOL_SWA.search(text)
    if m:
        swa, full = int(m.group(1)), int(m.group(2))
        return ["--kv-pool-tokens", str(full), "--swa-full-tokens-ratio", f"{swa / full:.4f}"]
    m = POOL_FULL.search(text)
    return ["--kv-pool-tokens", m.group(1)] if m else []


def _matches(entry: dict, template: dict) -> bool:
    return all(entry.get(k) == v for k, v in template.items())


def calibration(base: dict, classes: list[dict], factors: dict, other_share: float) -> dict:
    """``base`` with each class's factor entries replaced by its measured factor."""
    cal = copy.deepcopy(base)
    kept = [
        f
        for f in cal.get("factors", [])
        if not any(_matches(f, t) for c in classes for t in c["factors"])
    ]
    fresh = [
        {**t, "factor": round(factors[c["name"]], 3)}
        for c in classes
        if factors.get(c["name"])
        for t in c["factors"]
    ]
    cal["factors"] = fresh + kept
    for e in cal.get("extras", []):
        e["share"] = round(other_share, 3)
    return cal


def at_estimate(cal: dict, templates: list[dict]) -> dict:
    out = copy.deepcopy(cal)
    out["factors"] = [
        {**f, "factor": min(1.0, f["factor"])} if any(_matches(f, t) for t in templates) else f
        for f in out["factors"]
    ]
    return out


def simulate(cfg: dict, out: Path, cals: dict[str, dict], extra: list[str]) -> dict[str, dict]:
    sim = cfg["simulate"]

    def one(name: str) -> tuple[str, dict]:
        d = out / ("sim_" + re.sub(r"\W+", "_", name).strip("_").lower())
        d.mkdir(parents=True, exist_ok=True)
        cal_path = d / "calibration.json"
        cal_path.write_text(json.dumps(cals[name], indent=1))
        cmd = sim["command"].format(
            out=shlex.quote(str(d)),
            calibration=shlex.quote(str(cal_path)),
            extra=" ".join(map(shlex.quote, extra)),
        )
        subprocess.run(["nice", "-n", "19", "bash", "-c", cmd], cwd=sim.get("cwd"), check=False)
        try:
            p = json.loads((d / "pareto_points.json").read_text())["points"][0]
        except (OSError, ValueError, KeyError, IndexError):
            return name, {"error": f"no result; see {d}"}
        return name, {
            "tput_per_gpu": p.get("total_tput_per_gpu"),
            "p90_interactivity": 1000.0 / p["tpot_p90_ms"] if p.get("tpot_p90_ms") else None,
            "prefix_hit_rate": p.get("prefix_hit_rate"),
        }

    with ThreadPoolExecutor(max_workers=int(sim.get("parallel", 4))) as ex:
        return dict(ex.map(one, cals))


def render(cfg: dict, room: dict) -> str:
    m = room["measured"]
    lines = [
        f"# Room by area: {cfg['cell']}",
        "",
        f"From `{room['trace']}`: {m['steps']} {cfg['step']} steps, median kernel time {m['total']:.1f} ms. "
        f"Estimates are InferaSim's at {cfg['operating_point']}.",
        "",
        "| Area | Measured ms | Estimate ms | Factor | Room ms | Room % of step | Floor ms |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in room["areas"]:
        f = f"{r['factor']:.2f}" if r["factor"] else "n/a"
        fl = "" if r.get("floor_ms") is None else f"{r['floor_ms']:.2f}"
        lines.append(
            f"| {r['label']} | {r['measured_ms']:.2f} | {r['estimate_ms']:.2f} | {f} | "
            f"{r['room_ms']:.2f} | {r['room_pct']:.1f}% | {fl} |"
        )
    lines.append(f"| Not modelled | {m['other']:.2f} | | | | | |")
    lines += [
        "",
        "Floor: the area's FLOPs at the datasheet peak or its bytes at peak HBM bandwidth "
        "(collectives at raw link bandwidth). No kernel beats it; the ceiling bound prices it.",
    ]
    under = [
        r["label"] for r in room["areas"] if r.get("floor_ms") and r["measured_ms"] < r["floor_ms"]
    ]
    if under:
        lines += ["", f"Measured below the floor, a modelling error to report: {', '.join(under)}."]
    beaten = [r["label"] for r in room["areas"] if r["factor"] and r["factor"] < BEATEN]
    if beaten:
        lines += [
            "",
            f"Below the estimate: {', '.join(beaten)}. The estimate is not a bound for these kernels; "
            "judge further work there by the floor column.",
        ]
    sims = room.get("simulated")
    if sims:
        base = (sims.get("today") or {}).get("tput_per_gpu")
        lines += [
            "",
            "Simulated (InferaSim, calibrated to this profile; a ranking and a size, not a measurement):",
            "",
            "| Case | tok/s/GPU | Gain | P90 interactivity | Prefix hit |",
            "|---|---|---|---|---|",
        ]
        for name, s in sims.items():
            if "error" in s:
                lines.append(f"| {name} | {s['error']} | | | |")
                continue
            gain = (
                f"{100 * (s['tput_per_gpu'] / base - 1):+.1f}%" if base and name != "today" else ""
            )
            lines.append(
                f"| {name} | {s['tput_per_gpu']:,.0f} | {gain} | {s['p90_interactivity']:.1f} | "
                f"{s['prefix_hit_rate']:.3f} |"
            )
        if room.get("pool_args"):
            lines += [
                "",
                f"Prefix cache sized from the server log: `{' '.join(room['pool_args'])}`.",
            ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--config",
        default=os.environ.get("INFERASIM_ROOM_CONFIG"),
        required="INFERASIM_ROOM_CONFIG" not in os.environ,
        help="the cell's InferaSim config (default $INFERASIM_ROOM_CONFIG)",
    )
    ap.add_argument("--trace", required=True, help="one rank's torch-profiler trace (.json.gz)")
    ap.add_argument("--server-log", help="the server's log, for the KV pool it allocated")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument(
        "--simulate", action="store_true", help="also run InferaSim per area (minutes of CPU)"
    )
    a = ap.parse_args(argv)

    cfg_path = Path(a.config)
    cfg = json.loads(cfg_path.read_text())
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    classes = cfg["classes"]
    m = step_classes(a.trace, cfg["step"], classes)
    modelled = sum(m[c["name"]] for c in classes)
    factors = {
        c["name"]: (m[c["name"]] / c["estimate_ms"] if m[c["name"]] > 0 else None) for c in classes
    }
    areas = [
        {
            "name": c["name"],
            "label": c["label"],
            "measured_ms": m[c["name"]],
            "estimate_ms": c["estimate_ms"],
            "factor": factors[c["name"]],
            "room_ms": max(0.0, m[c["name"]] - c["estimate_ms"]),
            "room_pct": 100.0 * max(0.0, m[c["name"]] - c["estimate_ms"]) / max(m["total"], 1e-9),
            "floor_ms": c.get("floor_ms"),
        }
        for c in classes
    ]
    areas.sort(key=lambda r: -r["room_ms"])
    base = json.loads((cfg_path.parent / cfg["base_calibration"]).read_text())
    cal = calibration(base, classes, factors, m["other"] / max(modelled, 1e-9))
    (out / "calibration.json").write_text(json.dumps(cal, indent=1))
    room = {"trace": a.trace, "measured": m, "areas": areas}

    if a.simulate:
        extra = pool_args(a.server_log)
        cals = {"today": cal}
        for r in areas:
            if r["factor"] and r["factor"] > 1.0 / BEATEN:
                c = next(c for c in classes if c["name"] == r["name"])
                cals[r["label"]] = at_estimate(cal, c["factors"])
        for x in cfg.get("carried_areas", []):
            cals[x["label"]] = at_estimate(cal, x["factors"])
        cals["every area at its estimate"] = at_estimate(
            cal,
            [t for c in classes for t in c["factors"]]
            + [t for x in cfg.get("carried_areas", []) for t in x["factors"]],
        )
        room["pool_args"] = extra
        room["simulated"] = simulate(cfg, out, cals, extra)

    (out / "room.json").write_text(json.dumps(room, indent=1))
    md = render(cfg, room)
    (out / "room.md").write_text(md)
    sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
