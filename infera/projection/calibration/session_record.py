"""session_record.py: a calibration record from a benchmark session's own rounds, so no separate capture is needed.

A session's baseline and profiling rounds leave an unprofiled baseline round (the measurement the calibration must
match) and a profiled roofline round (one rank's torch trace with every kernel named, its server log, and its launch).
This turns them into the record ``preflight.py`` reads.
"""

from __future__ import annotations

import json
from pathlib import Path

# Flags the profiling round adds for its own capture; they are not part of the served stack.
PROFILE_ONLY_FLAGS = {"--enable-profile-cuda-graph"}


def server_flags(launch: dict) -> str:
    """The launch's server flags as one string, without the runner's own and the profiler's."""
    owned = set((launch.get("base") or {}).get("runner_owned", {}).get("args") or [])
    out: dict[str, str] = {}  # a flag the launch layers twice keeps its last value
    for a in launch.get("args") or []:
        name = a.get("flag")
        if not name or name in owned or name in PROFILE_ONLY_FLAGS:
            continue
        out.pop(name, None)
        out[name] = " ".join([name, *[str(v) for v in a.get("values") or []]])
    return " ".join(out.values())


def record(baseline_report: dict, launch: dict, precision: str | None = None) -> dict:
    base = launch.get("base") or {}
    query, topo = base.get("query") or {}, base.get("topology") or {}
    tp = int(topo.get("tp") or query.get("tp") or 1)
    fixed = baseline_report.get("fixed") or {}
    total = fixed.get("total_token_throughput")
    if not total:
        raise SystemExit(
            "the baseline report has no total_token_throughput: is it a fixed-length round?"
        )
    conc = int(baseline_report.get("concurrency") or (base.get("point") or {}).get("conc") or 1)
    memory_mib = query.get("memory_mib")
    return {
        "host": {
            "server_flags": server_flags(launch),
            "tp": tp,
            "model_path": (base.get("model") or {}).get("path"),
            "gpu_arch": query.get("board") or "mi355x",
            "hbm_gb": round(memory_mib / 1024) if memory_mib else 288,
            "precision": precision,
        },
        "launch": {
            "concurrency": conc,
            "isl": query.get("isl"),
            "osl": query.get("osl"),
            "model_id": (base.get("model") or {}).get("id"),
        },
        "metrics": {
            "tput_per_gpu": total / tp,
            "total_tput_tps": total,
            "output_tput_per_gpu": (fixed.get("output_throughput") or 0) / tp,
            "ttft_p50_ms": fixed.get("ttft_p50_ms"),
            "tpot_p50_ms": fixed.get("tpot_p50_ms"),
        },
        "target": {"key": f"c{conc}_tput", "primary_metric_path": "metrics.tput_per_gpu"},
    }


def write_record(
    baseline_report: str, launch: str, out: Path, precision: str | None = None
) -> Path:
    rec = record(
        json.loads(Path(baseline_report).read_text()),
        json.loads(Path(launch).read_text()),
        precision,
    )
    path = out / "record.json"
    path.write_text(json.dumps(rec, indent=1))
    return path
