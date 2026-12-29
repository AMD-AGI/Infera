# SPDX-License-Identifier: Apache-2.0
"""Replay K39 with logical input names preserved across gzip member boundaries.

The regenerated reports go to a new directory under TMPDIR and are compared
byte for byte with the retained reports in content/, which the replay never
modifies. Any difference makes the replay exit non-zero.
"""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

case = Path(__file__).resolve().parents[1]
wiki = case.parents[2]
original = Path("../dsv41-k39-f05-serving")
manifest = json.loads((case / original / "SOURCE.json").read_text())["source_files"]
boundary = json.loads((case / "content/score-boundary.json").read_text())


def public_paths(fragment):
    paths = [
        str(original / (row.get("logical_path") or row["public_path"]))
        for row in manifest
        if fragment in row["source_path"] and ("logical_path" in row or "public_path" in row)
    ]
    if not paths:
        raise ValueError(f"missing original source projection: {fragment}")
    return paths


def stage_inputs(source, stage, records):
    """Join complete gzip members without decompressing them or modifying published inputs."""
    for row in records:
        logical = row.get("logical_path") or row.get("public_path")
        if not logical or ("/steplog-" not in row["source_path"] and "gzip_parts" not in row):
            continue
        target = stage / logical
        if not target.resolve().is_relative_to(stage.resolve()):
            raise ValueError("invalid staged file name")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as output:
            for part in row.get("gzip_parts", [logical]):
                path = source / part
                if not path.resolve().is_relative_to(source.resolve()):
                    raise ValueError("invalid gzip member path")
                output.write(path.read_bytes())


def run(tool, *args, cwd=case):
    subprocess.run(
        [sys.executable, "-I", "-B", str(wiki / "utils" / tool), *map(str, args)],
        cwd=cwd,
        check=True,
    )


differ = []


def compare(name):
    """Compare a regenerated report with the retained report of the same name."""
    same = (out / name).read_bytes() == (case / "content" / name).read_bytes()
    print(f"{'reproduced' if same else 'DIFFERS'}: content/{name}", flush=True)
    if not same:
        differ.append(name)
    return same


if not os.environ.get("TMPDIR"):
    raise SystemExit("Set TMPDIR to the task's writable scratch directory before replay.")
scratch = Path(os.environ["TMPDIR"]).resolve(strict=True)
out = Path(mkdtemp(dir=scratch, prefix="k39-replay-"))
(metrics,) = public_paths("agentx/server_metrics_export.csv")
roles = {"31300": "p", "31301": "d", "28700": "router"}
endpoints = {}
with (case / metrics).open() as stream:
    for row in csv.reader(stream):
        if row and (port := row[0].rsplit(":", 1)[-1]) in roles:
            role = roles[port]
            endpoints[row[0]] = {
                "role": role,
                "ranks": ["aggregate"] if role == "router" else ["0", "1"],
            }
if {item["role"] for item in endpoints.values()} != set(roles.values()):
    raise ValueError("incomplete K39 role mapping")
mapping = {
    "boundary": {
        "run": "f05-k39-c1152",
        "phase": "profiling",
        "start_epoch_s": boundary["start_epoch_s"],
        "end_epoch_s": boundary["end_epoch_s"],
        "server_window_seconds": boundary["server_window_seconds"],
        "client_duration_s": boundary["benchmark_duration"],
        "topology": "P DP2 TP1; D DP2 TP1",
    },
    "endpoints": endpoints,
}
(out / "metric-mapping.json").write_text(json.dumps(mapping, indent=2) + "\n")
if compare("metric-mapping.json"):
    # The queue report names its mapping by the retained path, which holds
    # the same bytes as the mapping regenerated above.
    run(
        "vllm_metrics.py",
        metrics,
        "--mapping",
        "content/metric-mapping.json",
        "--json",
        out / "queue-observations.json",
    )
    compare("queue-observations.json")
window = ["--start", boundary["start_epoch_s"], "--end", boundary["end_epoch_s"]]
with TemporaryDirectory(dir=scratch, prefix="k39-") as workspace:
    # Reproduce the original relative layout so observation source names
    # and the archived numerical reports remain stable across machines.
    stage = Path(workspace) / case.name
    stage_inputs(case / original, stage / original, manifest)
    stage_inputs(case, stage, json.loads((case / "SOURCE.json").read_text())["source_files"])
    requests = Path("content/profiled-requests.jsonl.gz")
    run(
        "trace_analysis.py",
        requests,
        "--latency-unit",
        "ms",
        *window,
        "--bin-seconds",
        1200,
        "--gpus",
        boundary["gpus"],
        "--json",
        out / "trace-observations.json",
        cwd=stage,
    )
    compare("trace-observations.json")
    for role in ("p", "d"):
        run(
            "step_log_analysis.py",
            *public_paths(f"/steplog-{role}/"),
            "--role",
            role,
            *window,
            "--rank",
            "0",
            "--rank",
            "1",
            "--min-prefill-tokens",
            32768,
            "--json",
            out / f"{role}-step-observations.json",
            cwd=stage,
        )
        compare(f"{role}-step-observations.json")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            case / "content/replay_score.py",
            requests,
            out / "score-replay.json",
        ],
        cwd=stage,
        check=True,
    )
    compare("score-replay.json")
print(f"Replay outputs: {out}")
if differ:
    raise SystemExit(f"Replay differs from the retained reports: {', '.join(differ)}")
