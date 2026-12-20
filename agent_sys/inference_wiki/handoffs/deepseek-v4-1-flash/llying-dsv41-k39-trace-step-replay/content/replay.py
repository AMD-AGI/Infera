"""Replay the retained K39 sources by their original manifest identities."""

import csv
import json
import subprocess
import sys
from pathlib import Path

case = Path(__file__).resolve().parents[1]
wiki = case.parents[2]
original = Path("../llying-dsv41-k39-f05-serving")
manifest = json.loads((case / original / "SOURCE.json").read_text())["source_files"]
boundary = json.loads((case / "content/score-boundary.json").read_text())


def public_paths(fragment):
    paths = [
        str(original / row["public_path"])
        for row in manifest
        if fragment in row["source_path"] and "public_path" in row
    ]
    if not paths:
        raise ValueError(f"missing original source projection: {fragment}")
    return paths


def run(tool, *args):
    subprocess.run(
        [sys.executable, "-I", str(wiki / "utils" / tool), *map(str, args)], cwd=case, check=True
    )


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
assert set(item["role"] for item in endpoints.values()) == set(roles.values())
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
(case / "content/metric-mapping.json").write_text(json.dumps(mapping, indent=2) + "\n")
run(
    "vllm_metrics.py",
    metrics,
    "--mapping",
    "content/metric-mapping.json",
    "--json",
    "content/queue-observations.json",
)
window = ["--start", boundary["start_epoch_s"], "--end", boundary["end_epoch_s"]]
run(
    "trace_analysis.py",
    "content/profiled-requests.jsonl.gz",
    "--latency-unit",
    "ms",
    *window,
    "--bin-seconds",
    1200,
    "--gpus",
    boundary["gpus"],
    "--json",
    "content/trace-observations.json",
)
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
        f"content/{role}-step-observations.json",
    )
subprocess.run([sys.executable, "content/replay_score.py"], cwd=case, check=True)
