"""Replay all five original DI metric exports with their manifest identities.

The regenerated mappings and observations go to a new directory under TMPDIR
and are compared byte for byte with the retained files in content/replay,
which the replay never modifies. Any difference makes the replay exit non-zero.
"""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

case = Path(__file__).resolve().parents[2]
wiki = case.parents[2]
manifest = json.loads((case / "SOURCE.json").read_text())["source_files"]
roles = {"30000": "p", "30001": "d", "28000": "router"}
if not os.environ.get("TMPDIR"):
    raise SystemExit("Set TMPDIR to the task's writable scratch directory before replay.")
out = Path(mkdtemp(prefix="pd-queue-sweep-", dir=Path(os.environ["TMPDIR"]).resolve(strict=True)))
differ = []


def compare(name):
    """Compare a regenerated file with the retained file of the same name."""
    same = (out / name).read_bytes() == (case / "content/replay" / name).read_bytes()
    print(f"{'reproduced' if same else 'DIFFERS'}: content/replay/{name}", flush=True)
    if not same:
        differ.append(name)
    return same


for concurrency in (512, 576, 640, 768, 892):
    name = f"c{concurrency}"
    (metric,) = [
        row["public_path"]
        for row in manifest
        if f"pd1p1d-{name}-" in row["source_path"]
        and row["source_path"].endswith("server_metrics_export.csv")
    ]
    endpoints = {}
    with (case / metric).open() as stream:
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
            "run": name,
            "phase": "profiling",
            "recorded_server_window_seconds": 3640,
            "topology": "P DP2 TP1; D DP2 TP1; four active GPUs",
        },
        "endpoints": endpoints,
    }
    (out / f"{name}-mapping.json").write_text(json.dumps(mapping, indent=2) + "\n")
    if not compare(f"{name}-mapping.json"):
        continue
    # The observations name their mapping by its retained path, which holds
    # the same bytes as the mapping regenerated above.
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            str(wiki / "utils/vllm_metrics.py"),
            metric,
            "--mapping",
            f"content/replay/{name}-mapping.json",
            "--json",
            str(out / f"{name}-observations.json"),
        ],
        cwd=case,
        check=True,
    )
    compare(f"{name}-observations.json")
print(f"Replay outputs: {out}")
if differ:
    raise SystemExit(f"Replay differs from the retained files: {', '.join(differ)}")
