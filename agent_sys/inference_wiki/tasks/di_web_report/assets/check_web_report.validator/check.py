# SPDX-License-Identifier: Apache-2.0
"""Check that the report faithfully replays its validated source evidence."""

import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def validate(content: Path) -> bool:
    items = content / "items"
    result = items / "result"
    trusted = Path(__file__).resolve().parent.parent / "render_report.task"
    for supplied, original in (
        (result / "evidence.json", trusted / "evidence.json"),
        (result / "sweep.csv", trusted / "sweep.csv"),
        (items / "script/render.py", trusted / "render.py"),
        (items / "command", trusted / "reproduce.sh"),
    ):
        if supplied.read_bytes() != original.read_bytes():
            return False

    report = json.loads((result / "summary.json").read_text(encoding="utf-8"))
    checks = {
        "source_record": "muse-tp4-c58-public-sweep",
        "comparison_class": "operating-point",
        "correctness_status": "unmeasured",
        "metric": "AgentX total tok/s/GPU",
    }
    if any(report[key] != value for key, value in checks.items()):
        return False
    with (result / "sweep.csv").open(encoding="utf-8", newline="") as stream:
        points = list(csv.DictReader(stream))
    for point, run in zip(points, report["points"], strict=True):
        if (point["id"], int(point["concurrency"]), float(point["total_tok_s_gpu"])) != (
            run["id"],
            run["concurrency"],
            run["value"],
        ):
            return False
    delta_pct = 100 * (
        float(points[1]["total_tok_s_gpu"]) / float(points[0]["total_tok_s_gpu"]) - 1
    )
    if not math.isclose(report["delta_pct"], delta_pct, abs_tol=0.005):
        return False

    with TemporaryDirectory(prefix="wiki-web-report-", dir=Path.cwd()) as scratch:
        rebuilt = Path(scratch)
        subprocess.run(
            [
                sys.executable,
                str(trusted / "render.py"),
                str(trusted / "evidence.json"),
                str(rebuilt),
            ],
            check=True,
        )
        return all(
            (result / name).read_bytes() == (rebuilt / name).read_bytes()
            for name in ("report.html", "summary.json")
        )


def main() -> None:
    inputs = json.loads(Path("inputs.json").read_text(encoding="utf-8"))
    materials = json.loads(Path("materials.json").read_text(encoding="utf-8"))
    verdict = {}
    for handoff_id in inputs:
        try:
            verdict[handoff_id] = validate(Path(materials[handoff_id]))
        except (KeyError, OSError, TypeError, ValueError, subprocess.CalledProcessError) as error:
            print(f"{handoff_id}: {error}")
            verdict[handoff_id] = False
    Path("verdict.json").write_text(json.dumps(verdict) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
