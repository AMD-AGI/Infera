"""python -m infera.projection.calibration: calibrate InferaSim to a served stack and price its room.

    python -m infera.projection.calibration preflight --record R.json --trace T.json.gz --server-log S.log \\
        --model <registry key> --out DIR
    python -m infera.projection.calibration hyperloom --baseline-report B/report.json --launch P/launch.json \\
        --trace P/profile/torch_trace/<...>.trace.json.gz --server-log P/server.log --model <registry key> --out DIR

A model registry.yaml does not name takes --preset <InferaSim preset> --engine <sglang|vllm> instead of --model.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import hyperloom_record  # noqa: E402
import preflight  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("preflight", "hyperloom"):
        print(__doc__)
        return 2
    command, rest = argv[0], argv[1:]
    if command == "preflight":
        return preflight.main(rest)
    ap = argparse.ArgumentParser(prog="python -m infera.projection.calibration hyperloom")
    ap.add_argument(
        "--baseline-report", required=True, help="the unprofiled baseline round's report.json"
    )
    ap.add_argument("--launch", required=True, help="the profiled round's launch.json")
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
        "--precision", help="the session's --precision (bf16, fp8, ...): the checkpoint's format"
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--parallel", type=int, default=8)
    a = ap.parse_args(rest)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rec = hyperloom_record.write_record(a.baseline_report, a.launch, out, a.precision)
    named = [
        (flag, value)
        for flag, value in (("--model", a.model), ("--preset", a.preset), ("--engine", a.engine))
        if value
    ]
    return preflight.main(
        [
            "--record",
            str(rec),
            "--trace",
            a.trace,
            "--server-log",
            a.server_log,
            *[x for pair in named for x in pair],
            "--out",
            str(out),
            "--parallel",
            str(a.parallel),
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
