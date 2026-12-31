"""Step-log fit subsets, fit statistics, client token rates and damaged gzip inputs."""

import gzip
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

WIKI = Path(__file__).resolve().parents[2] / "inference_wiki"
sys.path.insert(0, str(WIKI / "utils"))

from step_log_analysis import analyze  # noqa: E402
from trace_analysis import Request, observe_window  # noqa: E402

FIELDS = (
    "wall,dt_ms,cpu_ms,rank,dummy,reqs,toks,maxq,n_dec,n_small,n_big,big_toks,n_new,"
    "n_new_small,new_big_toks,n_preempted,mode,desc_toks,desc_reqs,uniform,ctx_sum,ctx_max"
).split(",")


def step(wall, dt_ms, reqs, ctx, **fields):
    """One recorder row; by default a pure decode step of every scheduled request."""
    row = dict.fromkeys(FIELDS, 0)
    row.update(wall=wall, dt_ms=dt_ms, cpu_ms=1, reqs=reqs, toks=reqs, n_dec=reqs, mode="FULL")
    row.update(desc_toks=reqs, desc_reqs=reqs, uniform=1, ctx_sum=ctx, ctx_max=ctx)
    row.update(fields)
    return row


def write_log(path, rows):
    text = "#S," + ",".join(FIELDS) + "\n"
    text += "".join("S," + ",".join(str(row[field]) for field in FIELDS) + "\n" for row in rows)
    if path.suffix == ".gz":
        path.write_bytes(gzip.compress(text.encode()))
    else:
        path.write_text(text)
    return path


def report(tmp_path, rows, role="d", **options):
    log = write_log(tmp_path / "steps-r0-100.csv", rows)
    options.setdefault("expected_ranks", ["0"])
    return analyze([log], role=role, start=0, end=100, **options)


def decode_rows():
    """Pure decode steps with cadence 20 + 2/request + 3/M context tokens."""
    shapes = [(1, 1), (2, 1), (1, 2), (3, 2), (4, 1)]
    return [
        step(wall, 20 + 2 * reqs + 3 * ctx, reqs, ctx * 1_000_000)
        for wall, (reqs, ctx) in enumerate(shapes, start=1)
    ]


def test_decode_fit_keeps_only_matched_pure_decode_steps(tmp_path):
    rows = decode_rows() + [
        step(6, 500, 3, 2_000_000, n_new=1),
        step(7, 600, 3, 2_000_000, n_big=1),
        step(8, 700, 3, 2_000_000, n_dec=2),
        step(9, 0, 3, 2_000_000),
    ]
    observation = report(tmp_path, rows)["observations"][0]
    fit = observation["matched_step_fit"]
    assert observation["matched_step_count"] == 5
    assert fit["intercept_ms"] == pytest.approx(20)
    assert fit["coefficients"]["per_request_ms"] == pytest.approx(2)
    assert fit["coefficients"]["per_million_context_tokens_ms"] == pytest.approx(3)
    # The zero-cadence row is a real step but has no cadence.
    assert observation["real_step_count"] == 9
    assert observation["cadence_ms"]["samples"] == 8


def test_exactly_determined_fit_is_not_available(tmp_path):
    rows = [
        step(1, 20, 1, 1_000_000),
        step(2, 90, 5, 3_000_000),
        step(3, 31, 2, 7_000_000),
    ]
    fit = report(tmp_path, rows)["observations"][0]["matched_step_fit"]
    assert fit == {"samples": 3, "available": False, "reason": "insufficient samples"}
    fit = report(tmp_path, [*rows, step(4, 50, 3, 2_000_000)])["observations"][0]
    assert fit["matched_step_fit"]["available"] and fit["matched_step_fit"]["r_squared"] < 1


def test_prefill_fit_statistics_and_inclusive_token_threshold(tmp_path):
    rows = [
        step(wall, dt_ms, 1, ctx * 1_000_000, toks=32768, n_dec=0)
        for wall, (ctx, dt_ms) in enumerate([(1, 10), (2, 12), (3, 15), (4, 17)], start=1)
    ]
    rows.append(step(5, 400, 1, 9_000_000, toks=32767, n_dec=0))
    observation = report(tmp_path, rows, role="p", min_prefill_tokens=32768)["observations"][0]
    fit = observation["matched_step_fit"]
    assert observation["matched_step_count"] == 4
    # Least squares: slope 2.4, intercept 7.5, residuals 0.1, -0.3, 0.3, -0.1.
    assert fit["coefficients"]["per_million_context_tokens_ms"] == pytest.approx(2.4)
    assert fit["intercept_ms"] == pytest.approx(7.5)
    assert fit["r_squared"] == pytest.approx(1 - 0.2 / 29)
    assert fit["rmse_ms"] == pytest.approx(math.sqrt(0.2 / 4))


def test_nearly_collinear_predictors_are_reported_unavailable(tmp_path):
    # Context is 3M tokens per request plus 30 tokens on one step: the normal
    # equations' determinant is positive but below the relative threshold.
    rows = [
        step(reqs, 20 + reqs, reqs, 3_000_000 * reqs + (30 if reqs == 5 else 0))
        for reqs in range(1, 6)
    ]
    fit = report(tmp_path, rows)["observations"][0]["matched_step_fit"]
    assert fit == {"samples": 5, "available": False, "reason": "collinear predictors"}


def test_rows_outside_the_population_are_excluded(tmp_path):
    rows = [
        *decode_rows(),
        step(6, 30, 2, 1_000_000, dummy=1),
        step(100, 30, 2, 1_000_000),
        step(7, 30, 2, 1_000_000, n_dec=3),
        step(8, 30, 2, 1_000_000, rank=1),
    ]
    result = report(tmp_path, rows)
    observation = result["observations"][0]
    assert observation["dummy_count"] == 1 and observation["real_step_count"] == 5
    # The window is [start, end); the inconsistent row is malformed.
    assert result["coverage"]["outside_window"] == 1
    assert result["coverage"]["malformed_rows"] == 1
    assert result["coverage"]["unexpected_rank_rows"] == 1
    assert result["coverage"]["observed_ranks"] == ["0"]
    assert [row["rank"] for row in result["observations"]] == ["0"]


def run_tool(name, *args):
    return subprocess.run(
        [sys.executable, "-I", str(WIKI / "utils" / name), *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
    )


def truncated_gzip(path, text):
    path.write_bytes(gzip.compress(text.encode())[: len(gzip.compress(text.encode())) // 2])
    return path


def test_truncated_gzip_inputs_are_command_line_errors(tmp_path):
    rows = [step(wall, 20 + wall % 7, 1 + wall % 5, wall * 1000) for wall in range(1, 4000)]
    text = write_log(tmp_path / "steps-r0-1.csv", rows).read_text()
    log = truncated_gzip(tmp_path / "steps-r0-2.csv.gz", text)
    result = run_tool(
        "step_log_analysis.py", log, "--role", "d", "--start", 0, "--end", 1e9, "--rank", 0
    )
    assert result.returncode == 2 and "Traceback" not in result.stderr
    assert "Compressed file ended" in result.stderr
    record = {
        "metadata": {
            "request_start_ns": 0,
            "request_end_ns": 10**9,
            "benchmark_phase": "profiling",
        },
        "metrics": {},
    }
    export = truncated_gzip(tmp_path / "requests.jsonl.gz", (json.dumps(record) + "\n") * 4000)
    result = run_tool("trace_analysis.py", export, "--latency-unit", "ms")
    assert result.returncode == 2 and "Traceback" not in result.stderr
    assert "Compressed file ended" in result.stderr


def test_end_cohort_token_rates_use_declared_gpus_and_known_cancellation():
    requests = [
        Request(0, 5, False, 100, 20, 1),
        Request(0, 6, None, 300, 40, 1),
        Request(0, 7, False, None, 10, 1),
        Request(0, 8, True, 50, 5, 1),
    ]
    rows = {row["signal"]: row for row in observe_window(requests, 0, 10, gpus=4)}
    noncancelled = rows["client.noncancelled_end_records_token_rate"]
    # A non-cancelled record without lengths leaves that cohort's sum unknown.
    assert noncancelled["possible_records"] == 2
    assert noncancelled["records_with_both_lengths"] == 1
    assert noncancelled["total_tokens_per_second_per_gpu"] is None
    complete = [request for request in requests if request.isl is not None]
    rows = {row["signal"]: row for row in observe_window(complete, 0, 10, gpus=4)}
    assert rows["client.all_end_records_token_rate"]["total_tokens_per_second_per_gpu"] == (
        pytest.approx((100 + 20 + 300 + 40 + 50 + 5) / 10 / 4)
    )
    # Unknown cancellation is not counted as a non-cancelled record.
    assert rows["client.noncancelled_end_records_token_rate"]["records_with_both_lengths"] == 1
    assert rows["client.noncancelled_end_records_token_rate"][
        "output_tokens_per_second_per_gpu"
    ] == pytest.approx(20 / 10 / 4)
