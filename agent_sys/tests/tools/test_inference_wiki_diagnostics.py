"""CPU checks of Wiki diagnostic reports and retained experimental summaries."""

import copy
import gzip
import json
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

WIKI = Path(__file__).resolve().parents[2] / "inference_wiki"
SCHEMA = json.loads((WIKI / "tasks/diagnostic-observations.schema.json").read_text())
VALIDATOR = Draft202012Validator(SCHEMA)


def run_tool(name, *args, check=True):
    return subprocess.run(
        [sys.executable, "-I", str(WIKI / "utils" / name), *map(str, args)],
        check=check,
        capture_output=True,
        text=True,
    )


def signals(report):
    VALIDATOR.validate(report)
    return {row["signal"]: row for row in report["observations"]}


def request(start, end, ttft, isl, osl, cancelled=False, phase="profiling"):
    return {
        "metadata": {
            "request_start_ns": start * 10**9,
            "request_end_ns": end * 10**9,
            "benchmark_phase": phase,
            "was_cancelled": cancelled,
        },
        "metrics": {
            "time_to_first_token": {"value": ttft},
            "input_sequence_length": {"value": isl},
            "output_sequence_length": {"value": osl},
        },
    }


def test_trace_arrival_end_cohorts_and_context_integral(tmp_path):
    # Deliberately synthetic export with an ongoing request, a warmup and
    # a malformed line. The observation arithmetic must stay reproducible.
    source = tmp_path / "profile_export.jsonl"
    rows = [
        request(0, 10, 2000, 100, 20),
        request(5, 15, 1000, 200, 30, True),
        request(0, 4, 500, 10, 1, phase="warmup"),
    ]
    source.write_text("\n".join(map(json.dumps, rows)) + "\nmalformed\n")
    result = run_tool(
        "trace_analysis.py", source, "--latency-unit", "ms", "--start", 0, "--end", 10
    )
    report = json.loads(result.stdout)
    by_signal = signals(report)

    assert by_signal["client.arrivals"]["count"] == 2
    assert by_signal["client.ends"]["count"] == 1
    assert by_signal["client.ends"]["non_cancelled"] == 1
    assert by_signal["client.isl"]["p90"] == 200
    assert by_signal["client.osl"]["samples"] == 1
    assert by_signal["client.in_flight"]["time_weighted_mean"] == pytest.approx(1.5)
    assert by_signal["client.decode_concurrency"]["time_weighted_mean"] == pytest.approx(1.2)
    assert by_signal["client.decode_context"]["time_weighted_sum_context"] == pytest.approx(
        (880 + 800 + 30 * 8 / 9) / 10
    )
    assert report["coverage"]["malformed"] == 1
    assert report["coverage"]["outside_phase"] == 1


def test_trace_bins_and_missing_fields(tmp_path):
    source = tmp_path / "profile_export.jsonl.gz"
    rows = [
        request(0, 10, 2, 100, 20),
        request(10, 20, 2, 200, None, None),
        request(11, 20, 10, 100, 10, True),
        request(15, 14, 1, 100, 1),
    ]
    with gzip.open(source, "wt") as stream:
        stream.write("\n".join(map(json.dumps, rows)) + "\n")
    result = run_tool("trace_analysis.py", source, "--latency-unit", "s", "--bin-seconds", 10)
    report = json.loads(result.stdout)
    by_signal = signals(report)

    # The end at the bin boundary belongs to exactly the first bin. The
    # final end event is retained under the inferred overall window.
    bin_signals = [
        {item["signal"]: item for item in bin_report["observations"]}
        for bin_report in report["bins"]
    ]
    assert [row["client.ends"]["count"] for row in bin_signals] == [1, 2]
    assert [row["client.arrivals"]["count"] for row in bin_signals] == [1, 2]
    assert by_signal["client.ends"]["count"] == 3
    assert by_signal["client.ends"]["unknown_cancellation"] == 1
    assert by_signal["client.ends"]["cancelled"] == 1
    assert by_signal["client.ttft"]["samples"] == 2
    assert by_signal["client.osl"]["samples"] == 2
    assert by_signal["client.decode_context"]["coverage"] == {
        "decode_request_seconds": 16,
        "length_known_request_seconds": 8,
    }
    assert report["coverage"]["invalid_interval"] == 1
    assert report["coverage"]["invalid_ttft"] == 1


def test_queue_json_rank_coverage_and_boundary_rate(tmp_path):
    source = tmp_path / "metrics.tsv"
    source.write_text(
        "100\tdecode\t0\tnum_running_reqs\t4\n"
        "100\tdecode\t1\tnum_running_reqs\t8\n"
        "105\tdecode\t0\tnum_running_reqs\t4\n"
        "110\tdecode\t-\t_error\tTimeoutError\n"
    )
    output = tmp_path / "observations.json"
    run_tool(
        "residence.py",
        source,
        "1970-01-01",
        "00:01:00",
        "00:02:00",
        2,
        "--expect-ranks",
        "decode=0,1",
        "--rate",
        "decode.num_running_reqs=3",
        "--json",
        output,
    )
    report = json.loads(output.read_text())
    by_signal = signals(report)
    running = by_signal["decode.num_running_reqs"]

    assert running["complete_scrapes"] == 1
    assert running["total_scrapes"] == 3
    assert running["mean_occupancy_requests"] == 12
    assert running["crossing_rate_per_second"] == 3
    assert running["residence_seconds"] == 4
    assert running["rank_mean_occupancy_requests"] == {"0": 4, "1": 8}
    assert by_signal["decode.num_decode_transfer_queue_reqs"]["residence_seconds"] is None
    assert report["coverage"]["scrapes"]["decode"]["interval_seconds_min"] == 5
    assert report["coverage"]["scrapes"]["decode"]["interval_seconds_max"] == 5


def test_queue_failure_preserves_missing_population_report(tmp_path):
    source = tmp_path / "metrics.tsv"
    source.write_text("100\tdecode\t0\tnum_running_reqs\t4\n")
    output = tmp_path / "observations.json"
    result = run_tool(
        "residence.py",
        source,
        "1970-01-01",
        "00:01:00",
        "00:02:00",
        2,
        "--expect-ranks",
        "decode=0,1",
        "--json",
        output,
        check=False,
    )
    assert result.returncode == 2
    report = json.loads(output.read_text())
    running = signals(report)["decode.num_running_reqs"]
    assert running["complete_scrapes"] == 0
    assert running["total_scrapes"] == 1
    assert running["residence_seconds"] is None
    assert report["coverage"]["missing_roles"] == ["decode"]


def test_archived_glm_queue_closure_arithmetic():
    source = (
        WIKI / "handoffs/_pd-archive/assets/handbook/handoffs/bottleneck-localization/README.md"
    )
    report = json.loads(run_tool("replay_diagnostics.py", "closure", source).stdout)
    VALIDATOR.validate(report)
    assert report["boundary"]["mode"] == "retained-summary-replay"
    rows = report["observations"]
    assert {row["signal"] for row in rows} == {"client.decode_duration_vs_running_residence"}
    assert [row["closure_residual_seconds"] for row in rows] == pytest.approx(
        [-0.16, -0.05, 0.13, -0.28, -0.22, 0.14]
    )
    assert rows[0]["implied_running_occupancy_requests"] == 14.34
    assert "Raw sampler and request records" in report["limitations"][0]


def test_archived_c320_load_shape_replay():
    source = WIKI / "handoffs/deepseek-v4-1-flash/dsv41-c320-load-shapes/content/items/text.json"
    report = json.loads(run_tool("replay_diagnostics.py", "load-shapes", source).stdout)
    by_signal = signals(report)
    assert report["boundary"]["mode"] == "retained-summary-replay"
    assert by_signal["decode.running_per_rank"]["lines"] == 2594
    assert by_signal["decode.running_per_rank"]["share"]["20-40"] == pytest.approx(0.953)
    assert by_signal["decode.context_length"]["p50"] == 125545
    assert by_signal["decode.verify_rows"]["values"]["40"] == 240
    assert by_signal["decode.verify_rows"]["attention_dp_ranks"] == 4
    assert "source trace and log lines are external" in report["limitations"][0]


def test_diagnostic_schema_requires_identity_and_evidence():
    Draft202012Validator.check_schema(SCHEMA)
    report = {
        "schema_version": 1,
        "task": "trace-analysis",
        "boundary": {"start_epoch_s": 0, "end_epoch_s": 10},
        "sources": ["synthetic parser fixture"],
        "observations": [{"signal": "client.ends", "count": 1}],
        "limitations": ["Synthetic contract check"],
    }
    VALIDATOR.validate(report)
    for field in ("sources", "task", "boundary", "limitations", "schema_version"):
        invalid = copy.deepcopy(report)
        del invalid[field]
        assert not VALIDATOR.is_valid(invalid)
    assert not VALIDATOR.is_valid({**report, "schema_version": 2})
    assert not VALIDATOR.is_valid({**report, "sources": []})
    assert not VALIDATOR.is_valid({**report, "observations": [{"count": 1}]})
