# SPDX-License-Identifier: Apache-2.0
"""CPU regression checks for the expert diagnostic inputs and recovery contract."""

# Module imports follow the standalone CLI utility path setup below.
# ruff: noqa: E402

import gzip
import json
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

UTILS = Path(__file__).resolve().parents[1]
WIKI = UTILS.parent
sys.path.insert(0, str(UTILS))

from compare_measurements import analyze as compare_measurements
from metrics_sampler import main as run_sampler
from metrics_sampler import sample_metrics
from profile_spans import analyze as profile_spans
from profile_spans import trace_events
from replay_diagnostics import joined_residence, rank_skew
from residence import counter_observations
from residence import main as run_residence
from route_records import (
    MISSING_HANDOFF_TAG,
    validate_missing_handoffs,
    validate_routes,
)
from step_log_analysis import analyze as step_log_analysis
from trace_analysis import Request, observe_window
from vllm_metrics import analyze as vllm_metrics

VALIDATOR = Draft202012Validator(
    json.loads((WIKI / "tasks/diagnostic-observations.schema.json").read_text())
)


def signals(report):
    VALIDATOR.validate(report)
    return {row["signal"]: row for row in report["observations"]}


def test_original_vllm_export_closes_actual_decode_residence():
    handoff = WIKI / "handoffs/deepseek-v4-1-flash/dsv41-original-pd-queue-sweep"
    manifest = json.loads((handoff / "SOURCE.json").read_text())
    artifact = next(
        row["public_path"]
        for row in manifest["source_files"]
        if "pd1p1d-c768-" in row["source_path"]
        and row["source_path"].endswith("server_metrics_export.csv")
    )
    mapping = json.loads((handoff / "content/replay/c768-mapping.json").read_text())
    report = signals(vllm_metrics(handoff / artifact, mapping))
    assert report["p.waiting_residence"]["observed_histogram_mean_seconds"] == pytest.approx(
        15.396, abs=0.002
    )
    assert report["d.running_residence"]["estimated_residence_seconds"] == pytest.approx(
        28.348, abs=0.002
    )
    assert report["d.running_residence"]["observed_histogram_mean_seconds"] == pytest.approx(
        28.248, abs=0.002
    )
    assert report["p.vllm:request_queue_time_seconds"]["complete_rank_coverage"]


def test_vllm_export_missing_rank_and_router_mirror(tmp_path):
    source = tmp_path / "metrics.csv"
    source.write_text(
        "Endpoint,Type,Metric,engine,avg\n"
        "P,gauge,vllm:num_requests_waiting,0,4\n"
        "D,gauge,vllm:num_requests_running,0,8\n"
        "R,gauge,vllm:num_requests_running,0,100\n"
        "Endpoint,Type,Metric,engine,count,sum,count_rate,buckets\n"
        "P,histogram,vllm:request_queue_time_seconds,0,8,16,2,+Inf=8\n"
        "D,histogram,vllm:request_decode_time_seconds,0,8,24,2,+Inf=8\n"
    )
    mapping = {
        "boundary": {"window": "test"},
        "endpoints": {
            "P": {"role": "p", "ranks": ["0", "1"]},
            "D": {"role": "d", "ranks": ["0"]},
            "R": {"role": "router", "ranks": ["aggregate"]},
        },
    }
    report = vllm_metrics(source, mapping)
    observed = signals(report)
    assert observed["p.waiting_residence"]["estimated_residence_seconds"] is None
    assert observed["d.running_residence"]["estimated_residence_seconds"] == 4
    assert report["coverage"]["router_worker_mirror"] == 1
    mapping["endpoints"]["P"]["ranks"] = "01"
    with pytest.raises(ValueError, match="rank mapping"):
        vllm_metrics(source, mapping)


def test_sampler_preserves_invalid_vllm_scrape_and_recovers(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from io import BytesIO

    output = tmp_path / "metrics.tsv"
    bodies = iter(
        [
            b'vllm:num_requests_waiting_by_reason{engine="0"} 3',
            b'vllm:num_requests_running{engine="1"} 12',
        ]
    )
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda *a, **kw: nullcontext(BytesIO(next(bodies)))
    )
    clock = iter(range(6))
    monkeypatch.setattr("time.monotonic", lambda: next(clock))
    monkeypatch.setattr("time.sleep", lambda _: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "metrics_sampler.py",
            str(output),
            "4",
            "1",
            "decode=http://example.invalid",
            "--engine",
            "vllm",
        ],
    )
    assert run_sampler() == 0
    failed, recovered = output.read_text().splitlines()
    assert failed.endswith("\tdecode\t-\t_error\tValueError")
    assert recovered.endswith("\tdecode\t1\tnum_requests_running\t12.0")


@pytest.mark.parametrize("suffix", [".tsv", ".tsv.gz"])
def test_vllm_nested_rate_and_rank_population(tmp_path, monkeypatch, suffix):
    source = tmp_path / ("metrics" + suffix)
    output = tmp_path / "residence.json"
    nested = 'num_requests_waiting_by_reason[reason="capacity"]'
    rows = []
    for t in (100, 110):
        for rank in (0, 1):
            rows.append(f"{t}\tdecode\t{rank}\t{nested}\t2")
            rows.append(f"{t}\tdecode\t{rank}\tnum_requests_running\t4")
            rows.append(f"{t}\tdecode\t{rank}\trequest_decode_time_seconds_sum\t{t}")
        # The count counter is missing a rank for the entire window.
        rows.append(f"{t}\tdecode\t0\trequest_decode_time_seconds_count\t{t}")
    payload = "\n".join(rows).encode()
    source.write_bytes(gzip.compress(payload) if suffix.endswith(".gz") else payload)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "residence.py",
            str(source),
            "1970-01-01",
            "00:01:40",
            "00:01:50",
            "1",
            "--engine",
            "vllm",
            "--rate",
            f"decode.{nested}=2",
            "--json",
            str(output),
        ],
    )
    assert run_residence() == 0
    report = signals(json.loads(output.read_text()))
    assert report[f"decode.{nested}"]["residence_seconds"] == 2
    assert report["decode.request_decode_time_seconds_count.delta"]["complete_samples"] == 0
    assert report["decode.num_requests_running"]["residence_seconds"] is None
    assert "decode.decode_histogram_mean" not in report


def test_live_vllm_rank_labels_and_counter_reset():
    metrics = sample_metrics(
        'vllm:num_requests_waiting{engine="0"} 4\n'
        'vllm:num_requests_waiting{engine="1"} 7\n'
        'vllm:num_requests_waiting_by_reason{engine="0",reason="deferred"} 2\n',
        "engine",
        "vllm",
    )
    assert metrics[("0", "num_requests_waiting")] == 4
    assert metrics[("1", "num_requests_waiting")] == 7
    assert metrics[("0", 'num_requests_waiting_by_reason[reason="deferred"]')] == 2
    snapshots = {
        ("decode", "request_queue_time_seconds_count"): {
            0: {"0": 100, "1": 50},
            10: {"0": 105, "1": 55},
            20: {"0": 3, "1": 60},
        }
    }
    observation = counter_observations(snapshots, {"decode": {"0", "1"}})[0]
    assert observation["counter_reset"] and observation["delta"] is None
    snapshots[("decode", "request_queue_time_seconds_count")].update(
        {15: {"0": 3}, 20: {"0": 110, "1": 60}}
    )
    observation = counter_observations(snapshots, {"decode": {"0", "1"}})[0]
    assert observation["counter_reset"] and observation["delta"] is None


def test_step_fit_keeps_matched_load_and_deduplicates_overlapping_exports(tmp_path):
    header = "#S,wall,dt_ms,cpu_ms,rank,dummy,reqs,toks,n_dec,n_new,n_big,n_preempted,mode,desc_toks,ctx_sum\n"
    rows = [
        f"S,{i},{20 + 2 * r + 3 * c},1,0,0,{r},{r * 3},{r},0,0,0,FULL,{r * 3},{c * 1000000}\n"
        for i, (r, c) in enumerate([(1, 1), (2, 1), (1, 2), (3, 2), (4, 1)], start=1)
    ]
    rows.append("S,6,500,1,0,0,3,9,2,1,0,0,NONE,9,2000000\n")
    first = tmp_path / "first.csv"
    second = tmp_path / "overlap.csv"
    first.write_text(header + "".join(rows) + rows[1])
    second.write_text(header + rows[0])
    report = step_log_analysis(
        [first, second], role="d", start=0, end=10, expected_ranks=["0", "1"]
    )
    observation = report["observations"][0]
    fit = observation["matched_step_fit"]
    assert observation["matched_step_count"] == 5
    assert fit["intercept_ms"] == pytest.approx(20)
    assert fit["coefficients"]["per_request_ms"] == pytest.approx(2)
    assert fit["coefficients"]["per_million_context_tokens_ms"] == pytest.approx(3)
    assert report["coverage"]["duplicate_rows"] == 2
    assert report["coverage"]["missing_ranks"] == ["1"]
    with pytest.raises(ValueError, match="no steps"):
        step_log_analysis([first], role="d", start=0, end=10, expected_ranks=["1"])


def test_profile_exclusive_duration_and_streaming_boundary(tmp_path):
    source = tmp_path / "trace.json"
    events = [
        {"ph": "X", "cat": "kernel", "pid": 0, "tid": 1, "name": "compute", "ts": 0, "dur": 8},
        {"ph": "X", "cat": "kernel", "pid": 0, "tid": 2, "name": "collective", "ts": 5, "dur": 5},
    ]
    source.write_text(json.dumps({"traceEvents": events, "metadata": "x" * 80000}))
    assert list(trace_events(source)) == events
    config = {
        "scope": "test",
        "timestamp_unit": "us",
        "device_pids": [0],
        "device_categories": ["kernel"],
        "stream_field": "tid",
        "main_streams": [1],
        "windows": [{"id": "step", "start": 0, "end": 12}],
        "rules": [
            {"category": "compute", "pattern": "compute"},
            {"category": "communication", "pattern": "collective", "communication": True},
        ],
    }
    row = profile_spans(source, config)["observations"][0]
    assert row["device_union_busy"] == 10
    assert row["device_union_idle"] == 2
    assert row["communication_only_elapsed"] == 2
    assert row["exclusive_attribution"] == {"communication": 2, "compute": 8, "idle": 2}
    assert row["duration_closure_residual"] == 0
    config["rules"][0]["communication"] = "false"
    with pytest.raises(ValueError, match="boolean communication"):
        profile_spans(source, config)
    config["rules"][0]["communication"] = False
    config["windows"] = [
        {"id": "left", "start": -2, "end": 0},
        {"id": "right", "start": 10, "end": 12},
    ]
    with pytest.raises(ValueError, match="no selected device spans"):
        profile_spans(source, config)


def test_warmed_bracket_with_drift_ignores_first_round():
    arms = [
        {
            "id": name,
            "arm": name[0],
            "score": score,
            "prewarmed": warmed,
            "valid": True,
            "midpoint": t,
        }
        for name, score, warmed, t in [
            ("A0", 50, False, 0),
            ("A1", 100, True, 10),
            ("B1", 120, True, 20),
            ("A2", 110, True, 40),
        ]
    ]
    result = compare_measurements(
        {
            "boundary": {"unit": "tokens/s"},
            "cohorts": [{"id": "node-1", "context": "matched", "arms": arms}],
        },
        Path("source.json"),
    )
    observation = result["observations"][0]
    assert observation["excluded_arms"] == ["A0"]
    assert observation["comparisons"][0]["reference_score"] == pytest.approx(100 + 10 / 3)
    assert observation["comparisons"][0]["control_drift"] == pytest.approx(0.1)
    cohort = {"id": "node", "context": "matched", "arms": arms}
    data = {"boundary": {"unit": "tokens/s"}, "cohorts": [cohort]}
    arms[-1]["midpoint"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        compare_measurements(data, Path("source.json"))
    arms[-1]["id"] = arms[1]["id"]
    with pytest.raises(ValueError, match="duplicate physical run"):
        compare_measurements(data, Path("source.json"))


def test_missing_length_and_original_joined_residence(tmp_path):
    requests = [Request(0, 2, False, None, None, 1), Request(0, 2, False, 10, 2, 1)]
    report = {row["signal"]: row for row in observe_window(requests, 0, 2, 1)}
    assert report["client.all_end_records_token_rate"]["total_tokens_per_second_per_gpu"] is None
    path = (
        WIKI
        / "handoffs/glm-5-2/glm52-pd-residence-c80-c112-closure/content/replay/joined-residence.json"
    )
    rows, _ = joined_residence(path)
    c80 = next(
        row for row in rows if row["concurrency"] == 80 and row["stage"] == "prefill/queue_ms"
    )
    assert c80["expected_occupancy"] == pytest.approx(14.947520139883272)
    assert c80["sampled_occupancy"] == pytest.approx(14.965807174887892)
    edited = json.loads(path.read_text())
    edited["points"][0]["gauges"]["prefill_queue"]["rank_means"].pop()
    tampered = tmp_path / "missing-rank.json"
    tampered.write_text(json.dumps(edited))
    with pytest.raises(ValueError, match="has ranks"):
        joined_residence(tampered)


def test_original_rank_skew_replay():
    handoff = WIKI / "handoffs/glm-5-2/glm52-router-decode-token-demand"
    manifest = json.loads((handoff / "SOURCE.json").read_text())
    artifact = next(
        row["public_path"]
        for row in manifest["source_files"]
        if row["source_path"].endswith("decode-occupancy.csv")
        and row["public_path"].endswith(".csv")
    )
    rows, _ = rank_skew(handoff / artifact, 0.90, 0.50)
    by_run = {row["run"]: row for row in rows}
    assert by_run["A0"]["complete_samples"] == 1272
    assert by_run["R2"]["complete_samples"] == 1275
    assert by_run["A0"]["mean_snapshot_rank_cv"] == pytest.approx(0.444832464)
    assert by_run["R2"]["mean_snapshot_rank_cv"] == pytest.approx(0.184087170)
    assert (by_run["A0"]["hot_spare_samples"], by_run["R2"]["hot_spare_samples"]) == (38, 0)


def test_recovery_inventory_matches_tagged_experience(tmp_path):
    (tmp_path / "graph").mkdir()
    path = tmp_path / "graph/missing-handoffs.json"
    source = {"path": "source.json", "locator": "original-run", "description": "measured"}
    routes = {
        "route": {
            "experiences": [{"id": "positive", "source": source, "tags": [MISSING_HANDOFF_TAG]}]
        }
    }
    with pytest.raises(ValueError, match="recovery inventory|require graph"):
        validate_missing_handoffs(routes, tmp_path)
    record = {
        "relationship": "route",
        "experience": "positive",
        "source": source,
        "run": "original-run",
        "missing": ["raw deployment"],
        "checked": ["pinned source"],
    }
    path.write_text(json.dumps({"schema_version": 1, "records": [record]}))
    validate_missing_handoffs(routes, tmp_path)
    record["source"] = {"path": "different"}
    path.write_text(json.dumps({"schema_version": 1, "records": [record]}))
    with pytest.raises(ValueError, match="source mismatch"):
        validate_missing_handoffs(routes, tmp_path)


def test_released_source_only_experience_requires_explicit_missing_tag():
    route = json.loads((WIKI / "graph/routes/decode-full-graph-coverage.json").read_text())
    route["tags"].remove(MISSING_HANDOFF_TAG)
    route["experiences"][0]["tags"].remove(MISSING_HANDOFF_TAG)
    with pytest.raises(
        ValueError, match="source-only experience requires evidence:handoff-missing"
    ):
        validate_routes({route["id"]: route}, WIKI)
