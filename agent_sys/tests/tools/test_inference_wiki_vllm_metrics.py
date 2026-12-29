"""The vLLM server-metric reader keeps label-split series of one metric apart."""

import json
import sys
from pathlib import Path

import pytest

WIKI = Path(__file__).resolve().parents[2] / "inference_wiki"
SWEEP = WIKI / "handoffs/deepseek-v4-1-flash/dsv41-original-pd-queue-sweep"
sys.path.insert(0, str(WIKI / "utils"))

from vllm_metrics import analyze  # noqa: E402

DURATION = "router.infera_request_duration_seconds"


def signals(report):
    return {row["signal"]: row for row in report["observations"]}


def test_retained_c768_router_duration_is_reported_per_outcome():
    """The retained export has one ok and one empty stream_failed row for the router."""
    mapping = json.loads((SWEEP / "content/replay/c768-mapping.json").read_text())
    report = signals(
        analyze(SWEEP / "content/items/artifacts/052-server_metrics_export.csv", mapping)
    )
    assert DURATION not in report
    ok = report[DURATION + "{outcome=ok}"]
    assert ok["series_labels"] == {"outcome": "ok"}
    assert ok["duplicate_ranks"] == [] and ok["complete_rank_coverage"]
    assert ok["count"] == 53690
    assert ok["mean"] == pytest.approx(2470358.0567 / 53690)
    failed = report[DURATION + "{outcome=stream_failed}"]
    assert failed["duplicate_ranks"] == []
    assert failed["rank_values"]["192.0.2.1:28000/aggregate"]["count"] == 0
    assert not [name for name, row in report.items() if row.get("duplicate_ranks")]
    # The published P and D residence values do not depend on the router series.
    assert report["d.running_residence"]["estimated_residence_seconds"] == pytest.approx(
        28.348, abs=0.002
    )


def test_labels_within_a_rank_split_series_and_true_repeats_stay_duplicates(tmp_path):
    source = tmp_path / "metrics.csv"
    source.write_text(
        "Endpoint,Type,Metric,engine,model_name,reason,avg\n"
        "P,gauge,vllm:num_requests_waiting,0,m,capacity,3\n"
        "P,gauge,vllm:num_requests_waiting,0,m,deferred,5\n"
        "P,gauge,vllm:num_requests_waiting,1,m,capacity,1\n"
        "P,gauge,vllm:num_requests_waiting,1,m,deferred,2\n"
        "D,gauge,vllm:num_requests_running,0,m,,8\n"
        "E,gauge,vllm:num_requests_running,0,n,,4\n"
        "Endpoint,Type,Metric,outcome,count,sum,count_rate,buckets\n"
        "R,histogram,infera_request_duration_seconds,ok,8,16,2,+Inf=8\n"
        "R,histogram,infera_request_duration_seconds,ok,8,16,2,+Inf=8\n"
        "R,histogram,infera_request_duration_seconds,stream_failed,2,10,1,+Inf=2\n"
    )
    mapping = {
        "boundary": {"window": "test"},
        "endpoints": {
            "P": {"role": "p", "ranks": ["0", "1"]},
            "D": {"role": "d", "ranks": ["0"]},
            "E": {"role": "d", "ranks": ["0"]},
            "R": {"role": "router", "ranks": ["aggregate"]},
        },
    }
    report = signals(analyze(source, mapping))
    capacity = report["p.vllm:num_requests_waiting{reason=capacity}"]
    assert capacity["complete_rank_coverage"] and capacity["mean_sum"] == 4
    assert report["p.vllm:num_requests_waiting{reason=deferred}"]["mean_sum"] == 7
    # No pooled waiting population is invented from the split series.
    assert report["p.waiting_residence"]["mean_occupancy_requests"] is None
    # A label that differs only between endpoints does not split the metric.
    running = report["d.vllm:num_requests_running"]
    assert "series_labels" not in running and running["mean_sum"] == 12
    repeated = report[DURATION + "{outcome=ok}"]
    assert repeated["duplicate_ranks"] == ["R/aggregate"] and repeated["count"] is None
    failed = report[DURATION + "{outcome=stream_failed}"]
    assert failed["duplicate_ranks"] == [] and failed["count"] == 2 and failed["mean"] == 5
