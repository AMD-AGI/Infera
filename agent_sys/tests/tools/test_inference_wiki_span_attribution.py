"""Device-span attribution: exact integer timestamps, coverage and declared precedence."""

import json
import sys
from pathlib import Path

import pytest

WIKI = Path(__file__).resolve().parents[2] / "inference_wiki"
sys.path.insert(0, str(WIKI / "utils"))

from profile_spans import analyze  # noqa: E402


def kernel(ts, dur, name="compute", tid=1, **fields):
    return {
        "ph": "X",
        "cat": "kernel",
        "pid": 0,
        "tid": tid,
        "name": name,
        "ts": ts,
        "dur": dur,
        **fields,
    }


def config(**overrides):
    base = {
        "scope": "test",
        "timestamp_unit": "us",
        "device_pids": [0],
        "device_categories": ["kernel"],
        "stream_field": "tid",
        "main_streams": [1],
        "windows": [{"id": "step", "start": 0, "end": 10}],
        "rules": [
            {"category": "compute", "pattern": "compute"},
            {"category": "communication", "pattern": "collective", "communication": True},
        ],
    }
    return {**base, **overrides}


def observe(tmp_path, events, **overrides):
    path = tmp_path / "trace.json"
    path.write_text(json.dumps({"traceEvents": events}))
    report = analyze(path, config(**overrides))
    return report["observations"][0], report["coverage"]


def test_integer_epoch_nanoseconds_stay_exact(tmp_path):
    """Float64 would round these timestamps to 256 ns and inflate busy time by 2.4%."""
    base = 1_798_452_404_123_456_789
    events = [kernel(base + 1500 * index, 1000) for index in range(1000)]
    window = {"id": "w", "start": base, "end": base + 1_500_000}
    row, _ = observe(tmp_path, events, timestamp_unit="ns", windows=[window])
    assert row["device_union_busy"] == 1_000_000
    assert row["device_union_idle"] == 500_000
    assert row["summed_device_spans"] == {"compute": 1_000_000}
    assert row["duration_closure_residual"] == 0


def test_zero_duration_events_in_a_window_have_their_own_count(tmp_path):
    events = [
        kernel(0, 10),
        kernel(5.0, 0),
        kernel(5.1, 0),
        kernel(5.2, 0),
        kernel(12, 0),
        kernel(100, 5),
    ]
    row, coverage = observe(tmp_path, events, windows=[{"id": "w", "start": 0, "end": 12}])
    assert coverage == {
        "selected_device_events": 1,
        "zero_duration_in_window": 3,
        "outside_window": 2,
    }
    assert row["exclusive_attribution"] == {"compute": 10, "idle": 2}


def test_main_stream_precedes_communication_and_category_order(tmp_path):
    events = [kernel(0, 10, "collective", tid=1), kernel(0, 10, "compute", tid=2)]
    row, _ = observe(tmp_path, events)
    assert row["exclusive_attribution"]["communication"] == 10
    assert not row["exclusive_attribution"].get("compute")
    assert row["communication_only_elapsed"] == 0
    # Within one stream the first declared category wins, not the alphabetical one.
    rules = [{"category": "zeta", "pattern": "zeta"}, {"category": "alpha", "pattern": "alpha"}]
    events = [kernel(0, 10, "alpha_gemm"), kernel(0, 10, "zeta_gemm")]
    row, _ = observe(tmp_path, events, rules=rules)
    assert row["exclusive_attribution"]["zeta"] == 10
    assert not row["exclusive_attribution"].get("alpha")


def test_unknown_stream_time_includes_overlap_with_known_streams(tmp_path):
    unknown = kernel(0, 10)
    del unknown["tid"]
    row, coverage = observe(
        tmp_path, [unknown, kernel(5, 10)], windows=[{"id": "w", "start": 0, "end": 15}]
    )
    assert coverage["unknown_stream"] == 1
    assert row["unknown_stream_elapsed"] == 10


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"device_pids": [0, 1]}, "explicitly"),
        ({"windows": [{"id": "w", "start": 5, "end": 5}]}, "positive interval"),
        (
            {"windows": [{"id": "w", "start": 0, "end": 5}, {"id": "w", "start": 5, "end": 9}]},
            "unique",
        ),
        ({"rules": [{"category": "idle", "pattern": "compute"}]}, "idle or unclassified"),
    ],
)
def test_invalid_configurations_are_rejected(tmp_path, overrides, message):
    with pytest.raises(ValueError, match=message):
        observe(tmp_path, [kernel(0, 10)], **overrides)


def test_trace_events_need_delimiters(tmp_path):
    path = tmp_path / "trace.json"
    path.write_text(
        '{"traceEvents": [' + json.dumps(kernel(0, 4)) + json.dumps(kernel(5, 4)) + "]}"
    )
    with pytest.raises(ValueError, match="delimiter"):
        analyze(path, config())
