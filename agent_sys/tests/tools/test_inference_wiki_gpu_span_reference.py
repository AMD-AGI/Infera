"""The GLM-5.2 GPU-span replay agrees with its independently calculated references.

Each sample of the Handoff's CPU span replay keeps a `-reference.json` whose `expected` block
was computed from the original trace independently of `profile_spans.py`. The replay must
reproduce every quantity that both define the same way: the event count, window span, summed
duration, device union, idle time, each category's sum and union, and the communication-only
time. The reference's exposed-only span of a non-communication category (the union of all
categories minus the union of the others) and the tool's precedence-based
`exclusive_attribution` are different measures, so they are not compared. The tool prints to
stdout, so nothing is written into the Wiki.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

WIKI = Path(__file__).resolve().parents[2] / "inference_wiki"
REPLAY = WIKI / "handoffs/glm-5-2/glm-sglmain-actual-gpu-span-analysis/content/replay"
SAMPLES = sorted(path.name[: -len("-reference.json")] for path in REPLAY.glob("*-reference.json"))
# The references keep six decimals of a microsecond.
TOLERANCE_US = 1e-3


def replay(sample):
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            str(WIKI / "utils/profile_spans.py"),
            str(REPLAY / f"{sample}.trace.json"),
            "--config",
            str(REPLAY / f"{sample}-config.json"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def test_both_samples_are_present():
    assert SAMPLES == ["actual-early-decode-dp0-verify-step", "actual-warmup-prefill-pp0-gpu-burst"]


@pytest.mark.parametrize("sample", SAMPLES)
def test_replay_matches_independent_reference(sample):
    expected = json.loads((REPLAY / f"{sample}-reference.json").read_text())["expected"]
    report = replay(sample)
    (row,) = report["observations"]

    def close(value):
        return pytest.approx(value, abs=TOLERANCE_US)

    assert report["coverage"]["selected_device_events"] == expected["event_count"]
    assert row["window"]["end"] - row["window"]["start"] == close(expected["window_span_us"])
    assert sum(row["summed_device_spans"].values()) == close(expected["summed_duration_us"])
    assert row["device_union_busy"] == close(expected["gpu_union_us"])
    assert row["device_union_idle"] == close(expected["gpu_idle_us"])
    assert row["unknown_stream_elapsed"] == 0
    assert row["duration_closure_residual"] == close(0)
    categories = expected["categories"]
    assert set(row["summed_device_spans"]) == set(categories)
    for name, values in categories.items():
        assert row["summed_device_spans"][name] == close(values["summed_duration_us"]), name
        assert row["category_union_spans"][name] == close(values["union_us"]), name
    communication = categories["communication"]["exposed_only_us"]
    assert row["communication_only_elapsed"] == close(communication)
    assert row["exclusive_attribution"]["communication"] == close(communication)
