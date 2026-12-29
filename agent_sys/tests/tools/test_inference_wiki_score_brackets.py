"""A/B/A score comparisons: nearest warmed bracket, per-comparison time weighting."""

import sys
from pathlib import Path

import pytest

WIKI = Path(__file__).resolve().parents[2] / "inference_wiki"
sys.path.insert(0, str(WIKI / "utils"))

from compare_measurements import analyze  # noqa: E402


def arm(name, score, midpoint=None, **flags):
    row = {"id": name, "arm": name[0], "score": score, "prewarmed": True, "valid": True}
    if midpoint is not None:
        row["midpoint"] = midpoint
    return {**row, **flags}


def compare(*arms):
    data = {
        "boundary": {"unit": "tokens/s"},
        "cohorts": [{"id": "c", "context": "m", "arms": list(arms)}],
    }
    return analyze(data, Path("comparisons.json"))["observations"][0]


def test_excluded_arm_without_midpoint_keeps_time_interpolation():
    observation = compare(
        arm("A0", 50, prewarmed=False),
        arm("A1", 100, 10),
        arm("B1", 120, 20),
        arm("A2", 110, 40),
    )
    (comparison,) = observation["comparisons"]
    assert observation["excluded_arms"] == ["A0"]
    assert comparison["time_weighted"] and comparison["missing_midpoints"] == []
    assert comparison["bracket_interpolation_fraction"] == pytest.approx(1 / 3)
    assert comparison["reference_score"] == pytest.approx(100 + 10 / 3)


def test_each_comparison_uses_only_its_own_bracket_midpoints():
    observation = compare(
        arm("A1", 100, 10),
        arm("B1", 120, 20),
        arm("A2", 110, 40),
        arm("B2", 130, 50),
        arm("A3", 90),
    )
    first, second = observation["comparisons"]
    assert first["time_weighted"] and first["reference_score"] == pytest.approx(100 + 10 / 3)
    assert not second["time_weighted"] and second["missing_midpoints"] == ["A3"]
    assert second["bracket_interpolation_fraction"] == 0.5
    assert second["reference_score"] == 100


def test_candidate_is_bracketed_by_the_nearest_qualifying_controls():
    observation = compare(
        arm("A1", 90, 0),
        arm("A2", 100, 10),
        arm("A3", 1, 15, valid=False),
        arm("B1", 120, 20),
        arm("A4", 0, 25),
        arm("A5", 110, 30),
    )
    (comparison,) = observation["comparisons"]
    assert comparison["controls"] == ["A2", "A5"]
    assert observation["excluded_arms"] == ["A3", "A4"]
    assert comparison["reference_score"] == pytest.approx(105)
    assert comparison["control_drift"] == pytest.approx(0.1)


def test_arms_must_be_in_measured_time_order():
    with pytest.raises(ValueError, match="strict measured time order"):
        compare(arm("A1", 100, 20), arm("B1", 120, 10), arm("A2", 110, 30))
