"""Retained-summary replays: declared rank sets, closure tolerance and command-line errors."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

WIKI = Path(__file__).resolve().parents[2] / "inference_wiki"
sys.path.insert(0, str(WIKI / "utils"))

from replay_diagnostics import joined_residence, rank_skew  # noqa: E402

JOINED = (
    WIKI
    / "handoffs/glm-5-2/glm52-pd-residence-c80-c112-closure/content/replay/joined-residence.json"
)


def run_replay(*args):
    return subprocess.run(
        [sys.executable, "-I", str(WIKI / "utils/replay_diagnostics.py"), *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
    )


def write(tmp_path, data, name="joined.json"):
    path = tmp_path / name
    path.write_text(json.dumps(data))
    return path


def drop_rank(point, gauge, keep):
    """Keep the first ranks of one gauge and update every retained sum consistently."""
    record = point["gauges"][gauge]
    record["rank_means"] = record["rank_means"][:keep]
    total = sum(rank["mean"] for rank in record["rank_means"])
    record["sum_rank_means"] = total
    for pair in point["closure"]:
        if pair["gauge"] == gauge:
            pair["sampled_mean"] = total
            pair["absolute_delta"] = total - pair["cohort_demand"]
            pair["relative_delta"] = pair["absolute_delta"] / total


def test_consistently_dropped_ranks_are_rejected(tmp_path):
    data = json.loads(JOINED.read_text())
    edited = copy.deepcopy(data)
    drop_rank(edited["points"][0], "prefill_queue", 7)
    with pytest.raises(ValueError, match=r"has ranks \[0, 1, 2, 3, 4, 5, 6\], expected"):
        joined_residence(write(tmp_path, edited))
    # Without any retained sums to compare, half the ranks are still missing ranks.
    edited = copy.deepcopy(data)
    for point in edited["points"]:
        for gauge in point["gauges"].values():
            gauge["rank_means"] = gauge["rank_means"][:4]
            del gauge["sum_rank_means"]
        for pair in point["closure"]:
            for field in ("sampled_mean", "absolute_delta", "relative_delta"):
                del pair[field]
    with pytest.raises(ValueError, match="has ranks"):
        joined_residence(write(tmp_path, edited))


def test_rank_means_must_match_retained_sums_and_declared_ranks(tmp_path):
    data = json.loads(JOINED.read_text())
    edited = copy.deepcopy(data)
    edited["points"][0]["gauges"]["prefill_queue"]["rank_means"][3]["mean"] += 5
    with pytest.raises(ValueError, match="sum_rank_means"):
        joined_residence(write(tmp_path, edited))
    edited = copy.deepcopy(data)
    ranks = edited["points"][0]["gauges"]["decode_running"]["rank_means"]
    ranks[7] = dict(ranks[6])
    with pytest.raises(ValueError, match="duplicate rank"):
        joined_residence(write(tmp_path, edited))
    edited = copy.deepcopy(data)
    del edited["points"][1]["expected_ranks"]
    with pytest.raises(KeyError, match="expected_ranks"):
        joined_residence(write(tmp_path, edited))
    edited["points"][1]["expected_ranks"] = {"prefill": [0, 0]}
    with pytest.raises(ValueError, match="invalid expected_ranks"):
        joined_residence(write(tmp_path, edited))


def test_declared_tolerance_gives_a_closure_verdict():
    rows, _ = joined_residence(JOINED)
    assert max(abs(row["relative_residual"]) for row in rows) == pytest.approx(0.00704, abs=1e-5)
    assert all(row["expected_ranks"] == list(range(8)) for row in rows)
    assert not any("closes_within_tolerance" in row for row in rows)
    result = run_replay("joined-residence", JOINED, "--tolerance", 0.01)
    assert result.returncode == 0
    report = json.loads(result.stdout)
    assert all(row["closes_within_tolerance"] for row in report["observations"])
    result = run_replay("joined-residence", JOINED, "--tolerance", 0.005)
    assert result.returncode == 1
    verdicts = [row["closes_within_tolerance"] for row in json.loads(result.stdout)["observations"]]
    assert verdicts == [True, False, False, False]


def test_rank_skew_counts_each_snapshot_once(tmp_path):
    source = tmp_path / "occupancy.csv"
    source.write_text(
        "run,elapsed_seconds,rank0,rank1\n"
        "A,1,0.95,0.40\n"
        "A,1,0.95,0.40\n"
        "A,2,0.50,1.50\n"
        "A,3,0.0,0.0\n"
    )
    (row,) = rank_skew(source, 0.9, 0.5)[0]
    assert (row["complete_samples"], row["duplicate_samples"], row["incomplete_samples"]) == (
        2,
        1,
        1,
    )
    assert row["hot_spare_samples"] == 1
    source.write_text("run,elapsed_seconds,rank0,rank1\nA,1,0.95,0.40\nA,1.0,0.90,0.40\n")
    with pytest.raises(ValueError, match="conflicting A snapshot"):
        rank_skew(source, 0.9, 0.5)
    with pytest.raises(ValueError, match="spare < hot"):
        rank_skew(source, 0.5, 0.9)


@pytest.mark.parametrize(
    "content,args,message",
    [
        ("run,elapsed_seconds,rank0\nA,1,0.5\n", ["--hot", 0.5, "--spare", 0.9], "requires"),
        ("rank0,rank1,run,elapsed_seconds\n0.5,0.5\n", [], "missing run identifier"),
        ("rank0,rank1\n0.5,0.5\n", [], "expected run, elapsed_seconds"),
        ("run,elapsed_seconds,rank0\nA,1,0.5\n", ["--tolerance", 0.1], "joined-residence"),
    ],
)
def test_rank_skew_input_errors_are_command_line_errors(tmp_path, content, args, message):
    source = tmp_path / "occupancy.csv"
    source.write_text(content)
    result = run_replay("rank-skew", source, *args)
    assert result.returncode == 2 and "Traceback" not in result.stderr
    assert message in result.stderr


@pytest.mark.parametrize(
    "data,message",
    [
        ({"points": [{"measured_window_seconds": 1, "expected_ranks": {}}]}, "expected_ranks"),
        ({"points": [{"measured_window_seconds": 1}]}, "missing field 'expected_ranks'"),
        ([], "list indices"),
    ],
)
def test_joined_residence_input_errors_are_command_line_errors(tmp_path, data, message):
    result = run_replay("joined-residence", write(tmp_path, data))
    assert result.returncode == 2 and "Traceback" not in result.stderr
    assert message in result.stderr
    result = run_replay("joined-residence", tmp_path / "absent.json")
    assert result.returncode == 2 and "No such file" in result.stderr
