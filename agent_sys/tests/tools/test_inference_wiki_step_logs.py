"""Step-log analysis follows the recorder's file names and one instance per directory."""

import gzip
import re
import sys
from fnmatch import fnmatch
from pathlib import Path

import pytest

WIKI = Path(__file__).resolve().parents[2] / "inference_wiki"
sys.path.insert(0, str(WIKI / "utils"))

from step_log_analysis import analyze  # noqa: E402

# Header written by the source vpd_steplog.py recorder.
HEADER = (
    "#S,wall,dt_ms,cpu_ms,rank,dummy,reqs,toks,maxq,n_dec,n_small,n_big,big_toks,n_new,"
    "n_new_small,new_big_toks,n_preempted,mode,desc_toks,desc_reqs,uniform,ctx_sum,ctx_max\n"
)


def write_log(path, rank, walls):
    """Write pure decode steps; the request count grows with each step."""
    rows = "".join(
        f"S,{wall},{20 + 2 * reqs},1,{rank},0,{reqs},{reqs},1,{reqs},0,0,0,0,0,0,0,"
        f"FULL,{reqs},{reqs},1,{reqs * 1000},1000\n"
        for reqs, wall in enumerate(walls, start=1)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt") as stream:
        stream.write(HEADER + rows)


def test_task_commands_match_the_recorder_output_names():
    """The recorder writes steps-r<dp>-<pid>.csv; archived copies add .gz."""
    page = (WIKI / "tasks/trace-analysis/README.md").read_text()
    patterns = re.findall(r"steplog-[a-z0-9]+/(steps-r[^\s\"']*)", page)
    assert patterns
    for pattern in patterns:
        assert fnmatch("steps-r0-4321.csv", pattern) and fnmatch("steps-r1-4321.csv.gz", pattern)


def test_each_rank_is_counted_per_process_and_concurrent_processes_are_rejected(tmp_path):
    decode = tmp_path / "steplog-d"
    write_log(decode / "steps-r0-100.csv", 0, [1, 2, 3, 4, 5, 6])
    write_log(decode / "steps-r1-101.csv.gz", 1, [1, 2, 3, 4, 5, 6])
    # An earlier process of the same rank, such as a restart, ends before the next starts.
    write_log(decode / "steps-r0-90.csv", 0, [0.2, 0.4])
    logs = sorted(decode.glob("steps-r*-*.csv*"))
    report = analyze(logs, role="d", start=0, end=10, expected_ranks=["0", "1"])
    assert report["coverage"]["selected_rows_by_rank_process"] == {
        "0": {"100": 6, "90": 2},
        "1": {"101": 6},
    }
    # A second engine instance writing rank 0 into the same directory at the same time.
    write_log(decode / "steps-r0-200.csv", 0, [1.5, 2.5, 3.5])
    with pytest.raises(ValueError, match="overlap in time"):
        analyze(
            sorted(decode.glob("steps-r*-*.csv*")),
            role="d",
            start=0,
            end=10,
            expected_ranks=["0", "1"],
        )
    # Its own directory gives its own rank 0 population.
    report = analyze([decode / "steps-r0-200.csv"], role="d", start=0, end=10, expected_ranks=["0"])
    assert report["observations"][0]["step_count"] == 3
