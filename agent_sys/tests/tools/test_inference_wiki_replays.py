"""The documented Handoff CPU replays reproduce their retained outputs and write nothing into the Wiki.

A file replay writes its regenerated files to a new directory under TMPDIR, compares
each with the retained file of the same name and exits non-zero on a difference. A
stdout replay prints its observations, which equal the retained file.
"""

import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

WIKI = Path(__file__).resolve().parents[2] / "inference_wiki"
HANDOFFS = WIKI / "handoffs"
K39 = "deepseek-v4-1-flash/dsv41-k39-trace-step-replay"
SWEEP = "deepseek-v4-1-flash/dsv41-original-pd-queue-sweep"
SPANS = "glm-5-2/glm-sglmain-actual-gpu-span-analysis"
RANK_QUEUE = "glm-5-2/glm-vllm-rank-queue-little-law"
# Handoff: (documented replay script, retained files it regenerates)
FILE_REPLAYS = {
    K39: (
        "content/replay.sh",
        [
            f"content/{name}.json"
            for name in (
                "metric-mapping",
                "queue-observations",
                "trace-observations",
                "p-step-observations",
                "d-step-observations",
                "score-replay",
            )
        ],
    ),
    SWEEP: (
        "content/replay/replay.sh",
        [
            f"content/replay/c{load}-{kind}.json"
            for load in (512, 576, 640, 768, 892)
            for kind in ("mapping", "observations")
        ],
    ),
    SPANS: (
        "content/replay/replay.sh",
        [
            f"content/replay/actual-{name}-observations.json"
            for name in ("early-decode-dp0-verify-step", "warmup-prefill-pp0-gpu-burst")
        ],
    ),
    RANK_QUEUE: ("content/replay/replay.sh", ["content/replay/observations.json"]),
}
# Handoff: retained output of the stdout replay its README documents
STDOUT_REPLAYS = {
    "deepseek-v4-1-flash/dsv41-moe-aba-comparison-replay": "content/observations.json",
    "glm-5-2/glm52-pd-residence-c80-c112-closure": "content/replay/observations.json",
    "glm-5-2/glm52-router-decode-token-demand": "content/rank-skew-observations.json",
}
# Generous: the K39 replay takes about 8 s on a network file system.
TIMEOUT = 600


def read_roots(handoff):
    """Everything a replay reads in place: its Handoff, the K39 source run and the tools."""
    case = HANDOFFS / handoff
    extra = [case.parent / "dsv41-k39-f05-serving"] if handoff == K39 else []
    return [case, *extra, WIKI / "utils"]


def snapshot(roots):
    """Size and modification time of every entry, so any write into the Wiki shows up."""
    return {
        path: (path.lstat().st_size, path.lstat().st_mtime_ns)
        for root in roots
        for path in [root, *root.rglob("*")]
    }


def replay(case, script, tmpdir):
    env = {key: value for key, value in os.environ.items() if key != "TMPDIR"}
    if tmpdir:
        env["TMPDIR"] = str(tmpdir)
    return subprocess.run(
        ["sh", script], cwd=case, env=env, capture_output=True, text=True, timeout=TIMEOUT
    )


@pytest.mark.parametrize("handoff", sorted(FILE_REPLAYS))
def test_file_replay_reproduces_the_retained_outputs_outside_the_wiki(handoff, tmp_path):
    script, retained = FILE_REPLAYS[handoff]
    case = HANDOFFS / handoff
    assert f"`sh {script}`" in (case / "README.md").read_text(encoding="utf-8")
    before = snapshot(read_roots(handoff))
    result = replay(case, script, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "DIFFERS" not in result.stdout
    (out,) = tmp_path.iterdir()
    assert sorted(path.name for path in out.iterdir()) == sorted(Path(n).name for n in retained)
    for name in retained:
        assert f"reproduced: {name}" in result.stdout
        assert (out / Path(name).name).read_bytes() == (case / name).read_bytes(), name
    assert snapshot(read_roots(handoff)) == before


@pytest.mark.parametrize("handoff", sorted(FILE_REPLAYS))
def test_file_replay_without_tmpdir_stops_before_writing(handoff):
    script, _ = FILE_REPLAYS[handoff]
    before = snapshot(read_roots(handoff))
    result = replay(HANDOFFS / handoff, script, None)
    assert result.returncode != 0
    assert "TMPDIR" in result.stderr
    assert snapshot(read_roots(handoff)) == before


@pytest.mark.parametrize("handoff", sorted(STDOUT_REPLAYS))
def test_stdout_replay_prints_the_retained_observations(handoff):
    case = HANDOFFS / handoff
    readme = (case / "README.md").read_text(encoding="utf-8")
    (command,) = re.findall(r"`(python3 -I \.\./\.\./\.\./utils/[^`]+)`", readme)
    _, *arguments = shlex.split(command)
    before = snapshot(read_roots(handoff))
    result = subprocess.run(
        [sys.executable, *arguments], cwd=case, capture_output=True, text=True, timeout=TIMEOUT
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == (case / STDOUT_REPLAYS[handoff]).read_text(encoding="utf-8")
    assert snapshot(read_roots(handoff)) == before


def copy_replay(wiki, handoff, files, tools):
    """Copy a replay, its inputs and its tools into a scratch Wiki with the same layout."""
    for name in files:
        target = wiki / "handoffs" / handoff / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(HANDOFFS / handoff / name, target)
    (wiki / "utils").mkdir(exist_ok=True)
    for tool in tools:
        shutil.copy2(WIKI / "utils" / tool, wiki / "utils" / tool)
    return wiki / "handoffs" / handoff


def test_sweep_replay_reports_a_changed_input_and_keeps_the_retained_output(tmp_path):
    script, retained = FILE_REPLAYS[SWEEP]
    exports = [
        f"content/items/artifacts/{n:03d}-server_metrics_export.csv" for n in (10, 24, 38, 52, 66)
    ]
    case = copy_replay(
        tmp_path / "wiki",
        SWEEP,
        ["SOURCE.json", script, "content/replay/replay.py", *retained, *exports],
        ["vllm_metrics.py"],
    )
    export = case / exports[0]
    row = "192.0.2.1:30001,gauge,vllm:num_requests_running,requests,162.6361,"
    text = export.read_text(encoding="utf-8")
    assert text.count(row) == 1
    export.write_text(text.replace(row, row.replace("162.6361", "262.6361")), encoding="utf-8")
    kept = (case / "content/replay/c512-observations.json").read_bytes()
    (tmp_path / "scratch").mkdir()
    result = replay(case, script, tmp_path / "scratch")
    assert result.returncode != 0
    assert "DIFFERS: content/replay/c512-observations.json" in result.stdout
    assert "reproduced: content/replay/c576-observations.json" in result.stdout
    assert (case / "content/replay/c512-observations.json").read_bytes() == kept


def test_rank_queue_replay_reports_a_changed_retained_output_and_keeps_it(tmp_path):
    script, (retained,) = FILE_REPLAYS[RANK_QUEUE]
    case = copy_replay(
        tmp_path / "wiki",
        RANK_QUEUE,
        [script, "content/replay/samples.tsv.gz", retained],
        ["residence.py"],
    )
    changed = (case / retained).read_bytes().replace(b'"schema_version": 1', b'"schema_version": 2')
    (case / retained).write_bytes(changed)
    (tmp_path / "scratch").mkdir()
    result = replay(case, script, tmp_path / "scratch")
    assert result.returncode != 0
    assert f"DIFFERS: {retained}" in result.stdout
    assert (case / retained).read_bytes() == changed
