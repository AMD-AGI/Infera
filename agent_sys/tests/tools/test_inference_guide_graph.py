"""Check the shared cause/solution protocol and its public lookup commands."""

import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

GUIDE = Path(__file__).resolve().parents[2] / "inference_wiki"
sys.path.insert(0, str(GUIDE / "utils"))

from check_wiki import validate_versions  # noqa: E402
from route_records import reverse_index, select, validate_coverage, validate_routes  # noqa: E402


def lookup(tool: str, *arguments: str) -> str:
    result = subprocess.run(
        [sys.executable, "-B", str(GUIDE / "utils" / tool), *arguments],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


@pytest.mark.parametrize("model", ["glm-5-2", "muse-spark-open", "deepseek-v4-1-flash"])
def test_common_lookup_covers_each_model_and_resolves_reusable_tasks(model):
    routes = json.loads(lookup("route.py", "candidates", "--tag", f"model:{model}", "--json"))
    assert routes, model
    for route in routes:
        assert f"model:{model}" in route["tags"]
        assert route["diagnostics"]
        assert (GUIDE / "graph" / "routes" / f"{route['id']}.json").is_file()
    route = routes[0]
    assert json.loads(lookup("route.py", "show", route["id"], "--json")) == route
    tasks = [route["solution"]["task"], *(item["task"] for item in route["diagnostics"])]
    for task in tasks:
        assert Path(lookup("route.py", "task", task).strip()).is_file()
    if example := next(
        (item["handoff"] for item in route["experiences"] if item.get("handoff")), None
    ):
        assert Path(lookup("route.py", "handoff", example).strip()).is_file()


def test_reverse_lookup_is_a_generated_view_of_all_candidates():
    index = json.loads((GUIDE / "graph/index.json").read_text())
    cause, related = next(
        (cause, related) for cause, related in index["by_cause"].items() if len(related) > 1
    )
    selected = json.loads(lookup("route.py", "candidates", "--cause", cause, "--json"))
    assert [record["id"] for record in selected] == related
    assert "unverified_by_experiment" not in index["by_tag"]
    for resource in index["routes"].values():
        experiences = json.loads((GUIDE / resource).read_text())["experiences"]
        assert experiences and all(item["score"] > 0 for item in experiences)


def test_tag_lookup_uses_canonical_pages_and_graph_relationships():
    handoffs = lookup("find.py", "agent_sys_type:handoff", "main_propose:inprocess")
    assert "handoffs/glm-5-2/tool-inprocess-step-bench/README.md" in handoffs
    assert "_pd-archive" not in handoffs

    workflows = lookup("find.py", "agent_sys_type:task", "main_propose:kernel-forge")
    assert "workflows/decode-kernel-optimization/README.md" in workflows

    routes = lookup("find.py", "kind:route", "model:muse-spark-open")
    assert "graph/routes/" in routes

    diagnostics = lookup("find.py", "agent_sys_type:task", "role:diagnostic")
    tagged_tasks = {Path(line.split("\t", 1)[0]).parent.name for line in diagnostics.splitlines()}
    index = json.loads((GUIDE / "graph/index.json").read_text())
    assert set(index["by_diagnostic_task"]) <= tagged_tasks

    catalogs = lookup("find.py", "kind:index")
    assert "tasks/README.md\t" in catalogs
    assert "tasks/TOOLS.md\t" in catalogs
    assert "tags.md\t" in catalogs

    workflow_guidance = lookup("find.py", "kind:workflow", "method:source-review")
    assert "workflows/reference/reviewed-evidence.md\t" in workflow_guidance

    experiment_loop = lookup("find.py", "kind:workflow", "method:experiment-loop")
    assert (
        "workflows/serving-optimization/procedure.md#5-repeat-the-experiment-and-optimization-loop\t"
        in experiment_loop
    )
    assert "templates/" not in handoffs


@pytest.fixture
def new_contribution(tmp_path):
    """A small independent Wiki increment using the public schema and IDs."""
    wiki = tmp_path / "wiki"
    (wiki / "graph").mkdir(parents=True)
    shutil.copyfile(GUIDE / "graph/route.schema.json", wiki / "graph/route.schema.json")
    for task in ("deploy", "diagnose"):
        package = wiki / "tasks" / task
        package.mkdir(parents=True)
        (package / "README.md").write_text(f"# {task}\n")
    handoff = wiki / "handoffs" / "example-model" / "measured-run"
    handoff.mkdir(parents=True)
    (handoff / "README.md").write_text("# Runtime observation\n")
    source = {
        "path": "handoffs/example-model/measured-run/README.md",
        "locator": "run-1",
        "description": "Example schema test source.",
    }
    first = {
        "id": "increase-pool-capacity",
        "cause": {
            "id": "allocation-capacity",
            "title": "Allocation capacity",
            "description": "Available allocation is the limiting mechanism.",
            "signals": ["Allocation wait is observed."],
        },
        "solution": {
            "task": "deploy",
            "title": "Increase pool capacity",
            "action": "Compare a larger pool.",
            "parameters": {"capacity": "increase"},
            "mechanism": "Remove allocation pressure.",
            "verification": "Compare the same workload against its control.",
            "pitfalls": ["Check allocation limits."],
        },
        "diagnostics": [
            {
                "task": "diagnose",
                "observations": ["Allocation wait."],
                "discriminate": "Check actual allocation pressure.",
            }
        ],
        "tags": ["model:example-model", "scope:di"],
        "sources": [source],
        "experiences": [
            {
                "id": f"application-{i}",
                "score": 2,
                "handoff": "measured-run",
                "description": "A scoped simulated fixture result.",
                "context": "Synthetic protocol test fixture.",
                "source": source,
            }
            for i in (1, 2)
        ],
    }
    second = copy.deepcopy(first)
    second["id"] = "reduce-pool-demand"
    second["solution"].update(
        title="Reduce pool demand",
        action="Compare lower admission.",
        parameters={"admission": "lower"},
    )
    second["experiences"] = [copy.deepcopy(first["experiences"][0])]
    second["experiences"][0]["id"] = "application-3"
    return wiki, {first["id"]: first, second["id"]: second}


def test_increment_keeps_separate_ratings_and_multiple_solutions(new_contribution):
    wiki, routes = new_contribution
    validate_routes(routes, wiki)
    index = reverse_index(routes)
    assert index["by_cause"]["allocation-capacity"] == sorted(routes)
    assert index["by_diagnostic_task"]["diagnose"] == sorted(routes)
    assert len(select(routes, causes=["allocation-capacity"])) == 2
    assert len(routes["increase-pool-capacity"]["experiences"]) == 2


@pytest.mark.parametrize(
    "problem",
    [
        "rating",
        "missing-handoff",
        "duplicate-rating",
        "untested",
        "neutral",
        "negative",
        "unverified-tag",
    ],
)
def test_protocol_rejects_invalid_contribution(new_contribution, problem):
    wiki, routes = new_contribution
    first = routes["increase-pool-capacity"]
    second = routes["reduce-pool-demand"]
    if problem == "rating":
        first["experiences"][0]["score"] = 4
    elif problem == "missing-handoff":
        first["experiences"][0]["handoff"] = "unknown"
    elif problem == "duplicate-rating":
        first["experiences"][1]["id"] = first["experiences"][0]["id"]
    elif problem == "untested":
        second["experiences"] = []
        second["tags"].append("unverified_by_experiment")
    elif problem == "neutral":
        first["experiences"][0]["score"] = 0
    elif problem == "negative":
        first["experiences"][0]["score"] = -1
    else:
        second["tags"].append("unverified_by_experiment")
    with pytest.raises(ValueError):
        validate_routes(routes, wiki)


@pytest.mark.parametrize("problem", ["order", "removed-pr", "non-utc", "duplicate-pr"])
def test_source_adoption_history_rejects_invalid_increment(tmp_path, problem):
    entries = [
        {"timestamp": "2026-12-18T10:07:36Z", "knowledge_prs": [2, 3]},
        {"timestamp": "2026-12-14T09:02:50Z", "knowledge_prs": [2]},
    ]
    versions = tmp_path / "versions.json"
    versions.write_text(json.dumps(entries))
    validate_versions(tmp_path)
    if problem == "order":
        entries.reverse()
    elif problem == "removed-pr":
        entries[0]["knowledge_prs"] = [3]
    elif problem == "non-utc":
        entries[0]["timestamp"] = "2026-12-18T10:07:36"
    else:
        entries[0]["knowledge_prs"] = [2, 2, 3]
    versions.write_text(json.dumps(entries))
    with pytest.raises(ValueError):
        validate_versions(tmp_path)


def test_public_source_ledger_requires_resolved_record_identity(new_contribution):
    wiki, routes = new_contribution
    identifier = "increase-pool-capacity"
    ledger_path = wiki / "graph/source-coverage/accepted.json"
    ledger_path.parent.mkdir()
    source = {
        "path": "graph/source-coverage/accepted.json",
        "locator": "accepted-comparison",
        "description": "Qualified comparison in source ledger.",
    }
    ledger_path.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "id": "accepted-comparison",
                        "disposition": "route",
                        "routes": [identifier],
                        "source": source,
                    }
                ]
            }
        )
    )
    routes[identifier]["sources"] = [source]
    assert validate_coverage(routes, wiki) == 1
    routes[identifier]["sources"] = [{**source, "locator": "missing-comparison"}]
    with pytest.raises(ValueError, match="unknown source ledger locator"):
        validate_coverage(routes, wiki)
